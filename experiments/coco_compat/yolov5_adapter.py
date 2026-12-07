"""Experimental COCO YOLOv5n adapter for TACHY; upstream v7.0 remains untouched."""
from copy import deepcopy
import torch
from torch import nn
from torch.nn import functional as F
from ddesigner_api.pytorch.xwn import torch_nn as cnn


NAMES = ['person', 'banner', 'chair', 'table_leg']


def convert_convs(module, transform=False):
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Conv2d) and not isinstance(child, cnn.Conv2d):
            out = cnn.Conv2d(child.in_channels, child.out_channels, child.kernel_size,
                             stride=child.stride, padding=child.padding,
                             dilation=child.dilation, groups=child.groups,
                             bias=child.bias is not None, use_transform=transform,
                             bit=4, max_scale=4., use_pruning=False)
            out.load_state_dict(child.state_dict(), strict=False)
            setattr(module, name, out)
        else:
            convert_convs(child, transform)


def nearest_deconv(channels):
    # Exact 2x nearest-neighbor upsampling: k3/s2/p1/output_padding1.
    layer = cnn.ConvTranspose2d(channels, channels, 3, 2, 1, 1,
                               bias=False, use_transform=False, use_pruning=False)
    with torch.no_grad():
        layer.weight.zero_()
        i = torch.arange(channels)
        layer.weight[i, i, 1:, 1:] = 1.
    layer.weight.requires_grad_(False)
    with torch.no_grad():
        x = torch.randn(1, channels, 3, 5)
        torch.testing.assert_close(layer(x), F.interpolate(x, scale_factor=2, mode='nearest'),
                                   rtol=0, atol=0)
    return layer


def adapt(source):
    model = deepcopy(source).float().cpu()
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    original_params = sum(p.numel() for p in model.parameters())
    stem = model.model[0].conv
    if stem.kernel_size != (6, 6):
        raise ValueError('Adapter is tested for the official YOLOv5n v7 k6 stem')
    old_stem = stem.weight.numel()
    new_stem = nn.Conv2d(stem.in_channels, stem.out_channels, 3, 2, 1, bias=False)
    with torch.no_grad():
        w = stem.weight.reshape(-1, 1, 6, 6)
        new_stem.weight.copy_((F.avg_pool2d(w, 2, 2)*2).reshape_as(new_stem.weight))
    model.model[0].conv = new_stem
    activations = 0
    for parent in model.modules():
        for name, child in list(parent.named_children()):
            if isinstance(child, nn.SiLU):
                setattr(parent, name, nn.LeakyReLU(.125, inplace=False))
                activations += 1
    head = model.model[-1]
    old_heads, copied = 0, 0
    # Retain COCO box/objectness and person/chair rows; new banner/table_leg rows.
    mapping = {0: 0, 2: 56}
    for i, old in enumerate(head.m):
        old_heads += sum(p.numel() for p in old.parameters())
        new = nn.Conv2d(old.in_channels, head.na*9, 1)
        with torch.no_grad():
            nw = new.weight.view(head.na, 9, old.in_channels, 1, 1)
            nb = new.bias.view(head.na, 9)
            ow = old.weight.view(head.na, 85, old.in_channels, 1, 1)
            ob = old.bias.view(head.na, 85)
            nb[:, 5:] = -4.5
            for j in range(5):
                nw[:, j].copy_(ow[:, j]); nb[:, j].copy_(ob[:, j])
            for target, coco in mapping.items():
                nw[:, 5+target].copy_(ow[:, 5+coco]);nb[:, 5+target].copy_(ob[:, 5+coco])
            copied += head.na*7*(old.in_channels+1)
        head.m[i] = new
    head.nc, head.no = 4, 9
    head.grid = [torch.empty(0) for _ in range(head.nl)]
    head.anchor_grid = [torch.empty(0) for _ in range(head.nl)]
    model.nc, model.names = 4, NAMES
    model.yaml['nc'] = 4
    # YOLOv5n v7: the two upsamplers follow 128ch and 64ch 1x1 reductions.
    upsamplers = []
    for index, module in enumerate(model.model):
        if isinstance(module, nn.Upsample):
            previous = model.model[index-1]
            channels = previous.conv.out_channels
            replacement = nearest_deconv(channels)
            for attr in ('i', 'f', 'type', 'np'):
                if hasattr(module, attr):setattr(replacement, attr, getattr(module, attr))
            model.model[index] = replacement
            upsamplers.append(index)
    convert_convs(model)
    target_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    exact = original_params-old_stem-old_heads+copied
    return model, {'source_parameters': original_params,
                   'target_trainable_parameters': target_params,
                   'exact_coco_parameter_elements': exact,
                   'exact_fraction_of_trainable_parameters': exact/target_params,
                   'stem': 'k6 -> projected k3, not exact weight reuse',
                   'activation_replacements': activations,
                   'upsample_to_exact_fixed_deconv_indices': upsamplers,
                   'class_row_mapping': mapping,
                   'new_classes': ['banner', 'table_leg'],
                   'full_pretrained_function_preserved': False}


def set_transform(model, enabled):
    for module in model.modules():
        if isinstance(module, cnn.Conv2d):
            module.opt.use_transform = enabled
            # SDK caches bypass_transform in set_shape; toggling the flag alone
            # does not enable QAT. Refresh it explicitly at the stage boundary.
            module.opt.set_shape(module.weight.shape)


class RawHeads(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.net = model

    def forward(self, x):
        saved = []
        for module in self.net.model[:-1]:
            if module.f != -1:
                x = saved[module.f] if isinstance(module.f, int) else [x if j == -1 else saved[j] for j in module.f]
            x = module(x)
            saved.append(x)
        head = self.net.model[-1]
        return [conv(saved[j]) for conv, j in zip(head.m, head.f)]
