"""Model A YOLOv9s -> DDesigner adapter; original checkpoint stays unchanged."""
from copy import deepcopy
import math
import torch
from torch import nn
from ddesigner_api.pytorch.xwn import torch_nn as xnn
from yolov5_adapter import convert_convs, nearest_deconv, set_transform


class AverageConv(nn.Module):
    """Exact unpadded avg_pool2d(k2,s1) before the original AConv convolution."""
    def __init__(self, original):
        super().__init__()
        c = original.cv1.conv.in_channels
        self.average = xnn.Conv2d(c, c, 2, stride=1, padding=0, bias=False,
                                  use_transform=False, use_pruning=False)
        with torch.no_grad():
            self.average.weight.zero_()
            i = torch.arange(c)
            self.average.weight[i, i] = .25
        self.average.weight.requires_grad_(False)
        self.cv1 = original.cv1

    def forward(self, x):
        return self.cv1(self.average(x))


ADAPTER_STEPS = frozenset({'activation', 'average', 'upsample', 'convs', 'repconv'})


class ApproxSiLU(nn.Module):
    """Piecewise linear SiLU oracle. Not a lowered or compiled NPU operator."""
    def __init__(self, knots):
        super().__init__()
        if len(knots) < 3 or any(a >= b for a,b in zip(knots,knots[1:])) or not knots[0]<0<knots[-1]:
            raise ValueError('Use sorted, distinct SiLU knots spanning zero')
        values = [0., *(x/(1+math.exp(-x)) for x in knots[1:-1]), knots[-1]]
        slopes = [0., *((b-a)/(q-p) for a,b,p,q in zip(values,values[1:],knots,knots[1:])), 1.]
        self.hinges = tuple((k,s-t) for k,s,t in zip(knots,slopes[1:],slopes))

    def forward(self, x):
        return sum(weight * torch.relu(x-knot) for knot,weight in self.hinges)


def adapt(source, *, steps=ADAPTER_STEPS, activation_factory=None):
    """Default is the full adapter. Subsets are software ablation controls."""
    steps = frozenset(steps)
    if steps - ADAPTER_STEPS:
        raise ValueError(f'Unknown adaptation steps: {sorted(steps - ADAPTER_STEPS)}')
    if activation_factory is None:
        activation_factory = lambda: nn.LeakyReLU(.125, inplace=False)
    model = deepcopy(source).float().cpu().eval()
    original = {k: v.detach().clone() for k, v in model.state_dict().items()}
    original_parameters = sum(p.numel() for p in model.parameters())
    if model.model[-1].reg_max != 16 or model.model[-1].nc != 4:
        raise ValueError('This experiment requires the original four-class A reg_max16 head')
    act_paths = []
    for path, parent in list(model.named_modules()):
        for name, child in list(parent.named_children()):
            if 'activation' in steps and isinstance(child, nn.SiLU):
                setattr(parent, name, activation_factory())
                act_paths.append(path+'.'+name)
    average_indices, upsample_indices = [], []
    for i, block in enumerate(model.model):
        if 'average' in steps and type(block).__name__ == 'AConv':
            new = AverageConv(block)
            average_indices.append(i)
        elif 'upsample' in steps and isinstance(block, nn.Upsample):
            # Source route points at the previous block's output; derive channels
            # from the actual YOLOv9s structure rather than assuming v5 sizes.
            channels = 256 if i == 10 else 192 if i == 13 else None
            if channels is None:
                raise ValueError(f'Unexpected A upsample index {i}')
            new = nearest_deconv(channels)
            upsample_indices.append(i)
        else:
            continue
        for name in ('i', 'f', 'type', 'np'):
            if hasattr(block, name):
                setattr(new, name, getattr(block, name))
        model.model[i] = new
    if 'convs' in steps:
        convert_convs(model, transform=False)
    # Confirm every original state tensor survived (including all four classes).
    current = model.state_dict()
    missing = [k for k, v in original.items()
               if k not in current or current[k].shape != v.shape or not torch.equal(current[k], v)]
    if missing:
        raise AssertionError(f'Original A parameters/buffers were not retained: {missing[:10]}')
    # Resolve reparameterizable parallel Conv+BN branches before QAT. Fusing
    # already transformed branches later would not commute with quantization.
    # Keep an end-to-end reference to prove this change itself is equivalent.
    reference = deepcopy(model).eval() if 'repconv' in steps else None
    fused = []
    for path, module in list(model.named_modules()):
        if 'repconv' in steps and type(module).__name__ == 'RepConv':
            module.fuse_convs()
            module.forward = module.forward_fuse
            fused.append(path)
    if 'convs' in steps:
        convert_convs(model, transform=False)
    fusion_error = 0.
    with torch.no_grad():
        for seed in ((0, 1) if reference is not None else ()):
            torch.manual_seed(seed)
            x = torch.rand(1, 3, 64, 96)
            for ref, got in zip(RawHeads(reference)(x), RawHeads(model)(x)):
                torch.testing.assert_close(got, ref, rtol=1e-3, atol=1e-4)
                fusion_error = max(fusion_error, float((got-ref).abs().max()))
    # Upstream checkpoint parameters are often frozen for inference serialization.
    for path, parameter in model.named_parameters():
        parameter.requires_grad_(not ('.average.' in path or
                                     path.startswith(('model.10.', 'model.13.')) or
                                     '.dfl.' in path))
    return model, {'source_parameters': original_parameters,
                   'adapter_steps': sorted(steps),
                   'all_original_state_tensors_loaded_before_rep_fusion': True,
                   'original_state_tensors': len(original),
                   'repconv_fused_paths': fused,
                   'repconv_fusion_max_absolute_error': fusion_error,
                   'activation_paths_replaced': act_paths,
                   'average_pool_indices': average_indices,
                   'upsample_indices': upsample_indices,
                   'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
                   'full_pretrained_function_preserved': False,
                   'dfl_reg_max_retained': 16,
                   'names': model.names}


def set_xwn(model, enabled):
    set_transform(model, enabled)
    # Mathematical routing operations are fixed, never optimized or pruned.
    for module in model.modules():
        if isinstance(module, AverageConv):
            module.average.opt.use_transform = False
            module.average.opt.set_shape(module.average.weight.shape)


def bake_xwn(opt, verify):
    """Bake the *actual training implementation*, including its rounding rules.

    The SDK NumPy exporter can choose a different bin at float rounding ties.
    Model A's fused RepConv weights exposed this; do not loosen output tolerances.
    """
    targets = dict(verify.named_modules())
    with torch.no_grad():
        for name, module in opt.named_modules():
            if isinstance(module, (xnn.Conv2d, xnn.ConvTranspose2d)):
                target = targets[name]
                target.weight.copy_(module.opt(module.weight))
                target.opt.use_transform = False
                target.opt.use_pruning = False
                target.opt.set_shape(target.weight.shape)


class RawHeads(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.net = model

    def forward(self, x):
        saved = []
        for block in self.net.model[:-1]:
            if block.f != -1:
                x = saved[block.f] if isinstance(block.f, int) else [
                    x if j == -1 else saved[j] for j in block.f]
            x = block(x)
            saved.append(x)
        head = self.net.model[-1]
        features = [saved[j] for j in head.f]
        return tuple([head.cv2[i](f) for i, f in enumerate(features)] +
                     [head.cv3[i](f) for i, f in enumerate(features)])


def check_routing(source, adapted):
    errors = {}
    with torch.no_grad():
        for i in (3, 5, 7, 16, 19):
            original = source.model[i]
            x = torch.rand(1, original.cv1.conv.in_channels, 12, 16)
            reference = nn.functional.avg_pool2d(x, 2, 1)
            got = adapted.model[i].average(x)
            torch.testing.assert_close(got, reference, rtol=0, atol=1e-7)
            errors[str(i)] = float((got-reference).abs().max())
    return errors
