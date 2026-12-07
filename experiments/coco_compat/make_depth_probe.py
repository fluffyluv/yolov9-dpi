#!/usr/bin/env python3
"""Fixed affine-chain probes for hardware instruction-count isolation, no training."""
import argparse
from pathlib import Path
import json
import shutil
import numpy as np
import torch
from torch import nn


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--layers',type=int,required=True)
    p.add_argument('--downsamples',type=int,default=5,
                   help='Number of leading stride-2 layers, clipped to the prefix length')
    p.add_argument('--split-stride-from',type=int,
                   help='From this 1-based layer, express stride 2 as an exact pair of operations')
    p.add_argument('--split-mode',choices=('pool','height-first','width-first'),default='pool')
    p.add_argument('--last-kernel',type=int,choices=(1,3),default=1,
                   help='Optionally probe a 3x3 terminal downsampling convolution')
    inputs=p.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--input',type=Path)
    inputs.add_argument('--green',action='store_true',
                        help='Use exact binary RGB values, independent of channel order')
    p.add_argument('--bias',type=float,default=1/64)
    p.add_argument('--size',type=int,nargs=2,metavar=('H','W'),default=(256,416))
    p.add_argument('--channels',type=int,choices=(3,8),default=3)
    p.add_argument('--feature-bias',type=float,default=0,
                   help='Background value for preprocessed eight-channel green feature input')
    p.add_argument('--tap-first',action='store_true',
                   help='Add a stride-1 identity consumer of the first convolution as a second output')
    p.add_argument('--terminal-identity',action='store_true',
                   help='Copy final activation through a stride-1 identity before exporting it')
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.layers<1 or a.downsamples<0:
        p.error('Require at least one convolution and nonnegative downsampling count')
    if a.tap_first and a.layers!=2:
        p.error('The first-layer tap requires a two-convolution probe')
    if a.tap_first and a.terminal_identity:
        p.error('Use the input tap and terminal copy in separate controls')
    if a.split_stride_from is not None and not 1<=a.split_stride_from<=a.layers:
        p.error('The first split stride must be within the convolution count')
    downsamples=min(a.layers,a.downsamples)
    if downsamples>10:
        p.error('Too many downsampling stages')
    h,w=a.size
    divisor=2**downsamples
    if min(h,w)<divisor or h%divisor or w%divisor:
        p.error('Both input dimensions must be positive multiples of the downsampling factor')
    a.output.mkdir(parents=True,exist_ok=False);deploy=a.output/'deploy';deploy.mkdir()
    torch.set_num_threads(2);layers=[]
    for i in range(a.layers):
        c=a.channels if i==0 else 8
        k=a.last_kernel if i==a.layers-1 else 1
        split=i<downsamples and a.split_stride_from is not None and i+1>=a.split_stride_from
        stride=2 if i<downsamples and not split else 1
        if split and a.split_mode!='pool':
            stride=(2,1) if a.split_mode=='height-first' else (1,2)
        conv=nn.Conv2d(c,8,k,stride=stride,padding=k//2,bias=True)
        with torch.no_grad():
            conv.weight.zero_();idx=torch.arange(min(c,8))
            conv.weight[idx,idx,:,:]=1. if k==1 else 1/8
            # Power-of-two bias gives every prefix a distinct fingerprint while
            # staying exactly representable over the useful FP16 range.
            conv.bias.fill_(a.bias)
        if split and a.split_mode=='pool':
            conv=nn.Sequential(conv,nn.MaxPool2d(1,stride=2))
        elif split:
            picker=nn.Conv2d(8,8,1,stride=(stride[1],stride[0]),bias=False)
            with torch.no_grad():
                picker.weight.copy_(torch.eye(8)[:,:,None,None])
            conv=nn.Sequential(conv,picker)
        layers.append(conv)
    if a.terminal_identity:
        copy=nn.Conv2d(8,8,1,bias=False)
        with torch.no_grad():
            copy.weight.copy_(torch.eye(8)[:,:,None,None])
        layers.append(copy)
    class Tapped(nn.Module):
        def __init__(self):
            super().__init__()
            self.first,self.second=layers
            self.tap=nn.Conv2d(8,8,1,bias=False)
            with torch.no_grad():
                self.tap.weight.copy_(torch.eye(8)[:,:,None,None])

        def forward(self,x):
            first=self.first(x)
            return self.second(first),self.tap(first)

    model=(Tapped() if a.tap_first else nn.Sequential(*layers)).eval()
    names=['head0','head1'] if a.tap_first else ['head0']
    torch.onnx.export(model,torch.zeros(1,a.channels,h,w),str(deploy/'eval.onnx'),
                      input_names=['images'],output_names=names,opset_version=18,dynamo=False)
    # Stock torch exports shared identity weights through Identity aliases and
    # can omit kernel_shape. Prepare these explicitly for the SDK parser.
    import onnx,onnxruntime as ort
    from onnx import helper
    graph=onnx.load(str(deploy/'eval.onnx'))
    for node in graph.graph.node:
        if node.op_type=='Conv' and not any(v.name=='kernel_shape' for v in node.attribute):
            k=next((init.dims[-1] for init in graph.graph.initializer
                    if init.name==node.input[1]),1)
            node.attribute.append(helper.make_attribute('kernel_shape',[k,k]))
    original=deploy/'original.onnx';onnx.save(graph,str(original))
    options=ort.SessionOptions();options.intra_op_num_threads=2
    options.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    options.optimized_model_filepath=str(deploy/'eval.onnx')
    ort.InferenceSession(str(original),options,providers=['CPUExecutionProvider'])
    shutil.copyfile(deploy/'eval.onnx',deploy/'comp.onnx')
    if a.green and a.channels==8:
        image=np.full((h,w,8),a.feature_bias,dtype=np.float32)
        image[:,:,1]+=1
    elif a.green:
        image=np.zeros((h,w,3),dtype=np.uint8)
        image[:,:,1]=255
    else:
        image=np.load(a.input)
    if image.shape != (h,w,a.channels) or image.dtype not in (np.dtype('uint8'),np.dtype('float32')):
        raise ValueError('Input must be HWC uint8 or float32 of the configured size')
    np.save(a.output/'input_rgb.npy',image)
    x=torch.from_numpy(image.transpose(2,0,1).copy()).unsqueeze(0).float()
    if image.dtype==np.uint8:
        x=x/255
    with torch.no_grad():
        def run(value):
            out=model(value)
            return dict(zip(names,[t.numpy() for t in (out if a.tap_first else (out,))]))
        np.savez(a.output/'gpu_reference.npz',**run(x))
        np.savez(a.output/'gpu_black_reference.npz',**run(torch.zeros_like(x)))
    (a.output/'probe.json').write_text(json.dumps({'kind':'affine chain, not trained detector',
                  'bias_per_layer':a.bias,'convolutions':a.layers,
                  'downsamples':downsamples,
                  'split_stride_from':a.split_stride_from,
                  'split_mode':a.split_mode,
                  'last_kernel':a.last_kernel,
                  'first_layer_tap':a.tap_first,
                  'terminal_identity':a.terminal_identity,
                  'input_kind':'solid_green' if a.green else 'saved_rgb',
                  'input':[1,a.channels,h,w],'output':[1,8,h//divisor,w//divisor]},indent=2))
    print('PROBE_EXPORTED',a.output,flush=True)


if __name__=='__main__':main()
