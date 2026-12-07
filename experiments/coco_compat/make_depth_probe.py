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
    p.add_argument('--last-kernel',type=int,choices=(1,3),default=1,
                   help='Optionally probe a 3x3 terminal downsampling convolution')
    inputs=p.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--input',type=Path)
    inputs.add_argument('--green',action='store_true',
                        help='Use exact binary RGB values, independent of channel order')
    p.add_argument('--bias',type=float,default=1/64)
    p.add_argument('--size',type=int,nargs=2,metavar=('H','W'),default=(256,416))
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.layers<1 or a.downsamples<0:
        p.error('Require at least one convolution and nonnegative downsampling count')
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
        c=3 if i==0 else 8
        k=a.last_kernel if i==a.layers-1 else 1
        conv=nn.Conv2d(c,8,k,stride=2 if i<downsamples else 1,padding=k//2,bias=True)
        with torch.no_grad():
            conv.weight.zero_();idx=torch.arange(min(c,8))
            conv.weight[idx,idx,:,:]=1. if k==1 else 1/8
            # Power-of-two bias gives every prefix a distinct fingerprint while
            # staying exactly representable over the useful FP16 range.
            conv.bias.fill_(a.bias)
        layers.append(conv)
    model=nn.Sequential(*layers).eval()
    torch.onnx.export(model,torch.zeros(1,3,h,w),str(deploy/'eval.onnx'),
                      input_names=['images'],output_names=['head0'],opset_version=18,dynamo=False)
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
    if a.green:
        image=np.zeros((h,w,3),dtype=np.uint8)
        image[:,:,1]=255
    else:
        image=np.load(a.input)
    if image.shape != (h,w,3) or image.dtype != np.uint8:
        raise ValueError('Input must be an H×W×3 uint8 RGB array of the configured size')
    np.save(a.output/'input_rgb.npy',image)
    x=torch.from_numpy(image.transpose(2,0,1).copy()).unsqueeze(0).float()/255
    with torch.no_grad():
        np.savez(a.output/'gpu_reference.npz',head0=model(x).numpy())
        np.savez(a.output/'gpu_black_reference.npz',head0=model(torch.zeros_like(x)).numpy())
    (a.output/'probe.json').write_text(json.dumps({'kind':'affine chain, not trained detector',
                  'bias_per_layer':a.bias,'convolutions':a.layers,
                  'downsamples':downsamples,
                  'last_kernel':a.last_kernel,
                  'input_kind':'solid_green' if a.green else 'saved_rgb',
                  'input':[1,3,h,w],'output':[1,8,h//divisor,w//divisor]},indent=2))
    print('PROBE_EXPORTED',a.output,flush=True)


if __name__=='__main__':main()
