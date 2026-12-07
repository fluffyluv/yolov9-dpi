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
    p.add_argument('--layers',type=int,required=True);p.add_argument('--input',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.layers<5:raise ValueError('Need five fixed downsampling stages')
    a.output.mkdir(parents=True,exist_ok=False);deploy=a.output/'deploy';deploy.mkdir()
    torch.set_num_threads(2);layers=[]
    for i in range(a.layers):
        c=3 if i==0 else 8
        conv=nn.Conv2d(c,8,1,stride=2 if i<5 else 1,bias=True)
        with torch.no_grad():
            conv.weight.zero_();idx=torch.arange(min(c,8));conv.weight[idx,idx,0,0]=1.
            # Power-of-two bias gives every prefix a distinct fingerprint while
            # staying exactly representable over the useful FP16 range.
            conv.bias.fill_(1/64)
        layers.append(conv)
    model=nn.Sequential(*layers).eval()
    torch.onnx.export(model,torch.zeros(1,3,256,416),str(deploy/'eval.onnx'),
                      input_names=['images'],output_names=['head0'],opset_version=18,dynamo=False)
    # Stock torch exports shared identity weights through Identity aliases and
    # can omit kernel_shape. Prepare these explicitly for the SDK parser.
    import onnx,onnxruntime as ort
    from onnx import helper
    graph=onnx.load(str(deploy/'eval.onnx'))
    for node in graph.graph.node:
        if node.op_type=='Conv' and not any(v.name=='kernel_shape' for v in node.attribute):
            node.attribute.append(helper.make_attribute('kernel_shape',[1,1]))
    original=deploy/'original.onnx';onnx.save(graph,str(original))
    options=ort.SessionOptions();options.intra_op_num_threads=2
    options.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    options.optimized_model_filepath=str(deploy/'eval.onnx')
    ort.InferenceSession(str(original),options,providers=['CPUExecutionProvider'])
    shutil.copyfile(deploy/'eval.onnx',deploy/'comp.onnx')
    image=np.load(a.input);np.save(a.output/'input_rgb.npy',image)
    x=torch.from_numpy(image.transpose(2,0,1).copy()).unsqueeze(0).float()/255
    with torch.no_grad():
        np.savez(a.output/'gpu_reference.npz',head0=model(x).numpy())
        np.savez(a.output/'gpu_black_reference.npz',head0=model(torch.zeros_like(x)).numpy())
    (a.output/'probe.json').write_text(json.dumps({'kind':'affine chain, not trained detector',
                  'bias_per_layer':1/64,'convolutions':a.layers,
                  'input':[1,3,256,416],'output':[1,8,8,13]},indent=2))
    print('PROBE_EXPORTED',a.output,flush=True)


if __name__=='__main__':main()
