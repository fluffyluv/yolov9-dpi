#!/usr/bin/env python3
"""Lower one piecewise-linear activation to two Conv1×1 layers for SDK testing."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from torch import nn

from yolov9s_adapter import ApproxSiLU


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--channels',type=int,default=8)
    parser.add_argument('--group-width',type=int,help='Input channels within each independent Conv group')
    args=parser.parse_args()
    c=args.channels
    width=args.group_width if args.group_width is not None else c
    if not 1<=c<=128 or width<1 or c%width:
        parser.error('Use 1–128 channels and a group width that divides the channel count')
    out=args.output
    out.mkdir(parents=True,exist_ok=False)
    deploy=out/'deploy'
    deploy.mkdir()
    torch.set_num_threads(2)
    pwl=ApproxSiLU((-7.,-4.,-2.,-1.,0.,1.,2.,4.,7.)).eval()
    wide=len(pwl.hinges)*c
    groups=c//width
    group_wide=len(pwl.hinges)*width
    expand=nn.Conv2d(c,wide,1,groups=groups)
    reduce=nn.Conv2d(wide,c,1,bias=False,groups=groups)
    with torch.no_grad():
        expand.weight.zero_()
        reduce.weight.zero_()
        ids=torch.arange(width)
        for group in range(groups):
            for i,(knot,coefficient) in enumerate(pwl.hinges):
                start=group*group_wide+i*width
                expand.weight[start+ids,ids,0,0]=1.
                expand.bias[start:start+width]=-knot
                reduce.weight[group*width+ids,i*width+ids,0,0]=coefficient
    graph=nn.Sequential(expand,nn.ReLU(),reduce).eval()
    shape=(1,c,16,16)
    signed=torch.linspace(-12,12,int(np.prod(shape)),dtype=torch.float32).reshape(shape)
    with torch.inference_mode():
        expected=pwl(signed)
        exact=nn.functional.silu(signed)
        torch.testing.assert_close(graph(signed),expected,rtol=1e-5,atol=1e-5)
    proto=deploy/'eval.onnx'
    torch.onnx.export(graph,torch.zeros(shape),str(proto),input_names=['feature'],
                      output_names=['activation'],opset_version=18,dynamo=False)
    (deploy/'comp.onnx').write_bytes(proto.read_bytes())
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=2
    runtime=ort.InferenceSession(str(proto),opts,providers=['CPUExecutionProvider'])
    actual=runtime.run(None,{'feature':signed.numpy()})[0]
    np.testing.assert_allclose(actual,expected.numpy(),rtol=1e-5,atol=1e-5)
    np.savez(out/'signed_features.npz',input=signed.numpy(),expected=expected.numpy())
    report={'shape':shape,'wide_channels':wide,'groups':groups,'group_width':width,
             'knots_and_coefficients':pwl.hinges,
             'onnx_vs_pwl_max_error':float(np.max(np.abs(actual-expected.numpy()))),
             'pwl_vs_exact_max_error':float((expected-exact).abs().max()),
             'scope':'Single activation in a synthetic graph. No detector compile, training, or hardware test.'}
    (out/'probe.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    main()
