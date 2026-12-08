#!/usr/bin/env python3
"""Re-export completed A checkpoints without repeating training."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--basic',type=Path,required=True);p.add_argument('--opt',type=Path,required=True)
    p.add_argument('--input-image',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--input-hw',type=int,nargs=2,metavar=('HEIGHT','WIDTH'),default=(256,416))
    a=p.parse_args();ih,iw=a.input_hw
    if any(x<32 or x%32 for x in (ih,iw)):p.error('Input dimensions must be multiples of 32')
    a.output.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments/coco_compat'))
    from yolov9s_adapter import RawHeads,bake_xwn
    from lower_yolov9s_onnx import lower
    import cv2
    torch.set_num_threads(4)
    base=torch.load(a.basic,map_location='cpu',weights_only=False)['model'].float().eval()
    opt=torch.load(a.opt,map_location='cpu',weights_only=False)['model'].float().eval()
    comp=deepcopy(base);verify=deepcopy(base)
    comp.load_state_dict(opt.state_dict(),strict=True);verify.load_state_dict(opt.state_dict(),strict=True)
    bake_xwn(opt,verify)
    errors=[]
    with torch.no_grad():
        for seed in (0,1):
            torch.manual_seed(seed);x=torch.rand(1,3,ih,iw)
            for i,(ref,got) in enumerate(zip(RawHeads(opt)(x),RawHeads(verify)(x))):
                torch.testing.assert_close(got,ref,rtol=1e-3,atol=1e-4)
                errors.append({'seed':seed,'head':i,'max_absolute_error':float((got-ref).abs().max()),
                               'relative_l2':float(torch.linalg.vector_norm(got-ref)/(torch.linalg.vector_norm(ref)+1e-9))})
    names=['box8','box16','box32','cls8','cls16','cls32']
    verify_heads=RawHeads(verify).eval()
    for label,net in [('eval',verify),('comp',comp)]:
        torch.save(net,a.output/(label+'.pt'))
        original=a.output/(label+'.original.onnx')
        # ONNX export restores the top-level module mode afterwards. A newly
        # constructed wrapper otherwise defaults to train and flips every BN
        # in its previously eval-mode child when the exporter returns.
        heads=verify_heads if label=='eval' else RawHeads(net).eval()
        torch.onnx.export(heads,torch.zeros(1,3,ih,iw),str(original),opset_version=18,
                          dynamo=False,input_names=['images'],output_names=names)
        lower(original,a.output/(label+'.onnx'))
    im=cv2.imread(str(a.input_image));h,w=im.shape[:2];ratio=min(ih/h,iw/w)
    rh,rw=round(h*ratio),round(w*ratio);top,left=round((ih-rh)/2-.1),round((iw-rw)/2-.1)
    rgb=np.full((ih,iw,3),114,np.uint8);rgb[top:top+rh,left:left+rw]=cv2.resize(im,(rw,rh))[:,:,::-1]
    np.save(a.output/'input_rgb.npy',rgb)
    x=torch.from_numpy(rgb.transpose(2,0,1).copy()).unsqueeze(0).float()/255
    import onnxruntime as ort
    opts=ort.SessionOptions();opts.intra_op_num_threads=2
    exported=ort.InferenceSession(str(a.output/'eval.onnx'),opts,providers=['CPUExecutionProvider'])
    reference_checks=[]
    with torch.no_grad():
        for name,inp in [('gpu_reference',x),('gpu_black_reference',torch.zeros_like(x))]:
            if any(m.training for m in verify_heads.modules()):
                raise RuntimeError('Evaluation wrapper left eval mode during ONNX export')
            ref=[v.numpy() for v in verify_heads(inp)]
            actual=exported.run(names,{'images':inp.numpy()})
            for i,(expected,got) in enumerate(zip(ref,actual,strict=True)):
                np.testing.assert_allclose(got,expected,atol=.002,rtol=.001)
                reference_checks.append({'input':name,'head':names[i],
                    'max_absolute_error':float(np.max(np.abs(got-expected))),
                    'relative_l2':float(np.linalg.norm(got-expected)/(np.linalg.norm(expected)+1e-9))})
            np.savez(a.output/(name+'.npz'),**{f'head{i}':v for i,v in enumerate(ref)})
    (a.output/'decode.json').write_text(json.dumps({'names':['person','banner','chair','table_leg'],
       'reg_max':16,'strides':[8,16,32],'raw_order':names,'input_hwc':[ih,iw,3],
       'validation_image':str(a.input_image),'confidence':.25,'nms_iou':.5},indent=2))
    (a.output/'verification.json').write_text(json.dumps({'source_basic':str(a.basic),'source_opt':str(a.opt),
       'bake':'exact PyTorch training transform, not NumPy approximation',
       'code_commit':subprocess.check_output(['git','-C',str(Path(__file__).resolve().parents[1]),'rev-parse','HEAD'],text=True).strip(),
       'training_vs_baked':errors,'eval_references_vs_onnx':reference_checks},indent=2))
    (a.output/'complete.json').write_text(json.dumps({'export':True,'training_repeated':False}))
    print('EXPORT_COMPLETE',a.output,flush=True)


if __name__=='__main__':main()
