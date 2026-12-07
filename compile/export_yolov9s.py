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
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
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
            torch.manual_seed(seed);x=torch.rand(1,3,256,416)
            for i,(ref,got) in enumerate(zip(RawHeads(opt)(x),RawHeads(verify)(x))):
                torch.testing.assert_close(got,ref,rtol=1e-3,atol=1e-4)
                errors.append({'seed':seed,'head':i,'max_absolute_error':float((got-ref).abs().max()),
                               'relative_l2':float(torch.linalg.vector_norm(got-ref)/(torch.linalg.vector_norm(ref)+1e-9))})
    names=['box8','box16','box32','cls8','cls16','cls32']
    for label,net in [('eval',verify),('comp',comp)]:
        torch.save(net,a.output/(label+'.pt'))
        original=a.output/(label+'.original.onnx')
        torch.onnx.export(RawHeads(net),torch.zeros(1,3,256,416),str(original),opset_version=18,
                          dynamo=False,input_names=['images'],output_names=names)
        lower(original,a.output/(label+'.onnx'))
    im=cv2.imread(str(a.input_image));h,w=im.shape[:2];ratio=min(256/h,416/w)
    rh,rw=round(h*ratio),round(w*ratio);top,left=round((256-rh)/2-.1),round((416-rw)/2-.1)
    rgb=np.full((256,416,3),114,np.uint8);rgb[top:top+rh,left:left+rw]=cv2.resize(im,(rw,rh))[:,:,::-1]
    np.save(a.output/'input_rgb.npy',rgb)
    x=torch.from_numpy(rgb.transpose(2,0,1).copy()).unsqueeze(0).float()/255
    with torch.no_grad():
        for name,inp in [('gpu_reference',x),('gpu_black_reference',torch.zeros_like(x))]:
            np.savez(a.output/(name+'.npz'),**{f'head{i}':v.numpy() for i,v in enumerate(RawHeads(verify)(inp))})
    (a.output/'decode.json').write_text(json.dumps({'names':['person','banner','chair','table_leg'],
       'reg_max':16,'strides':[8,16,32],'raw_order':names,'input_hwc':[256,416,3],
       'validation_image':str(a.input_image),'confidence':.25,'nms_iou':.5},indent=2))
    (a.output/'verification.json').write_text(json.dumps({'source_basic':str(a.basic),'source_opt':str(a.opt),
       'bake':'exact PyTorch training transform, not NumPy approximation',
       'code_commit':subprocess.check_output(['git','-C',str(Path(__file__).resolve().parents[1]),'rev-parse','HEAD'],text=True).strip(),
       'training_vs_baked':errors},indent=2))
    (a.output/'complete.json').write_text(json.dumps({'export':True,'training_repeated':False}))
    print('EXPORT_COMPLETE',a.output,flush=True)


if __name__=='__main__':main()
