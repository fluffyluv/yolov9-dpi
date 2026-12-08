"""Stream the fixed TC5 images to TACHY Host without storing raw head tensors."""

import hashlib
import json
from pathlib import Path
import re

import cv2
import numpy as np

from run_reference_panel import _run_and_time
from yolov9s_npu_compare import decode

STRIDES=(8,16,32)
HW=(384,640)
SHAPES=[(1,c,HW[0]//s,HW[1]//s) for c in (64,4) for s in STRIDES]


def decode_flat(values):
    sizes=[int(np.prod(s)) for s in SHAPES]
    if values.ndim!=1 or values.size!=sum(sizes) or not np.isfinite(values).all():
        raise ValueError("Wrong or nonfinite A output tensor")
    heads=[]
    for x,(n,c,h,w) in zip(np.split(values,np.cumsum(sizes)[:-1]),SHAPES,strict=True):
        heads.append(x.reshape(n,h,w,c).transpose(0,3,1,2))
    boxes=[]
    for d in decode(heads,confidence=.25,nms_iou=.7,max_det=300):
        if d["class"]!=1:
            continue
        x1,y1,x2,y2=d["xyxy"]
        x1,x2=np.clip([x1,x2],0,640).tolist()
        y1,y2=np.clip([y1-12,y2-12],0,360).tolist()
        if x2>x1 and y2>y1:
            boxes.append(dict(box=[x1,y1,x2,y2],confidence=d["confidence"]))
    return boxes


def run_tc5_stream(engine, manifest_path, output):
    manifest_path=Path(manifest_path)
    raw=manifest_path.read_bytes()
    rows=json.loads(raw)["stimuli"]
    if len(rows)!=400 or len({r["id"] for r in rows})!=400:
        raise ValueError("Expected the locked 400-frame TC5 cohort")
    for row in rows:
        key=row["id"]
        if not re.fullmatch(r"case[1-8]_[0-9]{6}",key) or row["relative_path"]!=f"inputs/{key}.jpg":
            raise ValueError("Unexpected frame path")
    result=Path(output)/"banner_predictions.jsonl"
    with result.open("x",buffering=1) as stream:
        for i,row in enumerate(rows,1):
            key=row["id"]
            encoded=(manifest_path.parent/row["relative_path"]).read_bytes()
            if hashlib.sha256(encoded).hexdigest()!=row["sha256"]:
                raise ValueError(f"TC5 image digest changed for {key}")
            bgr=cv2.imdecode(np.frombuffer(encoded,np.uint8),cv2.IMREAD_COLOR)
            if bgr is None or bgr.shape!=(360,640,3):
                raise ValueError(f"Expected 640x360 RGB for {key}")
            pixels=np.full((1,*HW,3),114,np.uint8)
            pixels[:,12:372]=bgr[:,:,::-1]
            actual,timing=_run_and_time(engine,pixels.astype(np.float32)/255)
            boxes=decode_flat(actual.reshape(-1))
            stream.write(json.dumps(dict(id=key,sha256=row["sha256"],boxes=boxes,**timing))+"\n")
            if i==1 or i%20==0:
                print(f"TC5_HOST {i}/400 {key}",flush=True)
    return dict(manifest_sha256=hashlib.sha256(raw).hexdigest(),frames=400,
                output=result.name,all_outputs_finite=True,raw_tensors_stored=False)
