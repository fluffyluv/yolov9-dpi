"""Run a bounded stored-image panel against validated software references."""

import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np


def reference_flat(path):
    with np.load(path) as f:
        return np.concatenate([f[f'head{i}'].transpose(0,2,3,1).reshape(-1)
                               for i in range(len(f.files))]).astype(np.float32)


def run_panel(engine, manifest_path, output):
    root=manifest_path.resolve().parent
    manifest=json.loads(manifest_path.read_text())
    frames=manifest['frames']
    if not 1<=len(frames)<=8:
        raise ValueError('Provide one to eight stored frames')
    data={}
    for row in frames:
        key=row['id']
        if not re.fullmatch('[A-Za-z0-9_-]+',key) or key in data:
            raise ValueError('Invalid or duplicate panel frame ID')
        inp,ref=((root/row[k]).resolve() for k in ('input','reference'))
        if any(not p.is_relative_to(root) for p in (inp,ref)):
            raise ValueError('Panel input and reference must remain inside the manifest directory')
        pixels=np.load(inp)
        if pixels.shape!=(256,416,3) or pixels.dtype!=np.uint8:
            raise ValueError(f'{key}: expected uint8 RGB (256,416,3)')
        target=reference_flat(ref)
        if not target.size or not np.isfinite(target).all():
            raise ValueError(f'{key}: invalid software reference')
        data[key]=(pixels.astype(np.float32)[None]/255,target)
    out=output/'panel'
    out.mkdir()
    results=[]
    for stage,order in (('forward',list(data)),('reverse',list(reversed(data)))):
        for key in order:
            pixels,target=data[key]
            started=time.monotonic()
            engine.process([[pixels]])
            actual=engine.get_result()['buf'].astype(np.float32,copy=True)
            wall=(time.monotonic()-started)*1000
            if actual.shape!=target.shape or not np.isfinite(actual).all():
                raise RuntimeError(f'{stage} {key}: actual output size or finite check failed')
            diff=actual-target
            row={'pass':stage,'id':key,'wall_ms_host_spi':wall,
                 'relative_l2':float(np.linalg.norm(diff)/(np.linalg.norm(target)+1e-9)),
                 'max_absolute_error':float(np.max(np.abs(diff)))}
            np.save(out/f'{stage}_{key}.npy',actual)
            if stage=='reverse':
                prev=np.load(out/f'forward_{key}.npy')
                row['max_difference_vs_forward']=float(np.max(np.abs(actual-prev)))
                row['relative_difference_vs_forward']=float(np.linalg.norm(actual-prev)/(np.linalg.norm(prev)+1e-9))
            results.append(row)
            print('PANEL',json.dumps(row),flush=True)
            (out/'progress.json').write_text(json.dumps(results,indent=2))
    return {'manifest_sha256':hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
            'all_returned_finite':True,'frames':results}
