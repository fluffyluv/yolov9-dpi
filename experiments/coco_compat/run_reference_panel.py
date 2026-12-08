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


def _run_and_time(engine, pixels):
    """Split observed host wall time without treating a reply wait as NPU latency."""
    reads = []
    receive = engine.be.receive

    def timed_receive(length):
        tic = time.monotonic()
        result = receive(length)
        reads.append((length, (time.monotonic() - tic) * 1000))
        return result

    engine.be.receive = timed_receive
    try:
        started = time.monotonic()
        engine.process([[pixels]])
        submitted = time.monotonic()
        actual = engine.get_result()['buf'].astype(np.float32, copy=True)
        finished = time.monotonic()
    finally:
        engine.be.receive = receive
    return actual, {
        'wall_ms_host_spi': (finished - started) * 1000,
        'submit_ms_host_spi': (submitted - started) * 1000,
        'result_ms_host_spi': (finished - submitted) * 1000,
        'reply_header_ms_host_spi': reads[0][1] if reads else None,
        'reply_payload_ms_host_spi': sum(ms for _, ms in reads[1:]) if reads else None,
        'reply_payload_bytes_requested': sum(size for size, _ in reads[1:]) if reads else None,
    }


def run_panel(engine, manifest_path, output):
    root=manifest_path.resolve().parent
    manifest=json.loads(manifest_path.read_text())
    frames=manifest['frames']
    hw=tuple(manifest.get('input_hw',[256,416]))
    if len(hw)!=2 or any(type(x) is not int or not 32<=x<=1024 or x%32 for x in hw):
        raise ValueError('Invalid fixed input dimensions')
    if not 1<=len(frames)<=64:
        raise ValueError('Provide one to 64 stored frames')
    data={}
    for row in frames:
        key=row['id']
        if not re.fullmatch('[A-Za-z0-9_-]+',key) or key in data:
            raise ValueError('Invalid or duplicate panel frame ID')
        inp,ref=((root/row[k]).resolve() for k in ('input','reference'))
        if any(not p.is_relative_to(root) for p in (inp,ref)):
            raise ValueError('Panel input and reference must remain inside the manifest directory')
        pixels=np.load(inp)
        if pixels.shape!=(*hw,3) or pixels.dtype!=np.uint8:
            raise ValueError(f'{key}: expected uint8 RGB {(*hw,3)}')
        target=reference_flat(ref)
        if not target.size or not np.isfinite(target).all():
            raise ValueError(f'{key}: invalid software reference')
        data[key]=(pixels.astype(np.float32)[None]/255,target)
    order=list(data)
    repeats=manifest.get('repeat_ids',order if len(order)<=8 else [])
    if (not isinstance(repeats,list) or not 1<=len(repeats)<=10
            or any(not isinstance(key,str) or key not in data for key in repeats)
            or len(set(repeats))!=len(repeats)):
        raise ValueError('Provide one to ten distinct panel IDs to repeat for a large panel')
    repeated=set(repeats)
    out=output/'panel'
    out.mkdir()
    results=[]
    for stage,stage_order in (('forward',order),('reverse',[key for key in reversed(order) if key in repeated])):
        for key in stage_order:
            pixels,target=data[key]
            actual,timing=_run_and_time(engine,pixels)
            if actual.shape!=target.shape or not np.isfinite(actual).all():
                raise RuntimeError(f'{stage} {key}: actual output size or finite check failed')
            diff=actual-target
            row={'pass':stage,'id':key,**timing,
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
