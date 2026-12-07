#!/usr/bin/env python3
"""Repack compiled A instructions with contiguous outputs and optional live buffers.

No trained or encoded parameters change. Keep the original compiled model for
hardware A/B comparisons. SDK map_address initializes first_logit=False, leaving
the last output's byte count as an unintended gap before the first output.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from tachy_compiler.compiler.tachy_format import tload,tdict,tsave
from tachy_compiler.compiler.runtime import main as runtime_main


def align(n):return (n+4095)//4096*4096


def allocate(blocks,reuse):
    last=list(range(len(blocks)))
    for b in blocks:
        for parent in (b['input_from'],b['residual_with']):
            if parent is not None and parent>=0:
                if parent>=b['index']:raise ValueError('Non-topological input dependency')
                last[parent]=max(last[parent],b['index'])
    active={};addresses={};output_offset=0;peak=0
    # Retain two extra instructions beyond last use for conservative DMA spacing.
    for b in blocks:
        i=b['index']
        h,w,c=b['output_shape']
        if b['is_logit']:
            addresses[i]=0x25000000+output_offset
            output_offset+=h*w*c*2
        elif reuse:
            active={j:r for j,r in active.items() if last[j]+2>=i}
            size=align(((h+7)//8*8)*w*c*2)
            cursor=0x20000000
            for start,end in sorted(active.values()):
                if cursor+size<=start:break
                cursor=max(cursor,end)
            if cursor+size>0x25000000:raise ValueError('Activation arena exhausted')
            addresses[i]=cursor;active[i]=(cursor,cursor+size)
            peak=max(peak,cursor+size-0x20000000)
    return addresses,{'activation_peak_bytes':peak,'output_bytes':output_offset,
                      'last_use':last,'reuse_activations':reuse}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--reuse-activations',action='store_true')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    tm=tload(str(a.source))['tachy_model'];blocks=tm.blocks_config['blocks']
    old_words=np.stack([tm.insts[i].copy() for i in range(len(blocks))])
    addresses,report=allocate(blocks,a.reuse_activations)
    # For the minimal variant, only terminal write addresses change.
    for b in blocks:
        i=b['index']
        if i not in addresses:addresses[i]=int(old_words[i,7])
    for b in blocks:
        i=b['index'];parent=b['input_from']
        tm.insts[i][7]=addresses[i]
        if a.reuse_activations:
            base=0x11000000 if parent==-1 else addresses[parent]
            tm.insts[i][4]=base+b['channel_idx'][0]*b['input_shape'][1]*2
            if b['residual_with'] is not None:
                tm.insts[i][6]=addresses[b['residual_with']]
    words=np.stack([tm.insts[i] for i in range(len(blocks))])
    np.testing.assert_array_equal(words[:,:4],old_words[:,:4])
    np.testing.assert_array_equal(words[:,5],old_words[:,5])
    if not a.reuse_activations:
        np.testing.assert_array_equal(words[:,4:7],old_words[:,4:7])
    # Check each destination against every still-live previous output allocation.
    live_collisions=[]
    for b in blocks:
        i=b['index'];h,w,c=b['output_shape'];start=addresses[i];end=start+h*w*c*2
        for prev in blocks[:i]:
            j=prev['index']
            if report['last_use'][j]<i:continue
            ph,pw,pc=prev['output_shape'];ps=addresses[j];pe=ps+ph*pw*pc*2
            if max(start,ps)<min(end,pe):live_collisions.append([i,j])
    if live_collisions:raise AssertionError(f'Live-buffer collisions: {live_collisions[:10]}')
    report['live_collisions']=live_collisions
    report['changed_write_addresses']=int(np.count_nonzero(words[:,7]!=old_words[:,7]))
    report['parameter_sha256']=hashlib.sha256(tm.parameter.tobytes()).hexdigest()
    report['output_addresses']=[{'block':b['index'],'old':hex(int(old_words[b['index'],7])),
                                 'new':hex(addresses[b['index']])} for b in blocks if b['is_logit']]
    tm.instruction=words.astype(np.uint32).byteswap();tm.create_tachyrt_model()
    data=tdict();data['tachy_model']=tm
    target=a.output/'remapped_block.tachy';tsave(str(target),data)
    runtime_main([str(target),str(a.output/'runtime')])
    (a.output/'memory_remap.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='last_use'},indent=2))


if __name__=='__main__':main()
