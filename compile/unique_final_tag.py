#!/usr/bin/env python3
"""A/B probe for 8-bit instruction-tag aliasing; no arithmetic or address changes."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from tachy_compiler.compiler.tachy_format import tload,tdict,tsave
from tachy_compiler.compiler.runtime import main as runtime_main
# SDK's CLI pickles this class as __main__.TachyBlock.
from tachy_compiler.compiler.tachy_block import TachyBlock


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    tm=tload(str(a.source))['tachy_model']
    old=np.stack([tm.insts[i].copy() for i in range(len(tm.insts))])
    final_tag=int(old[-1,0]>>24)
    replacement=(final_tag+1)%256
    if replacement==0:replacement=1
    changed=[]
    for i in range(len(old)-1):
        if int(old[i,0]>>24)==final_tag:
            tm.insts[i][0]=(int(tm.insts[i][0])&0x00ffffff)|(replacement<<24)
            changed.append(i)
    words=np.stack([tm.insts[i] for i in range(len(old))])
    np.testing.assert_array_equal(words[:,1:],old[:,1:])
    np.testing.assert_array_equal(words[:,0]&0x00ffffff,old[:,0]&0x00ffffff)
    assert not np.any((words[:-1,0]>>24)==final_tag)
    assert int(words[-1,0]>>24)==final_tag
    report={'kind':'completion-tag aliasing diagnostic; hardware validation required',
            'blocks':len(old),'final_tag':final_tag,'replacement_tag':replacement,
            'changed_nonfinal_blocks':changed,
            'arithmetic_and_addresses_unchanged':True,
            'parameter_sha256':hashlib.sha256(tm.parameter.tobytes()).hexdigest()}
    tm.instruction=words.astype(np.uint32).byteswap();tm.create_tachyrt_model()
    target=a.output/'retagged_block.tachy';data=tdict();data['tachy_model']=tm;tsave(str(target),data)
    runtime_main([str(target),str(a.output/'runtime')])
    (a.output/'unique_final_tag.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
