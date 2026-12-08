#!/usr/bin/env python3
"""Compile the six named A outputs, gating block conversion on ONNX equivalence."""
import argparse
import json
from pathlib import Path
import networkx as nx
import numpy as np
import onnxruntime as ort
from fix_transpose_padding import fix
from onnx_bsnet_to_tachy import convert
from tachy_compiler.compiler import editor
from tachy_compiler.compiler.convert_layer2block import LAYERtoBLOCK
from tachy_compiler.compiler.tachy_block import TachyBlock
from tachy_compiler.compiler.tachy_format import tload, tdict, tsave
from tachy_compiler.compiler.graph import build, feed_inputs, feed_layers, get_output

OUTPUTS = ['box8','box16','box32','cls8','cls16','cls32']


def named_logits(self, order=None):
    # SDK merge_block may leave an unused branch as a sink. Only ONNX-declared
    # outputs are logits. Drop dead branches, then order by the declared names.
    graph=self.graph
    sinks=[i for i in graph if graph.out_degree(i)==0]
    targets=[]
    for name in OUTPUTS:
        matches=[i for i in sinks if name in graph.nodes[i]['outputs']]
        if len(matches)!=1:raise ValueError(f'Output {name}: expected one sink, got {matches}')
        targets.append(matches[0])
    required=set(targets)
    for i in targets:required.update(nx.ancestors(graph,i))
    discarded=[i for i in graph if i not in required]
    self.named_output_report={'discarded_dead_blocks':discarded,'targets_before_reorder':targets}
    graph=graph.subgraph(required).copy()
    sink_order=[v for u,v in graph.edges if graph.out_degree(v)==0]
    if len(set(sink_order))!=len(sink_order):
        raise ValueError('SDK terminal edge duplication needs a separate adapter')
    self.graph=editor.reorder_logit(graph,[sink_order.index(i) for i in targets])
    return self


def verify_blocks(tm, onnx_path, input_hw):
    options=ort.SessionOptions();options.intra_op_num_threads=4
    session=ort.InferenceSession(str(onnx_path),options,providers=['CPUExecutionProvider'])
    inputs,layers,outputs=build(tm.graph,default_pad_order='up_left',default_pad_mode='dynamic')
    errors=[]
    for seed in (0,1):
        x=np.random.default_rng(seed).random([1,3,*input_hw],dtype=np.float32)
        reference=session.run(OUTPUTS,{session.get_inputs()[0].name:x})
        feed_inputs(inputs,x.transpose(0,2,3,1));feed_layers(inputs,layers)
        actual=get_output(outputs,inputs,layers,crop=True)
        if len(actual)!=6:raise ValueError(f'Expected six block outputs, got {len(actual)}')
        for name,ref,got in zip(OUTPUTS,reference,actual):
            if got.ndim==3:got=got[None]
            got=got.transpose(0,3,1,2)
            np.testing.assert_allclose(got,ref,rtol=1e-3,atol=1e-3)
            relative=float(np.linalg.norm(got-ref)/(np.linalg.norm(ref)+1e-9))
            if relative>2e-5:raise AssertionError(f'{name}: block relative L2 {relative} > 2e-5')
            errors.append({'seed':seed,'name':name,'max_absolute_error':float(np.max(np.abs(got-ref))),
                           'relative_l2':relative})
    return errors


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--deploy',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--util-dir',type=Path,required=True)
    p.add_argument('--split-stride-axes',action='store_true',
                   help='Experimental height-first lowering of stride-2 Conv layers')
    a=p.parse_args()
    ih,iw,channels=json.loads((a.deploy/'decode.json').read_text())['input_hwc']
    if channels!=3 or any(x<32 or x%32 for x in (ih,iw)):
        raise ValueError('Expected a static RGB input with spatial dimensions divisible by 32')
    root=a.output.resolve();root.mkdir(parents=True,exist_ok=False)
    LAYERtoBLOCK.translate_logit_order=named_logits
    # SDK find_bit_scale calls max() on the nonzero unique values. Empty
    # residuals arise for all-zero padded routing channels and have zero levels.
    # Limit this correction to this compiler process, never the shared SDK files.
    from ddesigner_api.numpy.xwn import functions as xwnf
    original_find=xwnf.find_bit_scale
    zero_residuals=[]
    def find_bit_scale(value):
        if value.size and not np.any(value):
            zero_residuals.append(list(value.shape))
            return 0, 0., np.asarray([],dtype=value.dtype)
        return original_find(value)
    xwnf.find_bit_scale=find_bit_scale
    blocks={};reports={}
    for part in ('eval','comp'):
        path=root/(part+('_before_split.onnx' if a.split_stride_axes else '.onnx'))
        reports[part]={'onnx_fixes':fix(a.deploy/(part+'.onnx'),path,nearest_kernel2=True)}
        if a.split_stride_axes:
            from lower_stride_axes import split_height_first
            target=root/(part+'.onnx')
            reports[part]['split_stride_axes']=split_height_first(path,target)
            path=target
        # Lint runs as its normal CLI to preserve the SDK report and exit policy.
        import subprocess,sys
        subprocess.run([sys.executable,'-m','tachy_compiler.compiler.lint',str(path)],check=True)
        # Large fused A networks accumulate FP32 BLAS differences near zero;
        # keep a global error gate as well as an elementwise absolute bound.
        layer=root/(part+'.tachy');convert(path,layer,atol=1e-3,relative_l2_limit=2e-5)
        model=tload(str(layer))['tachy_layer_model']
        tm=TachyBlock(model,[1,ih,iw,3],default_pad_order='up_left',
                      work_dir=str(root/(part+'_work')),
                      fc_out=str(a.util_dir/'fc.out'),block_4bit_out=str(a.util_dir/'block_4bit.out'))
        tm.create_blocks();blocks[part]=tm
        reports[part]['named_outputs']=tm.named_output_report
        if part=='eval':
            reports[part]['block_equivalence']=verify_blocks(tm,path,(ih,iw))
            print('BLOCK_EQUIVALENCE_PASS',json.dumps(reports[part]['block_equivalence']),flush=True)
        else:
            tm.get_optimize_info(blocks['eval'].graph,blocks['eval'].buffer_size)
            reports[part]['zero_residual_shapes']=zero_residuals
            tm.create_parameters();tm.create_instruction();tm.create_tachyrt_model()
        data=tdict();data['tachy_model']=tm;tsave(str(root/(part+'_block.tachy')),data)
        (root/'verification.json').write_text(json.dumps(reports,indent=2))
    from tachy_compiler.compiler.runtime import main as runtime_main
    runtime_main([str(root/'comp_block.tachy'),str(root/'runtime')])
    print('COMPILE_FINISHED',root,flush=True)


if __name__=='__main__':main()
