#!/usr/bin/env python3
"""Experimental lowering of simultaneous 2D downsampling into two axis steps."""

from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto
import onnxruntime as ort


def split_height_first(source: Path, target: Path) -> dict:
    model = onnx.load(str(source))
    graph = model.graph
    initializers = {v.name: v for v in graph.initializer}
    occupied = set(initializers)
    occupied.update(v for n in graph.node for v in (*n.input, *n.output))
    nodes = []
    changed = []
    for index, node in enumerate(graph.node):
        attrs = {v.name: helper.get_attribute_value(v) for v in node.attribute}
        if node.op_type != 'Conv' or attrs.get('strides') != [2, 2]:
            nodes.append(node)
            continue
        if (attrs.get('auto_pad', b'NOTSET') != b'NOTSET'
                or len(node.output) != 1 or node.input[1] not in initializers):
            raise ValueError(f'Explicit padding and static Conv weights required: {node.name}')
        hidden = f'__split_stride_{index}_height'
        weight = f'__split_stride_{index}_picker'
        if hidden in occupied or weight in occupied:
            raise ValueError('Stride rewrite tensor name collision')
        channels = initializers[node.input[1]].dims[0]
        if initializers[node.input[1]].data_type != TensorProto.FLOAT:
            raise ValueError(f'Expected FP32 Conv weights: {node.name}')
        attrs['strides'] = [2, 1]
        nodes.append(helper.make_node('Conv', list(node.input), [hidden],
                                      name=node.name, **attrs))
        graph.initializer.append(numpy_helper.from_array(
            np.eye(channels, dtype=np.float32)[:, :, None, None], weight))
        nodes.append(helper.make_node('Conv', [hidden,weight], list(node.output),
                                      name=hidden+'_width',kernel_shape=[1,1],
                                      strides=[1,2],pads=[0,0,0,0]))
        changed.append({'node':node.name,'channels':int(channels)})
    if not changed:
        raise ValueError('No eligible stride-2 convolutions found')
    del graph.node[:]
    graph.node.extend(nodes)
    onnx.checker.check_model(model)
    onnx.save(model, str(target))
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=2
    original=ort.InferenceSession(str(source),opts,providers=['CPUExecutionProvider'])
    rewritten=ort.InferenceSession(str(target),opts,providers=['CPUExecutionProvider'])
    original_input=original.get_inputs()[0]
    shape=original_input.shape
    if not all(isinstance(dim,int) for dim in shape):
        raise ValueError('Expected a static input shape for the numerical gate')
    errors=[]
    for seed in (41,42):
        x=np.random.default_rng(seed).random(shape,dtype=np.float32)
        before=original.run(None,{original_input.name:x})
        after=rewritten.run(None,{original_input.name:x})
        for a,b in zip(before,after,strict=True):
            np.testing.assert_allclose(a,b,atol=1e-4,rtol=1e-4)
            diff=b-a
            errors.append({'seed':seed,'max_abs':float(np.max(np.abs(diff))),
                           'relative_l2':float(np.linalg.norm(diff)/(np.linalg.norm(a)+1e-9))})
    return {'rewritten':changed,'software_equivalence':errors}
