#!/usr/bin/env python3
"""SDK0.2.3 ConvTranspose layout adapter, gated by whole-graph equivalence."""
import argparse
import json
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort
from tachy_compiler.compiler.onnx2tachy import ONNXtoTACHY
from tachy_compiler.compiler.tachy_format import tdict, tsave
from tachy_compiler.compiler.graph import build, feed_inputs, feed_layers


def convert(source, target, *, atol=1e-4, relative_l2_limit=None):
    tm = ONNXtoTACHY(onnx.load(str(source), load_external_data=True))
    tm.shrink_graph().cascade_concatenate().cascade_maxpool()
    changed = []
    for node in tm.graph.nodes.values():
        if node['op_type'] != 'ConvTranspose':
            continue
        cfg = node['configs']
        if cfg.get('group', 1) != 1 or cfg.get('dilations', [1, 1]) != [1, 1]:
            raise ValueError('Only ungrouped, undilated BSNet transpose convolutions supported')
        # ONNX IOHW -> SDK regular-convolution HWIO after zero insertion.
        # SDK0.2.3 leaves ConvTranspose IOHW untouched but executes as HWIO.
        node['params'][0] = node['params'][0].transpose(2, 3, 0, 1)[::-1, ::-1].copy()
        changed.append(node['name'])
    inputs, layers, _ = build(tm.graph, default_pad_order='up_left', default_pad_mode='dynamic')
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(source), options, providers=['CPUExecutionProvider'])
    inp = session.get_inputs()[0]
    output_names = [o.name for o in session.get_outputs()]
    errors = []
    relative_errors = []
    for seed in (0, 1):
        x = np.random.default_rng(seed).random(inp.shape, dtype=np.float32)
        reference = session.run(None, {inp.name: x})
        feed_inputs(inputs, x.transpose(0, 2, 3, 1))
        feed_layers(inputs, layers)
        by_output = {}
        for node in tm.graph.nodes.values():
            for name, value in zip(node['outputs'], layers[node['name']].o):
                by_output[name] = value.transpose(0, 3, 1, 2)
        for name, expected in zip(output_names, reference):
            actual = by_output[name]
            np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=atol)
            relative = float(np.linalg.norm(actual-expected)/(np.linalg.norm(expected)+1e-9))
            if relative_l2_limit is not None and relative > relative_l2_limit:
                raise AssertionError(f'Layer graph relative L2 {relative} > {relative_l2_limit}')
            relative_errors.append(relative)
            errors.append(float(np.max(np.abs(actual-expected))))
    result = tdict()
    result['tachy_layer_model'] = tm
    tsave(str(target), result)
    report = {'adapter': 'SDK0.2.3 ConvTranspose IOHW->flipped HWIO',
              'changed_nodes': changed, 'checked_inputs': 2,
              'checked_outputs_per_input': len(output_names), 'max_absolute_error': max(errors),
              'absolute_tolerance': atol, 'relative_l2_limit': relative_l2_limit,
              'max_relative_l2': max(relative_errors)}
    target.with_suffix('.equivalence.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('target', type=Path)
    a = p.parse_args()
    convert(a.source, a.target)
