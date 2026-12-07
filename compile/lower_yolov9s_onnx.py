#!/usr/bin/env python3
"""Fold shape constants and express static channel Slice as fixed 1x1 Conv.

This is compiler preparation, not an architecture change to the learned model.
Whole-graph ONNXRuntime equivalence is mandatory on two deterministic inputs.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper
import onnxruntime as ort


def lower(source, output):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    optimized = output.with_suffix('.constant_folded.onnx')
    options.optimized_model_filepath = str(optimized)
    ort.InferenceSession(str(source), options, providers=['CPUExecutionProvider'])
    model = onnx.shape_inference.infer_shapes(onnx.load(str(optimized)))
    shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
              for v in [*model.graph.input, *model.graph.value_info, *model.graph.output]}
    values = {p.name: numpy_helper.to_array(p) for p in model.graph.initializer}
    for node in model.graph.node:
        if node.op_type == 'Constant':
            for a in node.attribute:
                if a.name == 'value':
                    values[node.output[0]] = numpy_helper.to_array(a.t)
    changed = []
    for node in list(model.graph.node):
        if node.op_type != 'Slice':
            continue
        starts, ends, axes, steps = [values[name].reshape(-1).tolist() if name else None
                                    for name in list(node.input[1:]) + ['']*(5-len(node.input))]
        axes = axes if axes is not None else list(range(len(starts)))
        steps = steps if steps is not None else [1]*len(starts)
        shape = shapes[node.input[0]]
        if len(shape) != 4 or axes != [1] or steps != [1]:
            raise ValueError(f'Only static contiguous NCHW channel slices supported: {node.name}')
        channels = shape[1]
        indices = np.arange(channels)[slice(starts[0], ends[0], 1)]
        weights = np.zeros((len(indices), channels, 1, 1), np.float32)
        weights[np.arange(len(indices)), indices, 0, 0] = 1.
        key = node.output[0]+'_selection_weight'
        model.graph.initializer.append(numpy_helper.from_array(weights, key))
        replacement = helper.make_node('Conv', [node.input[0], key], list(node.output),
                                        name=node.name+'_channel_select', kernel_shape=[1, 1],
                                        strides=[1, 1], pads=[0, 0, 0, 0])
        index = list(model.graph.node).index(node)
        model.graph.node.remove(node)
        model.graph.node.insert(index, replacement)
        changed.append({'node': node.name, 'input_channels': channels,
                        'output_channels': len(indices)})
    # Shape-folding leaves unused scalar constants and their initializers behind.
    used = {name for n in model.graph.node for name in n.input}
    for n in list(model.graph.node):
        if n.op_type == 'Constant' and all(name not in used for name in n.output):
            model.graph.node.remove(n)
    for p in list(model.graph.initializer):
        if p.name not in used:
            model.graph.initializer.remove(p)
    onnx.checker.check_model(model)
    onnx.save(model, str(output))
    options = ort.SessionOptions(); options.intra_op_num_threads = 2
    left = ort.InferenceSession(str(source), options, providers=['CPUExecutionProvider'])
    right = ort.InferenceSession(str(output), options, providers=['CPUExecutionProvider'])
    error = 0.
    for seed in (0, 1):
        x = np.random.default_rng(seed).random(left.get_inputs()[0].shape, dtype=np.float32)
        for ref, got in zip(left.run(None, {left.get_inputs()[0].name: x}),
                            right.run(None, {right.get_inputs()[0].name: x})):
            np.testing.assert_allclose(got, ref, rtol=1e-3, atol=1e-4)
            error = max(error, float(np.max(np.abs(got-ref))))
    report = {'channel_slice_lowerings': changed, 'two_input_equivalence': True,
              'max_absolute_error': error}
    output.with_suffix('.lowering.json').write_text(json.dumps(report, indent=2))
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path); p.add_argument('output', type=Path)
    a = p.parse_args()
    print(json.dumps(lower(a.source, a.output), indent=2))
