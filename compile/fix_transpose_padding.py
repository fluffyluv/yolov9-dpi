#!/usr/bin/env python3
"""Express positive output_padding as smaller trailing pads, checking equivalence."""
import argparse
import json
from pathlib import Path
import numpy as np
import onnx
from onnx import helper
import onnxruntime as ort


def fix(source, target):
    model = onnx.load(str(source), load_external_data=True)
    changed = []
    # YOLOv5 SPPF uses k5/s1/p2; two k3/s1/p1 pools are exactly equivalent.
    for node in list(model.graph.node):
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        if node.op_type == 'MaxPool' and list(attrs.get('kernel_shape', [])) == [5, 5]:
            if (list(attrs.get('strides', [1, 1])) != [1, 1]
                    or list(attrs.get('pads', [])) != [2, 2, 2, 2]
                    or attrs.get('ceil_mode', 0) or len(node.output) != 1):
                raise ValueError('Only exact SPPF k5/s1/p2 decomposition is supported')
            middle = node.output[0] + '_pool3_middle'
            replacements = [helper.make_node('MaxPool', [node.input[0]], [middle],
                                            name=node.name+'_first3', kernel_shape=[3,3],
                                            strides=[1,1], pads=[1,1,1,1]),
                            helper.make_node('MaxPool', [middle], [node.output[0]],
                                            name=node.name+'_second3', kernel_shape=[3,3],
                                            strides=[1,1], pads=[1,1,1,1])]
            index = list(model.graph.node).index(node)
            model.graph.node.remove(node)
            for offset, replacement in enumerate(replacements):
                model.graph.node.insert(index+offset,replacement)
            changed.append(node.name+':pool5_to_two_pool3')
    for node in model.graph.node:
        if node.op_type != 'ConvTranspose':
            continue
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        extra = list(attrs.get('output_padding', [0, 0]))
        if not any(extra):
            continue
        pads = list(attrs.get('pads', [0, 0, 0, 0]))
        if any(pads[i+2] < extra[i] for i in range(2)):
            raise ValueError('Cannot represent output_padding using nonnegative trailing pads')
        pads[2:] = [pads[i+2]-extra[i] for i in range(2)]
        for a in list(node.attribute):
            if a.name in ('pads', 'output_padding'):
                node.attribute.remove(a)
        node.attribute.extend([helper.make_attribute('pads', pads),
                               helper.make_attribute('output_padding', [0, 0])])
        changed.append(node.name)
    onnx.checker.check_model(model)
    onnx.save_model(model, str(target))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    left = ort.InferenceSession(str(source), options, providers=['CPUExecutionProvider'])
    right = ort.InferenceSession(str(target), options, providers=['CPUExecutionProvider'])
    inp = left.get_inputs()[0]
    max_error = 0.
    for seed in (0, 1):
        x = np.random.default_rng(seed).random(inp.shape, dtype=np.float32)
        for a, b in zip(left.run(None, {inp.name: x}), right.run(None, {inp.name: x})):
            np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-5)
            max_error = max(max_error, float(np.max(np.abs(a-b))))
    return {'changed_nodes': changed, 'two_input_equivalence_checked': True,
            'max_absolute_error': max_error}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('target', type=Path)
    a = p.parse_args()
    print(json.dumps(fix(a.source, a.target)))
