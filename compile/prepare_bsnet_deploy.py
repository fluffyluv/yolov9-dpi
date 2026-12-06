#!/usr/bin/env python3
"""Prepare trusted, same-architecture BSNet pre/opt checkpoints for SDK0.2.3."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import torch
from tachy_compiler.platform_converter.deploy_pt_yolov9 import overwrite_xwn


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pre', type=Path, required=True)
    p.add_argument('--opt', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    # This process loads only our locally generated, trusted training checkpoints.
    pre = torch.load(args.pre, map_location='cpu', weights_only=False)['model'].float().eval()
    opt = torch.load(args.opt, map_location='cpu', weights_only=False)['model'].float().eval()
    comp, verify = deepcopy(pre), deepcopy(pre)
    comp.load_state_dict(opt.state_dict(), strict=True)
    verify.load_state_dict(opt.state_dict(), strict=True)
    overwrite_xwn(opt, verify)
    export_error = 0.
    # Check actual training-time XWN/pruning forward against baked export weights.
    with torch.no_grad():
        for seed in (0, 1):
            generator = torch.Generator().manual_seed(seed)
            sample = torch.rand(1, 3, 256, 416, generator=generator)
            for expected, actual in zip(opt(sample), verify(sample)):
                torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-4)
                export_error = max(export_error, float((actual-expected).abs().max()))
    for name, model in [('eval', verify), ('comp', comp)]:
        torch.save(model, args.output / f'{name}.pt')
        with torch.no_grad():
            outputs = model(torch.zeros(1, 3, 256, 416))
        if len(outputs) != 6:
            raise RuntimeError('Expected compile DDetect raw six-head outputs')
        torch.onnx.export(model, torch.zeros(1, 3, 256, 416),
                          str(args.output / f'{name}.onnx'), opset_version=18,
                          input_names=['images'], output_names=[f'head{i}' for i in range(6)],
                          do_constant_folding=True, dynamo=False)
    (args.output / 'provenance.json').write_text(json.dumps({
        'pre': str(args.pre), 'opt': str(args.opt),
        'pre_sha256': hashlib.sha256(args.pre.read_bytes()).hexdigest(),
        'opt_sha256': hashlib.sha256(args.opt.read_bytes()).hexdigest(),
        'shape': [1, 3, 256, 416], 'raw_heads': 6,
        'training_vs_export_checked_inputs': 2,
        'training_vs_export_max_absolute_error': export_error,
        'purpose': 'compiler pipeline smoke, not accuracy validation'}, indent=2))
    print('Prepared eval/comp PT and ONNX:', args.output)


if __name__ == '__main__':
    main()
