#!/usr/bin/env python3
"""Run explicit SDK layer/block/runtime stages for prepared BSNet ONNX exports."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from fix_transpose_padding import fix


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--deploy', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--util-dir', type=Path, required=True)
    p.add_argument('--logit-order', type=int, nargs='*', default=[5, 3, 0, 4, 2, 1],
                   help='Pass without indices to retain SDK order for a single-block graph')
    p.add_argument('--size', type=int, nargs=2, metavar=('H', 'W'), default=(256, 416))
    p.add_argument('--channels',type=int,default=3)
    p.add_argument('--no-scaler', action='store_true',
                   help='Omit the hardware scaler when diagnosing preformatted host inputs')
    args = p.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    reports = {}
    for part in ('eval', 'comp'):
        reports[part] = fix(args.deploy / f'{part}.onnx', root / f'{part}.onnx')
    (root / 'equivalence.json').write_text(json.dumps(reports, indent=2))

    def run(module, *parts):
        command = [sys.executable, '-m', module, *map(str, parts)]
        print('RUN', command, flush=True)
        subprocess.run(command, cwd=root, check=True)

    for part in ('eval', 'comp'):
        run('tachy_compiler.compiler.lint', root / f'{part}.onnx')
        subprocess.run([sys.executable, str(Path(__file__).with_name('onnx_bsnet_to_tachy.py')),
                        str(root / f'{part}.onnx'), str(root / f'{part}.tachy')], cwd=root, check=True)
        common = ['1', *map(str, args.size), str(args.channels), '--default_pad_order=up_left',
                  '--default_pad_mode=dynamic', '--strategy_gap=serial',
                  f'--work_dir={root / (part+"_work")}',
                  f'--fc_out={args.util_dir / "fc.out"}',
                  f'--block_4bit_out={args.util_dir / "block_4bit.out"}']
        if args.logit_order:
            common.extend(['--logit_order', *map(str, args.logit_order)])
        if args.no_scaler:
            common.append('--no-scaler')
        if part == 'comp':
            common.append(f'--ref_file={root / "eval.tachy"}')
        run('tachy_compiler.compiler.tachy_block', root / f'{part}.tachy',
            root / f'{part}_block.tachy', *common)
    run('tachy_compiler.compiler.runtime', root / 'comp_block.tachy', root / 'runtime')
    print('COMPILE_FINISHED', root, flush=True)


if __name__ == '__main__':
    main()
