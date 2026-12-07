#!/usr/bin/env python3
"""Prepare a deterministic stored-image axes diagnostic without a camera or NPU."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from shutil import copyfile, rmtree
from tempfile import mkdtemp

import numpy as np
import onnxruntime as ort

from prepare_yolov9s_eval_panel import CLASSES, HEADS, HEAD_SHAPES, labels, letterbox, load_test, sha


def select(groups, exclusions, per_group):
    """Select a time-bin midpoint per group. Deduplicate in stable group/path order."""
    chosen = []
    used = set(exclusions)
    eligible = {}
    for group, rows in sorted(groups.items()):
        pool = []
        for row in sorted(rows, key=lambda r: r['image']):
            digest = row['image_sha256']
            if digest not in used:
                used.add(digest)
                pool.append(row)
        if len(pool) < per_group:
            raise ValueError(f'{group}: {len(pool)} unique eligible frames, need {per_group}')
        eligible[group] = len(pool)
        for bin_idx in range(per_group):
            lo = bin_idx * len(pool) // per_group
            hi = (bin_idx + 1) * len(pool) // per_group
            mid = (lo + hi - 1) // 2
            chosen.append((bin_idx, group, lo, hi, mid, pool[mid]))
    return sorted(chosen, key=lambda item: (item[0], item[1])), eligible


def build(args):
    prior = json.loads(args.prior_panel.read_text())
    groups, original_exclusions = load_test(args.manifest)
    _, adaptation_exclusions = load_test(args.adaptation_manifest)
    if len(groups) != 9 or sum(map(len, groups.values())) != 3019:
        raise ValueError('Expected Model A fixed test split with 3,019 images in nine groups')
    models = [Path(prior[k]) for k in ('eval_onnx', 'crosscheck_onnx')]
    for key, path in zip(('eval_onnx', 'crosscheck_onnx'), models, strict=True):
        if sha(path) != prior[key + '_sha256']:
            raise ValueError(f'Panel v1 compiler reference changed: {path}')
    if sha(args.manifest) != prior['dataset_manifest_sha256']:
        raise ValueError('Panel v1 fixed test manifest changed')
    prior_exclusions = {r['image_sha256'] for r in prior['frames']}
    chosen, eligible = select(groups, original_exclusions | adaptation_exclusions | prior_exclusions,
                              args.per_group)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    actual, oracle = (ort.InferenceSession(str(p), options, providers=['CPUExecutionProvider']) for p in models)
    temp = Path(mkdtemp(prefix=f'.{args.output.name}.', dir=args.output.parent))
    frames = []
    try:
        for i, (bin_idx, group, lo, hi, mid, row) in enumerate(chosen, 1):
            image, label = Path(row['absolute_image']), Path(row['absolute_label'])
            if (sha(image), sha(label)) != (row['image_sha256'], row['label_sha256']):
                raise ValueError(f'Dataset manifest checksum mismatch for {image} or {label}')
            rgb, geometry = letterbox(image)
            if geometry['source_hwc'][:2] != [row['height'], row['width']]:
                raise ValueError(f'Dataset manifest dimensions mismatch for {image}')
            gt = labels(label, geometry)
            counts = Counter(box['class_id'] for box in gt)
            if dict(counts) != {int(k): v for k, v in row['class_object_counts'].items()}:
                raise ValueError(f'Dataset manifest class counts mismatch for {label}')
            inp = rgb.transpose(2, 0, 1)[None].astype(np.float32) / np.float32(255)
            ref = actual.run(HEADS, {'images': inp})
            expected = oracle.run(HEADS, {'images': inp})
            checks = {}
            for name, shape, arr, other in zip(HEADS, HEAD_SHAPES, ref, expected, strict=True):
                if arr.shape != shape or arr.dtype != np.float32 or not np.isfinite(arr).all():
                    raise ValueError(f'Invalid eval output {name}: {arr.shape} {arr.dtype}')
                np.testing.assert_allclose(arr, other, atol=.002, rtol=.001)
                error = arr - other
                checks[name] = dict(max_abs=float(np.abs(error).max()),
                                    relative_l2=float(np.linalg.norm(error) / (np.linalg.norm(other) + 1e-9)))
            key = f'ext{i:02d}'
            (temp / key).mkdir()
            input_name, ref_name = f'{key}/input.npy', f'{key}/reference.npz'
            np.save(temp / input_name, rgb, allow_pickle=False)
            np.savez(temp / ref_name, **{f'head{j}': v for j, v in enumerate(ref)})
            frames.append(dict(
                id=key, input=input_name, reference=ref_name, input_sha256=sha(temp / input_name),
                reference_sha256=sha(temp / ref_name), source_image=str(image), source_label=str(label),
                source_image_relative=row['image'], image_sha256=row['image_sha256'], label_sha256=row['label_sha256'],
                source_shape=geometry['source_hwc'], group=group, split='test', letterbox=geometry,
                gt_class_ids=sorted(counts), gt_classes=[CLASSES[k] for k in sorted(counts)],
                gt_class_counts={CLASSES[k]: counts[k] for k in sorted(counts)}, gt_boxes=gt,
                selection_bin=bin_idx, eligible_in_group=eligible[group],
                selection_bin_limits=[lo, hi], selected_index=mid, onnx_crosscheck=checks,
            ))
            print(key, row['image'], dict(counts), flush=True)
        frame_counts = Counter(cls for f in frames for cls in f['gt_classes'])
        gt_counts = Counter(box['class_name'] for f in frames for box in f['gt_boxes'])
        if set(frame_counts) != set(CLASSES):
            raise ValueError(f'Expected GT coverage of every class, found {dict(frame_counts)}')
        meta = {k: prior[k] for k in (
            'class_names', 'head_order', 'head_shapes', 'input_shape', 'input_dtype', 'input_color',
            'normalization', 'confidence', 'nms_iou', 'reg_max', 'strides', 'dataset_manifest',
            'dataset_manifest_sha256', 'dataset_test_images', 'dataset_test_groups', 'eval_onnx',
            'eval_onnx_sha256', 'crosscheck_onnx', 'crosscheck_onnx_sha256',
        )}
        batch_ids = [f'batch{i//8+1:02d}.json' for i in range(0, len(frames), 8)]
        meta.update(
            frames=frames, gt_iou=.5, gt_class_box_counts=dict(gt_counts), gt_class_frame_coverage=dict(frame_counts),
            gt_curation_scope='Existing fixed-test labels, not a full manual review of these frames.',
            adaptation_dataset_manifest=str(args.adaptation_manifest),
            adaptation_dataset_manifest_sha256=sha(args.adaptation_manifest),
            prior_panel_manifest=str(args.prior_panel), prior_panel_manifest_sha256=sha(args.prior_panel),
            exclusions=dict(original_train_val_hashes=len(original_exclusions),
                            adaptation_train_val_hashes=len(adaptation_exclusions),
                            prior_panel_hashes=len(prior_exclusions)),
            eligible_per_group=eligible, frames_per_group=args.per_group, batch_manifest_files=batch_ids,
            selection=('For each capture folder, sort by lexical source filename and exclude exact image digests '
                       'from original/adaptation train or validation, panel v1, and earlier eligible examples. '
                       'Divide eligible sequence into equal-count bins and select the lower midpoint in each. '
                       'Output bin-major order with capture folders interleaved. Neither predictions nor labels '
                       'determine selection. All four classes checked for nonzero GT support after sampling.'),
            scope=('Equal weight per capture folder. Correlated frames, possible repeated physical backgrounds '
                   'and incomplete labels. This is a cross-device parity diagnostic, not an accuracy leaderboard '
                   'or an independently drawn production test.'),
        )
        (temp / 'manifest.json').write_text(json.dumps(meta, indent=2) + '\n')
        for start, filename in zip(range(0, len(frames), 8), batch_ids, strict=True):
            subset = {**meta, 'frames': frames[start:start + 8], 'parent_manifest': 'manifest.json'}
            (temp / filename).write_text(json.dumps(subset, indent=2) + '\n')
        (temp / 'README.md').write_text(
            '# Stored-frame axes diagnostic\n\n'
            f'{len(frames)} frames from {len(groups)} fixed test capture folders. {meta["selection"]}\n\n'
            f'Box counts {dict(gt_counts)}. Frame coverage {dict(frame_counts)}. Cutoffs are confidence '
            f'{meta["confidence"]}, NMS IoU {meta["nms_iou"]}, and GT IoU {meta["gt_iou"]}.\n\n'
            'Use `manifest.json` for the full panel, or `batch01.json` and subsequent batch manifests '
            'with an eight-frame capped runner. Inputs and references are relative to the manifest directory. '
            'References were prepared on GPU-host CPU using the same hash-pinned axes and oracle ONNX as v1. '
            'No training or camera capture occurred.\n\n'
            f'{meta["scope"]}\n'
        )
        for source in (Path(__file__), Path(__file__).with_name('prepare_yolov9s_eval_panel.py')):
            copyfile(source, temp / source.name)
        temp.rename(args.output)
    finally:
        if temp.exists():
            rmtree(temp)
    print('ESTIMATOR_PANEL_COMPLETE', args.output, len(frames), dict(gt_counts), flush=True)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--adaptation-manifest', type=Path, required=True)
    p.add_argument('--prior-panel', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--per-group', type=int, default=6, choices=range(6, 9))
    args = p.parse_args()
    if args.output.exists():
        p.error(f'Output already exists: {args.output}')
    build(args)


if __name__ == '__main__':
    main()
