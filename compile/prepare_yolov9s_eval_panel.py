#!/usr/bin/env python3
"""Build an eight-scene fixed-test panel for hardware vs eval ONNX checks."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from shutil import copyfile, rmtree
from tempfile import mkdtemp

import cv2
import numpy as np
import onnxruntime as ort


CLASSES = ["person", "banner", "chair", "table_leg"]
HEADS = ["box8", "box16", "box32", "cls8", "cls16", "cls32"]
HEAD_SHAPES = [
    (1, c, 256 // s, 416 // s) for c in [64, 4] for s in [8, 16, 32]
]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else _sha(f)


def _sha(f):
    digest = hashlib.sha256()
    for chunk in iter(lambda: f.read(1 << 20), b""):
        digest.update(chunk)
    return digest.hexdigest()


def load_test(path):
    groups = defaultdict(list)
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    seen_non_test = {r["image_sha256"] for r in rows if r["split"] != "test"}
    for row in rows:
        if row["split"] == "test":
            groups[row["group"]].append(row)
    return groups, seen_non_test


def choose(rows, seen_non_test):
    counts = Counter(cls for row in rows for cls in row["classes"])
    common = {c for c, count in counts.items() if count * 20 >= len(rows)}
    safe = [r for r in rows if r["image_sha256"] not in seen_non_test]
    if not safe:
        raise ValueError(f"No test-only image digest in {rows[0]['group']}")
    best = max(len(set(r["classes"]) & common) for r in safe)
    pool = sorted(
        (r for r in safe if len(set(r["classes"]) & common) == best),
        key=lambda r: r["image"],
    )
    return pool[(len(pool) - 1) // 2], len(pool), sorted(common)


def letterbox(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unreadable image: {path}")
    h, w = image.shape[:2]
    scale = min(256 / h, 416 / w)
    rh, rw = round(h * scale), round(w * scale)
    top, left = round((256 - rh) / 2 - .1), round((416 - rw) / 2 - .1)
    rgb = np.full((256, 416, 3), 114, np.uint8)
    rgb[top:top + rh, left:left + rw] = cv2.resize(image, (rw, rh))[:, :, ::-1]
    geometry = dict(
        source_hwc=[h, w, 3], resized_hw=[rh, rw], pad_xyxy=[
            left, top, 416 - rw - left, 256 - rh - top
        ], scale_xy=[rw/w, rh/h], pad_value=114
    )
    return rgb, geometry


def labels(path, geometry):
    h, w, _ = geometry["source_hwc"]
    left, top, *_ = geometry["pad_xyxy"]
    sx, sy = geometry["scale_xy"]
    gt = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        cls_s, *coordinates = line.split()
        cls = int(cls_s)
        cx, cy, bw, bh = map(float, coordinates)
        if not (0 <= cls < len(CLASSES) and 0 <= cx <= 1 and 0 <= cy <= 1
                and 0 < bw <= 1 and 0 < bh <= 1):
            raise ValueError(f"Malformed YOLO label at {path}: {line}")
        x1, y1, x2, y2 = ((cx-bw/2)*w, (cy-bh/2)*h, (cx+bw/2)*w, (cy+bh/2)*h)
        gt.append(dict(class_id=cls, class_name=CLASSES[cls], yolo_xywh=[cx,cy,bw,bh],
                       source_xyxy=[x1,y1,x2,y2],
                       input_xyxy=[x1*sx+left,y1*sy+top,x2*sx+left,y2*sy+top]))
    return gt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--eval-onnx", type=Path, required=True)
    p.add_argument("--crosscheck-onnx", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    groups, exclusions = load_test(a.manifest)
    if len(groups) != 9 or sum(map(len, groups.values())) != 3019:
        raise ValueError("Expected Model A fixed test split with 3,019 images in 9 groups")
    omit = "BB_day/chair_table_05"
    if omit not in groups or "BB_day/chair_table_04" not in groups:
        raise ValueError("Expected both BB_day/chair_table scene folders")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    actual, oracle = (
        ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        for path in [a.eval_onnx, a.crosscheck_onnx]
    )
    temp = Path(mkdtemp(prefix=f".{a.output.name}.", dir=a.output.parent))
    frames = []
    try:
        for i, group in enumerate((g for g in sorted(groups) if g != omit), 1):
            row, eligible_count, common = choose(groups[group], exclusions)
            image, label = Path(row["absolute_image"]), Path(row["absolute_label"])
            if (sha(image), sha(label)) != (row["image_sha256"], row["label_sha256"]):
                raise ValueError(f"Dataset manifest checksum mismatch for {image} or {label}")
            rgb, geom = letterbox(image)
            if geom["source_hwc"][:2] != [row["height"], row["width"]]:
                raise ValueError(f"Dataset manifest dimensions mismatch for {image}")
            gt = labels(label, geom)
            counts = Counter(b["class_id"] for b in gt)
            if dict(counts) != {int(k): v for k,v in row["class_object_counts"].items()}:
                raise ValueError(f"Dataset manifest class counts mismatch for {label}")
            inp = rgb.transpose(2,0,1)[None].astype(np.float32) / np.float32(255)
            ref = actual.run(HEADS, {"images": inp})
            compare = oracle.run(HEADS, {"images": inp})
            checks = {}
            for name, shape, arr, expected in zip(HEADS, HEAD_SHAPES, ref, compare, strict=True):
                if arr.shape != shape or arr.dtype != np.float32 or not np.isfinite(arr).all():
                    raise ValueError(f"Invalid eval output {name}: {arr.shape} {arr.dtype}")
                np.testing.assert_allclose(arr, expected, atol=.002, rtol=.001)
                error = arr - expected
                checks[name] = dict(max_abs=float(np.max(np.abs(error))),
                                    relative_l2=float(np.linalg.norm(error) /
                                                      (np.linalg.norm(expected) + 1e-9)))
            frame_id = f"frame{i:02d}"
            (temp / frame_id).mkdir()
            input_name, ref_name = f"{frame_id}/input.npy", f"{frame_id}/reference.npz"
            np.save(temp / input_name, rgb, allow_pickle=False)
            np.savez(temp / ref_name, **{f"head{j}": v for j,v in enumerate(ref)})
            frames.append(dict(id=frame_id, input=input_name, reference=ref_name,
                               source_image=str(image), source_image_relative=row["image"],
                               source_label=str(label), source_shape=geom["source_hwc"],
                               image_sha256=row["image_sha256"], label_sha256=row["label_sha256"],
                               input_sha256=sha(temp / input_name),
                               reference_sha256=sha(temp / ref_name), group=group, split="test",
                               letterbox=geom, gt_class_ids=sorted(counts),
                               gt_classes=[CLASSES[k] for k in sorted(counts)],
                               gt_class_counts={CLASSES[k]: counts[k] for k in sorted(counts)},
                               gt_boxes=gt, eligible_in_group=eligible_count,
                               common_group_class_ids=common, onnx_crosscheck=checks))
            print(frame_id, row["image"], dict(counts), flush=True)
        coverage = Counter(g for row in frames for g in row["gt_classes"])
        if set(coverage) != set(CLASSES):
            raise ValueError(f"Expected GT coverage of every class, found {dict(coverage)}")
        metadata = dict(
            frames=frames, class_names=CLASSES, head_order=HEADS, head_shapes=HEAD_SHAPES,
            input_shape=[256,416,3], input_dtype="uint8", input_color="RGB",
            normalization="RGB HWC uint8 to NCHW float32 / 255",
            confidence=.25, nms_iou=.5, reg_max=16, strides=[8,16,32],
            dataset_manifest=str(a.manifest), dataset_manifest_sha256=sha(a.manifest),
            dataset_test_images=3019, dataset_test_groups=9,
            eval_onnx=str(a.eval_onnx), eval_onnx_sha256=sha(a.eval_onnx),
            crosscheck_onnx=str(a.crosscheck_onnx), crosscheck_onnx_sha256=sha(a.crosscheck_onnx),
            gt_class_frame_coverage=dict(coverage), omitted_group=omit,
            selection=("One held-out image per group, omitting chair_table_05 in favor of "
                       "chair_table_04 in the same BB_day class family. Exclude exact "
                       "image hashes seen in train or validation. Maximize presence of "
                       "GT classes present in at least 5% of a group, then select the "
                       "lower median lexical source path among tied images. No predictions "
                       "were used in frame selection."),
            scope="Eight-frame diagnostic panel for cross-device parity, not test-set performance.",
        )
        (temp / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
        copyfile(__file__, temp / "prepare_yolov9s_eval_panel.py")
        temp.rename(a.output)
    finally:
        if temp.exists():
            rmtree(temp)
    print("PANEL_COMPLETE", a.output, dict(coverage), flush=True)


if __name__ == "__main__":
    main()
