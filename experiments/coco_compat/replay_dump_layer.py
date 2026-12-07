"""Replay a fixed, small single-convolution fixture via the vendor debug RPC.

This module does not boot, reset, or flash the device. Call it with the already
booted runtime and a bounded host-side timeout, inside the restoring wrapper.
It deliberately rejects nonsynthetic instruction geometry and addresses.
"""

import hashlib
import math
from pathlib import Path
import re
import struct

import numpy as np


def read_fixture_binaries(model_path):
    """Extract the original instruction and parameter payloads, with no rewrites."""
    data = Path(model_path).read_bytes()
    if len(data) > 65536:
        raise ValueError("Expected a small runtime fixture")
    offset = 0
    sections = {}
    while offset < len(data):
        if offset + 8 > len(data):
            raise ValueError("Truncated TACHY runtime section header")
        section, size = struct.unpack_from("<II", data, offset)
        offset += 8
        if section not in range(4) or section in sections or offset + size > len(data):
            raise ValueError("Invalid TACHY runtime section")
        sections[section] = data[offset:offset + size]
        offset += size
    if set(sections) != set(range(4)):
        raise ValueError("TACHY runtime fixture must contain all four sections")
    return sections[1], sections[3]


def fixture_shapes(inst, param):
    """Validate a raw SDK 8→8 diagonal-probe instruction and report HWC shapes."""
    if len(inst) != 32 or len(param) != 144:
        raise ValueError("Expected one 32-byte instruction and 144 parameter bytes")
    op, source_shape, geometry, destination, *addresses = struct.unpack(">8I", inst)
    if op != 0x4400 or destination != 0x10080001:
        raise ValueError("Expected block-zero 4-bit 1×1 Conv, no residual or activation")
    if tuple(addresses) != (0x11000000, 0x1D000000, 0, 0x20000000):
        raise ValueError("Expected the standard single-block synthetic memory layout")
    strides = {0x0500: 1, 0x0A00: 2}
    stride = strides.get(geometry)
    if stride is None:
        raise ValueError("Expected equal stride 1 or 2 without padding")
    h, w, c = (source_shape >> 10) & 0x3FF, source_shape & 0x3FF, source_shape >> 20
    if c != 8 or not 1 <= h <= 128 or not 1 <= w <= 208:
        raise ValueError("Expected an eight-channel fixture at most 128×208")
    out_h, out_w = (h + stride - 1) // stride, (w + stride - 1) // stride
    if out_h % 8 or out_w % 8:
        raise ValueError("Use output dimensions aligned to eight to avoid layout ambiguity")
    return (h, w, c), (out_h, out_w, c), stride


def replay_single_conv(rt, inst, param, frames, output_dir, *, interface="spi:host"):
    """Evaluate named (name, input_hwc, reference_hwc) frames with rt.dump_layer.

    Pass normalized FP16-exact values rather than pixels. The SDK sends raw
    bytes, so values are packed as big-endian FP16 in H,C,W order, matching
    vendor input_manager.cvt_input_binary and logit_manager.cvt_logit_order.
    An invalid-length or nonfinite reply is preserved as evidence, not parity.
    """
    input_shape, output_shape, stride = fixture_shapes(inst, param)
    records = []
    prepared = []
    expected_names = set()
    for name, frame, expected in frames:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name) or name in expected_names:
            raise ValueError("Replay frame names must be unique and filesystem-safe")
        expected_names.add(name)
        frame = np.asarray(frame, dtype=np.float32)
        expected = np.asarray(expected, dtype=np.float32)
        if frame.shape != input_shape or expected.shape != output_shape:
            raise ValueError("Replay input/reference shapes disagree with raw instruction")
        if not np.isfinite(frame).all() or not np.isfinite(expected).all():
            raise ValueError("Replay requires finite inputs and references")
        wire = np.ascontiguousarray(frame.transpose(0, 2, 1), dtype=">f2").view(np.uint8)
        if not np.array_equal(wire.view(">f2").transpose(0, 2, 1), frame):
            raise ValueError("Replay input must be exactly representable in FP16")
        prepared.append((name, wire, expected))
    if not 1 <= len(prepared) <= 8:
        raise ValueError("Provide one to eight named replay frames")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    previous = None
    expected_bytes = 2 * math.prod(output_shape)
    for i, (name, wire, expected) in enumerate(prepared):
        print(f"DUMP_LAYER_REQUEST {name} {wire.nbytes} input bytes", flush=True)
        reply = rt.dump_layer(
            np.frombuffer(inst, np.uint8), np.frombuffer(param, np.uint8),
            list(input_shape), [], [], list(output_shape), interface, input1=wire,
        )
        if reply is None:
            raise RuntimeError(f"dump_layer returned no payload: {rt.get_last_error_code()}")
        payload = bytes(reply)
        stem = out_dir / f"dump_layer_{i}_{name}"
        stem.with_suffix(".bin").write_bytes(payload)
        if len(payload) != expected_bytes:
            raise RuntimeError(
                f"Dump-layer byte count mismatch: {len(payload)} != {expected_bytes}"
            )
        h, w, c = output_shape
        actual = np.frombuffer(payload, dtype=">f2").reshape(h, c, w).transpose(0, 2, 1)
        actual = actual.astype(np.float32)
        np.save(stem.with_suffix(".npy"), actual)
        if not np.isfinite(actual).all():
            raise RuntimeError("Dump-layer reply contains nonfinite values")
        wrong = actual != expected
        peak = float(np.abs(actual - expected).max())
        records.append({
            "name": name,
            "input_sha256": hashlib.sha256(wire).hexdigest(),
            "output_sha256": hashlib.sha256(payload).hexdigest(),
            "wrong_elements": int(wrong.sum()),
            "max_absolute_error": peak,
            "wrong_equal_previous_output": (
                None if previous is None else int((wrong & (actual == previous)).sum())
            ),
            "wrong_rows": np.flatnonzero(wrong.any(axis=(1, 2))).tolist(),
        })
        previous = actual
    return {
        "protocol": "dump_layer fp16-be H,C,W (vendor binary layout)",
        "input_hwc": input_shape,
        "output_hwc": output_shape,
        "stride": stride,
        "instruction_sha256": hashlib.sha256(inst).hexdigest(),
        "parameters_sha256": hashlib.sha256(param).hexdigest(),
        "frames": records,
    }
