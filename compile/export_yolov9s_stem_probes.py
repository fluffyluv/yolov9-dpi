#!/usr/bin/env python3
"""Export read-only YOLOv9s stem cuts and preserve original compiled prefix bytes."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import struct

import numpy as np
import onnx
import onnxruntime as ort


STAGES = {
    "stem0": "/model.0/act/LeakyRelu_output_0",
    "before_average": "/model.2/cv4/act/LeakyRelu_output_0",
    "after_average": "/model.3/average/Conv_output_0",
    "stem1": "/model.1/act/LeakyRelu_output_0",
    "aconv0": "/model.3/cv1/act/LeakyRelu_output_0",
    "backbone_p5": "/model.8/cv4/act/LeakyRelu_output_0",
    "before_upsample": "/model.9/cv5/act/LeakyRelu_output_0",
    "after_upsample": "/model.10/ConvTranspose_output_0",
}
DEFAULT_STAGES = ["stem0", "before_average", "after_average", "stem1", "aconv0"]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_runtime(path):
    data = path.read_bytes()
    offset, parts = 0, {}
    while offset < len(data):
        code, size = struct.unpack_from("<II", data, offset)
        offset += 8
        if code in parts or offset + size > len(data):
            raise ValueError(f"Invalid runtime section {code}")
        parts[code] = data[offset:offset + size]
        offset += size
    if set(parts) != {0, 1, 2, 3}:
        raise ValueError(f"Invalid runtime section IDs {set(parts)}")
    return parts, sha(data)


def save_runtime(path, parts):
    data = b"".join(struct.pack("<II", code, len(data)) + data
                    for code, data in sorted(parts.items()))
    with path.open("xb") as out:
        out.write(data)
    return sha(data)


def find_block_outputs(checkpoint, runtime_descriptor, tensors):
    from tachy_compiler.compiler.tachy_block import TachyBlock
    from tachy_compiler.compiler.tachy_format import tload

    # Caller supplies trusted, locally produced SDK artifacts only.
    # SDK serializes this type as __main__.TachyBlock on some builds.
    globals()["TachyBlock"] = TachyBlock
    model = tload(str(checkpoint))["tachy_model"]
    expected = model.blocks_config["blocks"]
    if json.loads(json.dumps(expected)) != runtime_descriptor["blocks"]:
        raise ValueError("Binary runtime and compiler checkpoint describe different block graphs")
    result = {}
    for tensor in tensors:
        matches = [b["index"] for b in expected
                   if b["bi"] in model.graph and tensor in model.graph.nodes[b["bi"]]["outputs"]]
        if len(matches) != 1:
            raise ValueError(f"Expected one block ending in {tensor}: {matches}")
        result[tensor] = matches[0]
    return result


def cut_runtime(parts, end, nchw, destination):
    descriptor = json.loads(parts[2])
    blocks = descriptor["blocks"][:end + 1]
    for i, block in enumerate(blocks):
        if block["index"] != i:
            raise ValueError("Non-sequential block IDs")
        deps = [block.get(k) for k in ("input_from", "residual_with")]
        if any(x is not None and x >= i for x in deps):
            raise ValueError(f"Non-prior dependency on block {i}")
        block["output_tos"] = [consumer for consumer in block["output_tos"] if consumer <= end]
        block["is_logit"] = i == end
    final = blocks[-1]
    h, w, c = final["output_shape"]
    if tuple(nchw) != (1, c, h, w):
        raise ValueError(f"Expected NCHW {nchw}, SDK reports {(h,w,c)}")
    if any(i > end for i in descriptor["input_block"]):
        raise ValueError("Model input is outside the prefix")
    descriptor.update(blocks=blocks, n_block=len(blocks), output_block=[end],
                      output_shape=[[h, w, c, c]], logit_order=[])

    original_inst = parts[1][:32 * (end + 1)]
    if len(original_inst) != 32 * len(blocks):
        raise ValueError("Runtime instruction data does not cover prefix")
    inst = bytearray(original_inst)
    old_addr = struct.unpack_from(">I", inst, len(inst) - 4)[0]
    struct.pack_into(">I", inst, len(inst) - 4, 0x25000000)
    assert inst[:-4] == original_inst[:-4]
    param_end = max(b["param_offset"] + b["param_size"] for b in blocks)
    if not 0 < param_end <= len(parts[3]):
        raise ValueError("Invalid prefix parameter range")
    params = parts[3][:param_end]
    model_sha = save_runtime(destination / "model.tachyrt", {
        0: parts[0], 1: bytes(inst), 2: json.dumps(descriptor).encode(), 3: params,
    })
    (destination / "inst.bin").write_bytes(inst)
    (destination / "param.bin").write_bytes(params)
    (destination / "inst.json").write_text(json.dumps(descriptor, indent=2) + "\n")
    return {"model_sha256": model_sha, "end_block": end, "block_count": len(blocks),
            "unchanged_instruction_bytes_except_final_write_address": True,
            "old_final_address": f"0x{old_addr:08x}", "new_final_address": "0x25000000",
            "parameter_prefix_bytes": len(params), "parameter_sha256": sha(params),
            "terminal_output_hwc": [h, w, c],
            "caveat": "Host firmware can choose fresh dynamic buffer addresses for a prefix instance."}


def ort_session(model):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return ort.InferenceSession(model.SerializeToString(), sess_options=options,
                                providers=["CPUExecutionProvider"])


def export_kind(source, names, frames, root, kind):
    model = onnx.shape_inference.infer_shapes(onnx.load(source), strict_mode=True)
    inputs = [x.name for x in model.graph.input]
    if inputs != ["images"]:
        raise ValueError(f"Unexpected model input names {inputs}")
    info = {v.name: v for v in (*model.graph.value_info, *model.graph.output)}
    missing = set(names.values()) - set(info)
    if missing:
        raise ValueError(f"Missing inferred names {missing}")
    augmented = copy.deepcopy(model)
    augmented.graph.output.extend(info[n] for n in names.values())
    session = ort_session(augmented)
    opts = ort.RunOptions()
    opts.only_execute_path_to_fetches = True
    references = {key: session.run(list(names.values()), {"images": x}, opts)
                  for key, x in frames.items()}
    result = {}
    for j, (name, tensor) in enumerate(names.items()):
        prefix = onnx.utils.Extractor(model).extract_model(inputs, [tensor])
        onnx.checker.check_model(prefix, full_check=True)
        onnx.save(prefix, root / name / (kind + ".onnx"))
        small = ort_session(prefix)
        result[name] = {}
        for frame_key, x in frames.items():
            expected = references[frame_key][j]
            actual = small.run([tensor], {"images": x})[0]
            if not np.isfinite(actual).all():
                raise ValueError(f"Nonfinite ONNX output {kind}/{name}/{frame_key}")
            np.testing.assert_array_equal(actual, expected)
            result[name][frame_key] = actual
        print(f"PREFIX_ORT_EXACT {kind}/{name} {actual.shape} nodes={len(prefix.graph.node)}",
              flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--compiled", type=Path, required=True,
                   help="Directory holding height-first eval/comp ONNX and comp_block.tachy")
    p.add_argument("--runtime", type=Path, required=True,
                   help="Original height-first model.tachyrt (live variant allowed)")
    p.add_argument("--input", type=Path, required=True, help="Original uint8 HWC replay frame")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--stages", nargs="+", choices=tuple(STAGES), default=DEFAULT_STAGES)
    a = p.parse_args()

    if len(set(a.stages)) != len(a.stages):
        raise ValueError("Stages must be unique")
    names = {n: STAGES[n] for n in a.stages}
    rgb = np.load(a.input)
    if rgb.shape != (256, 416, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected the same 256×416×3 uint8 RGB used for the full model")
    x = rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255
    frames = {"input": x, "zero": np.zeros_like(x)}
    a.output.mkdir(parents=True, exist_ok=False)
    for name in names:
        (a.output / name).mkdir()
    eval_ref = export_kind(a.compiled / "eval.onnx", names, frames, a.output, "eval")
    comp_ref = export_kind(a.compiled / "comp.onnx", names, frames, a.output, "comp")
    parts, binary_sha = read_runtime(a.runtime)
    indices = find_block_outputs(a.compiled / "comp_block.tachy",
                                 json.loads(parts[2]), names.values())
    summary = {"source_binary": str(a.runtime), "source_sha256": binary_sha,
               "source_onnx_sha256": {k: sha((a.compiled / (k+".onnx")).read_bytes())
                                      for k in ("eval", "comp")},
               "source_input_sha256": sha(a.input.read_bytes()), "stages": {}}
    for name, tensor in names.items():
        dst = a.output / name
        np.save(dst / "input_rgb.npy", rgb)
        comparisons = {}
        for frame_key, suffix in (("input", ""), ("zero", "_black")):
            ref = eval_ref[name][frame_key]
            comp = comp_ref[name][frame_key]
            np.savez(dst / ("gpu" + suffix + "_reference.npz"), head0=ref)
            np.savez(dst / ("comp" + suffix + "_reference.npz"), head0=comp)
            comparisons[frame_key] = {
                "max_abs": float(np.max(np.abs(comp - ref))),
                "relative_l2": float(np.linalg.norm(comp - ref) / (np.linalg.norm(ref) + 1e-9)),
            }
        report = cut_runtime(parts, indices[tensor], ref.shape, dst)
        report.update(onnx_tensor=tensor, source_sha256=binary_sha,
                      eval_vs_comp=comparisons,
                      references="The extracted eval/comp ONNX cuts match their full graph's same tap bitwise.")
        (dst / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        summary["stages"][name] = report
        print(f"PREFIX_READY {name} block={indices[tensor]} sha={report['model_sha256']}", flush=True)
    (a.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
