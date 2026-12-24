"""Export RouteCPolicy to ONNX with dynamic N (entities) and dynamic O (objectives), verify parity.

Usage (infrastructure check with random weights is fine; does not train):
  python -m fulda_ai.export_onnx --preset c_base --out models_prebuilt/c_base_init.onnx --int8
  python -m fulda_ai.export_onnx --checkpoint runs/bc/ckpt_last.pt --out exports/bc_best.onnx
"""
from __future__ import annotations
from .protocol import DEFAULT_GRID


import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .models import OnnxExportWrapper, build_model, load_compatible_weights, make_config, parameter_report

INPUT_NAMES = ["unit_feats", "slot_feats", "obj_feats", "state"]
OUTPUT_NAMES = ["cmd_logits", "target_xy", "obj_logits", "value", "state_out"]


def export_model(model, onnx_path: str | Path, model_cfg: dict[str, Any], source: str = "init",
                 verify_n_list: tuple[int, ...] = (200000, 50000), int8: bool = False) -> dict[str, Any]:
    import onnx
    import onnxruntime as ort

    onnx_path = Path(onnx_path)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    model = model.cpu().eval()
    wrapper = OnnxExportWrapper(model).eval()

    n0 = 200000
    m0 = 200
    o0 = 3
    dummy = (
        torch.zeros(1, n0, model.unit_feat_dim, dtype=torch.float32),
        torch.zeros(1, m0, model.slot_feat_dim, dtype=torch.float32),
        torch.zeros(1, o0, model.obj_feat_dim, dtype=torch.float32),
        model.initial_state(1),
    )
    dynamic_axes = {
        "unit_feats": {0: "batch", 1: "num_entities"},
        "slot_feats": {0: "batch", 1: "num_slots"},
        "obj_feats": {0: "batch", 1: "num_objectives"},
        "state": {0: "batch"},
        "cmd_logits": {0: "batch", 1: "num_slots"},
        "target_xy": {0: "batch", 1: "num_slots"},
        "obj_logits": {0: "batch", 1: "num_slots"},
        "value": {0: "batch"},
        "state_out": {0: "batch"},
    }
    t0 = time.time()
    torch.onnx.export(
        wrapper, dummy, str(onnx_path),
        input_names=INPUT_NAMES, output_names=OUTPUT_NAMES,
        dynamic_axes=dynamic_axes, opset_version=18,
        do_constant_folding=True, dynamo=False,
    )
    export_s = time.time() - t0
    model_proto = onnx.load(str(onnx_path))
    onnx.checker.check_model(model_proto)

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    report: dict[str, Any] = {
        "onnx": str(onnx_path),
        "onnx_size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 3),
        "export_seconds": round(export_s, 2),
        "parity": [],
    }
    for n in verify_n_list:
        rng = np.random.default_rng(n)
        feed = {
            "unit_feats": rng.random((1, n, model.unit_feat_dim), dtype=np.float32) * 0.2,
            "slot_feats": rng.standard_normal((1, m0, model.slot_feat_dim)).astype(np.float32),
            "obj_feats": rng.standard_normal((1, o0, model.obj_feat_dim)).astype(np.float32),
            "state": np.zeros((1, model.state_dim), dtype=np.float32),
        }
        with torch.no_grad():
            ref = model(
                torch.from_numpy(feed["unit_feats"]), torch.from_numpy(feed["slot_feats"]),
                torch.from_numpy(feed["obj_feats"]), torch.from_numpy(feed["state"]),
            )
        ts = time.time()
        outs = sess.run(OUTPUT_NAMES, feed)
        latency_s = time.time() - ts
        refs = [ref[k].numpy() for k in OUTPUT_NAMES]
        max_err = max(float(np.max(np.abs(a - b))) for a, b in zip(refs, outs))
        report["parity"].append({"n_entities": n, "max_abs_err": max_err, "onnx_cpu_latency_s": round(latency_s, 4)})

    meta = {
        "schema_version": "1.0.0",
        "source": source,
        "model_config": model_cfg,
        "parameter_report": parameter_report(model),
        "state_dim": model.state_dim,
        "num_commands": model.num_commands,
        "target_encoding": "continuous_normalized_xy (x_km/200, y_km/200)",
        "export_report": report,
    }
    meta_path = Path(str(onnx_path).replace(".onnx", ".meta.json"))
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    if int8:
        import shutil
        import tempfile
        from onnxruntime.quantization import QuantType, quantize_dynamic

        int8_path = Path(str(onnx_path).replace(".onnx", ".int8.onnx"))
        # ORT quantizer on Windows fails on non-ASCII absolute paths -> quantize inside ASCII temp dir.
        with tempfile.TemporaryDirectory(prefix="fulda_q_") as tmp:
            tmp_fp32 = Path(tmp) / "model_fp32.onnx"
            tmp_int8 = Path(tmp) / "model_int8.onnx"
            shutil.copy2(str(onnx_path), str(tmp_fp32))
            quantize_dynamic(str(tmp_fp32), str(tmp_int8), weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul"])
            shutil.copy2(str(tmp_int8), str(int8_path))
        meta["int8_size_mb"] = round(int8_path.stat().st_size / (1024 * 1024), 3)
        meta["int8_path"] = str(int8_path)
        sess8 = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
        outs8 = sess8.run(OUTPUT_NAMES, {
            "unit_feats": np.random.default_rng(1).random((1, 20000, model.unit_feat_dim)).astype(np.float32),
            "slot_feats": np.zeros((1, m0, model.slot_feat_dim), dtype=np.float32),
            "obj_feats": np.zeros((1, o0, model.obj_feat_dim), dtype=np.float32),
            "state": np.zeros((1, model.state_dim), dtype=np.float32),
        })
        meta["int8_smoke_ok"] = all(np.all(np.isfinite(a)) for a in outs8)
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Export RouteCPolicy to ONNX")
    ap.add_argument("--checkpoint", type=str, default=None)
    ap.add_argument("--preset", type=str, default="c_base")
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--int8", action="store_true")
    args = ap.parse_args()

    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        cfg = ckpt["model_config"]
        model = build_model(cfg)
        model.load_state_dict(ckpt["model_state"])
        source = args.checkpoint
    else:
        cfg = make_config(args.preset)
        model = build_model(cfg)
        source = f"preset:{args.preset} (untrained init)"
    meta = export_model(model, args.out, cfg, source=source, int8=args.int8)
    out_summary = {"onnx": meta["export_report"]["onnx"], "onnx_size_mb": meta["export_report"]["onnx_size_mb"], "parameter_report": meta["parameter_report"], "export_report": meta["export_report"], "int8_smoke_ok": meta.get("int8_smoke_ok"), "int8_size_mb": meta.get("int8_size_mb")}
    print(json.dumps(out_summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()