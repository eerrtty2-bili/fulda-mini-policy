"""Final v1 pipeline with discrete objective-pointer policy: BC rounds until usable -> confirm -> export -> promo -> replay MP4."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fulda_ai.closed_loop_eval import evaluate_model_closed_loop  # noqa: E402
from fulda_ai.env import EnvStepCmd, HeadlessProcess, default_env_config  # noqa: E402
from fulda_ai.export_onnx import export_model  # noqa: E402
from fulda_ai.models import build_model, load_compatible_weights, parameter_report  # noqa: E402
from fulda_ai.train_bc import bc_accuracy_metrics, run_training  # noqa: E402

FRONTLINE_ENV = {
    "mode": "free", "symmetricFrontline": True, "objectiveCount": 3,
    "winHoldSeconds": 180, "decisionSeconds": 60, "maxSeconds": 3600,
}

V1_POINTER_USABLE = {
    "val_cmd_acc_min": 0.85,
    "val_obj_pick_acc_min": 0.85,
    "script0_score_rate_min": 0.35,
    "script1_score_rate_min": 0.40,
    "pos_cmd_frac_range": [0.05, 0.95],
}


def judge_pointer(val: dict[str, Any], closed: dict[str, Any]) -> dict[str, Any]:
    per_opp = closed.get("per_opponent", {})
    s0 = per_opp.get("script:0", {}).get("score_rate", 0.0)
    s1 = per_opp.get("script:1", {}).get("score_rate", 0.0)
    pos_frac = sum(v.get("mean_pos_cmd_frac", 0.0) for v in per_opp.values()) / max(1, len(per_opp))
    c = V1_POINTER_USABLE
    checks = {
        "val_cmd_acc": val.get("cmd_acc", 0.0) >= c["val_cmd_acc_min"],
        "val_obj_pick_acc": val.get("obj_pick_acc", 0.0) >= c["val_obj_pick_acc_min"],
        "vs_script0_score_rate": s0 >= c["script0_score_rate_min"],
        "vs_script1_score_rate": s1 >= c["script1_score_rate_min"],
        "active_command_mix": c["pos_cmd_frac_range"][0] <= pos_frac <= c["pos_cmd_frac_range"][1],
    }
    return {"usable": all(checks.values()), "checks": checks,
            "script0_score_rate": s0, "script1_score_rate": s1, "pos_cmd_frac": round(pos_frac, 4),
            "obj_pick_acc": val.get("obj_pick_acc")}


def eval_val(model, val_path: Path, device) -> dict[str, float]:
    z = np.load(val_path)
    u_a, s_a, o_a, t_a = z["u"], z["s"], z["o"], z["t"]
    model.eval()
    accs = []
    with torch.no_grad():
        for st in range(0, u_a.shape[0], 12):
            accs.append(bc_accuracy_metrics(
                model, torch.from_numpy(u_a[st:st+12].astype(np.float32)).to(device),
                torch.from_numpy(s_a[st:st+12]).to(device),
                torch.from_numpy(o_a[st:st+12]).to(device),
                torch.from_numpy(t_a[st:st+12]).to(device),
            ))
    return {k: round(sum(a[k] for a in accs) / len(accs), 4) for k in accs[0]}


def main() -> None:
    t_start = time.time()
    base_out = ROOT / "runs" / "v1_pointer"
    base_out.mkdir(parents=True, exist_ok=True)
    val_cache = str(base_out / "val_cache.npz")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    report: dict[str, Any] = {"usable_criteria": V1_POINTER_USABLE, "rounds": [], "started_unix": int(time.time())}
    init_ckpt = None
    best_ckpt = None
    best_score = -1e9
    best_val, best_closed, best_judge = {}, {}, {}

    for r in range(3):
        out_dir = base_out / f"round_{r+1}" / "train"
        updates = 300 if r == 0 else 250
        cfg = {
            "preset": "c_base", "seed": 42 + r, "device": "cuda",
            "num_envs": 12, "minibatch_size": 12, "minibatches_per_batch": 1,
            "max_updates": updates, "lr": 5e-4 if r == 0 else 2.5e-4, "head_lr": 5e-4, "warmup_updates": 20, "weight_decay": 0.01,
            "keep_weight": 1.0, "w_target": 0.0, "w_obj": 1.0, "label_smoothing": 0.02,
            "jepa_weight": 0.0,
            "val_cache_path": val_cache, "save_every": updates // 2, "log_every": 25,
            "teacher_styles": [0], "scenarios": ["mass-corridor"],
            "env_overrides": FRONTLINE_ENV, "out_dir": str(out_dir),
        }
        if init_ckpt:
            cfg["init_checkpoint"] = init_ckpt
        t0 = time.time()
        tr = run_training(cfg)
        train_s = round(time.time() - t0, 1)

        # Candidate checkpoints: last and mid
        mid_path = out_dir / f"ckpt_{updates // 2:07d}.pt"
        for cand_name, step_num in (("ckpt_last.pt", updates), (mid_path.name, updates // 2)):
            cand_path = out_dir / cand_name
            if not cand_path.exists():
                continue
            ck = torch.load(cand_path, map_location="cpu", weights_only=False)
            m = build_model(ck["model_config"])
            load_compatible_weights(m, ck["model_state"])
            m.to(device).eval()
            val_r = eval_val(m, Path(val_cache), device)
            closed = evaluate_model_closed_loop(
                m, opponents=("script:0", "script:1"), games_per_opponent=8, num_envs=8,
                max_seconds=2700, decision_seconds=60, seed_base=61000, temperature=0.05, device=device,
            )
            judge = judge_pointer(val_r, closed)
            score = round(0.5 * judge["script0_score_rate"] + 0.5 * judge["script1_score_rate"] + (0.4 if judge["usable"] else 0.0)
                          + 0.1 * val_r.get("obj_pick_acc", 0.0), 5)
            rec = {"ckpt": str(cand_path), "val": val_r, "closed_overall": closed["overall"],
                   "closed_per_opp": {k: {"wins": v["wins"], "draws": v["draws"], "losses": v["losses"], "score_rate": v["score_rate"],
                                          "keep_frac": v["mean_keep_frac"], "pos_frac": v["mean_pos_cmd_frac"]}
                                      for k, v in closed["per_opponent"].items()},
                   "judge": judge, "score": score}
            (base_out / f"round_{r+1}" / f"cand_{step_num}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
            print("POINTER_CAND " + json.dumps({"round": r+1, **rec}, ensure_ascii=False), flush=True)
            del m
            if score > best_score:
                best_score = score
                best_ckpt = str(cand_path)
                best_val, best_closed, best_judge = val_r, closed, judge

        report["rounds"].append({"round": r+1, "train_wall_s": train_s, "best_ckpt_so_far": best_ckpt, "best_judge": best_judge})
        (base_out / "status.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        if best_judge.get("usable"):
            break
        # Hot-start next round from best checkpoint so far
        init_ckpt = best_ckpt

    # Final confirmation on fresh unseen seeds (never used for training or selection)
    ck = torch.load(best_ckpt, map_location="cpu", weights_only=False)
    model = build_model(ck["model_config"])
    load_compatible_weights(model, ck["model_state"])
    model.to(device).eval()

    confirm_closed = evaluate_model_closed_loop(
        model, opponents=("script:0", "script:1", "script:2"),
        games_per_opponent=8, num_envs=8, max_seconds=3600, decision_seconds=60,
        seed_base=880000, temperature=0.05, device=device,
    )
    confirm_val = eval_val(model, Path(val_cache), device)
    confirm_judge = judge_pointer(confirm_val, confirm_closed)

    models_dir = ROOT / "models_v1"
    models_dir.mkdir(exist_ok=True)
    onnx_path = models_dir / "fulda_bot_v1.onnx"
    export_model(model.cpu().eval(), onnx_path, ck["model_config"], source=f"v1 pointer best: {best_ckpt}", int8=True)

    cs_verify = {}
    with HeadlessProcess() as env:
        env.reset(default_env_config(mode="free", symmetricFrontline=True, maxSeconds=900, decisionSeconds=60))
        info = env.load_onnx(onnx_path, side=0)
        r = None
        for _ in range(4):
            r = env.step(EnvStepCmd(onnx=(0,), teacher=(1,), steps=60))
        cs_verify = {"load_info": info, "ticks_after_4_steps": r.obs.meta["ticks"] if r else 0, "ok": True}

    report["final"] = {
        "best_ckpt": best_ckpt,
        "parameter_report": parameter_report(build_model(ck["model_config"])),
        "selection_val": best_val, "selection_closed_overall": best_closed.get("overall"),
        "selection_judge": best_judge,
        "confirmation_val": confirm_val,
        "confirmation_closed_overall": confirm_closed["overall"],
        "confirmation_closed_per_opponent": confirm_closed["per_opponent"],
        "confirmation_judge": confirm_judge,
        "exported_onnx": str(onnx_path),
        "exported_int8_onnx": str(onnx_path).replace(".onnx", ".int8.onnx"),
        "onnx_size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 3),
        "csharp_onnx_verify": cs_verify,
        "v1_total_wall_s": round(time.time() - t_start, 1),
    }
    (ROOT / "runs" / "v1_usable_geo").mkdir(parents=True, exist_ok=True)
    (ROOT / "runs" / "v1_usable_geo" / "report.json").write_text(
        json.dumps({"method": "Discrete objective-pointer BC (single coherent teacher script:0)", "final": report["final"]},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    (models_dir / "closed_loop_confirmation.json").write_text(json.dumps(confirm_closed, ensure_ascii=False, indent=2), encoding="utf-8")

    # Promo posters & A/B curve
    subprocess.run([sys.executable, "scripts/make_promo_materials.py"], cwd=ROOT, check=True)
    # God-view replay video (record 4 matches vs script:1, auto-select best/most exciting)
    subprocess.run([sys.executable, "scripts/render_god_view_replay.py", "--checkpoint", best_ckpt,
                    "--out", str(ROOT / "promo" / "replay_v1.mp4"), "--opp-style", "1"], cwd=ROOT, check=True)

    print("V1_ALL_DONE " + json.dumps(report["final"], ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
