"""Train first preliminary usable v1 model from A/B winner config, verify on fresh seeds, export ONNX/INT8."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_bc_ab import USABLE_CRITERIA, judge_usable  # noqa: E402
from fulda_ai.closed_loop_eval import evaluate_model_closed_loop  # noqa: E402
from fulda_ai.env import EnvStepCmd, HeadlessProcess, default_env_config  # noqa: E402
from fulda_ai.export_onnx import export_model  # noqa: E402
from fulda_ai.inference import TorchPolicyRunner  # noqa: E402
from fulda_ai.models import build_model  # noqa: E402
from fulda_ai.train_bc import bc_accuracy_metrics, run_training  # noqa: E402

FRONTLINE_ENV = {
    "mode": "free", "symmetricFrontline": True, "objectiveCount": 3,
    "winHoldSeconds": 180, "decisionSeconds": 60, "maxSeconds": 3600,
}


def composite_score(closed: dict[str, Any], val: dict[str, Any]) -> float:
    per_opp = closed["per_opponent"]
    s1_sr = per_opp.get("script:1", {}).get("score_rate", 0.0)
    s0_sr = per_opp.get("script:0", {}).get("score_rate", 0.0)
    imit_bonus = 0.2 * max(0.0, val.get("cmd_acc", 0.0) - val.get("majority_cmd_frac", 1.0))
    return round(0.5 * s1_sr + 0.5 * s0_sr + imit_bonus, 5)


def csharp_onnx_verify(onnx_path: Path) -> dict[str, Any]:
    with HeadlessProcess() as env:
        env.reset(default_env_config(mode="free", symmetricFrontline=True, maxSeconds=900, decisionSeconds=60))
        info = env.load_onnx(onnx_path, side=0)
        rewards = []
        r = None
        for _ in range(4):
            r = env.step(EnvStepCmd(onnx=(0,), teacher=(1,), steps=60))
            rewards.append(r.rewards)
        return {"load_info": info, "ticks_after_4_steps": r.obs.meta["ticks"] if r else 0, "rewards_last4": rewards}


def run_val_only(model, val_cache: str) -> dict[str, float]:
    z = np.load(val_cache)
    u_all, s_all, o_all, t_all = z["u"], z["s"], z["o"], z["t"]
    model.eval()
    dev = next(model.parameters()).device
    accs = []
    with torch.no_grad():
        for start in range(0, u_all.shape[0], 12):
            u = torch.from_numpy(u_all[start:start + 12].astype(np.float32)).to(dev)
            s = torch.from_numpy(s_all[start:start + 12]).to(dev)
            o = torch.from_numpy(o_all[start:start + 12]).to(dev)
            t = torch.from_numpy(t_all[start:start + 12]).to(dev)
            accs.append(bc_accuracy_metrics(model, u, s, o, t))
    return {k: round(sum(a[k] for a in accs) / len(accs), 4) for k in accs[0]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ab-dir", default=str(ROOT / "runs" / "ab_frontline_geo"))
    args = ap.parse_args()
    ab_dir = Path(args.ab_dir)
    ab_summary = json.loads((ab_dir / "summary.json").read_text(encoding="utf-8"))
    winner_tag = ab_summary["comparison"]["winner_for_v1"]
    jw = float(ab_summary["comparison"]["winner_jepa_weight"])
    winner_exp_dir = ab_dir / f"exp_{winner_tag}"

    out_root = ROOT / "runs" / "v1_usable_geo"
    out_root.mkdir(parents=True, exist_ok=True)
    val_cache = str(ab_dir / "val_shared.npz")

    max_rounds = 4
    updates_per_round = 500
    lr_schedule = [2.5e-4, 2.0e-4, 1.5e-4, 1.0e-4]

    report: dict[str, Any] = {
        "winner_from_ab": winner_tag, "jepa_weight": jw,
        "usable_criteria": USABLE_CRITERIA,
        "selection_seed_base": 61000, "confirmation_seed_base": 880000,
        "rounds": [], "started_unix": int(time.time()),
    }

    init_ckpt = str(winner_exp_dir / "ckpt_last.pt")
    best_ckpt = init_ckpt
    best_score = -1.0
    best_val: dict[str, Any] = ab_summary["experiments"][winner_tag]["train_result"].get("final_val", {})
    best_closed_sel: dict[str, Any] = {}

    # Evaluate the hot-start checkpoint first as candidate of round 0 baseline
    for r in range(max_rounds):
        round_dir = out_root / f"round_{r+1}"
        round_dir.mkdir(parents=True, exist_ok=True)
        cfg = {
            "preset": "c_base",
            "seed": 42 + r,
            "device": "cuda",
            "num_envs": 12,
            "minibatch_size": 12,
            "minibatches_per_batch": 1,
            "max_updates": updates_per_round,
            "lr": lr_schedule[min(r, len(lr_schedule) - 1)],
            "weight_decay": 0.01,
            "warmup_updates": 30,
            "grad_clip": 1.0,
            "keep_weight": 1.0,
            "w_target": 0.15,
            "label_smoothing": 0.05,
            "jepa_weight": jw,
            "jepa_tau": 0.996,
            "init_checkpoint": init_ckpt,
            "scenarios": ["mass-corridor"],
            "teacher_styles": [0, 1, 2],
            "val_cache_path": val_cache,
            "save_every": 100,
            "log_every": 10,
            "out_dir": str(round_dir),
            "env_overrides": FRONTLINE_ENV,
        }
        (round_dir / "config_used.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
        t0 = time.time()
        tr = run_training(cfg, dry_run=False)
        train_s = round(time.time() - t0, 1)

        val_lines = (round_dir / "val_metrics.jsonl").read_text(encoding="utf-8").splitlines()
        val_by_step = {json.loads(line)["step"]: json.loads(line) for line in val_lines}

        for cand_name, cstep in (("ckpt_last.pt", 500), ("ckpt_000300.pt", 300)):
            cand_path = round_dir / cand_name
            if not cand_path.exists():
                continue
            cand_model = TorchPolicyRunner.from_checkpoint(cand_path).model
            closed = evaluate_model_closed_loop(
                cand_model, opponents=("script:0", "script:1"), games_per_opponent=8, num_envs=8,
                max_seconds=2700, decision_seconds=60, seed_base=61000, temperature=0.2,
            )
            val_cand = val_by_step.get(cstep, tr.get("final_val") or {})
            usable = judge_usable(val_cand, closed)
            score = composite_score(closed, val_cand)
            cand_rec = {
                "ckpt": str(cand_path), "train_wall_s": train_s, "val": val_cand,
                "closed_overall": closed["overall"], "closed_per_opp": closed["per_opponent"],
                "usable_judgement": usable, "score": score,
            }
            (round_dir / f"eval_{cand_name.replace('.pt', '')}.json").write_text(
                json.dumps({"eval": cand_rec, "games": closed["games"]}, ensure_ascii=False, indent=2), encoding="utf-8")
            del cand_model
            if score > best_score:
                best_score = score
                best_ckpt = str(cand_path)
                best_val = val_cand
                best_closed_sel = closed

        best_u = judge_usable(best_val, best_closed_sel)["usable"] if best_closed_sel else False
        report["rounds"].append({
            "round": r + 1, "train_wall_s": train_s, "global_best_ckpt": best_ckpt,
            "global_best_score": best_score, "global_usable": best_u,
        })
        (out_root / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        if best_u:
            break
        init_ckpt = best_ckpt

    # Also check whether hot-start A/B winner itself is already better on selection seeds and usable
    final_model = TorchPolicyRunner.from_checkpoint(best_ckpt).model
    confirm_closed = evaluate_model_closed_loop(
        final_model, opponents=("script:0", "script:1", "script:2"),
        games_per_opponent=8, num_envs=8, max_seconds=3600, decision_seconds=60,
        seed_base=880000, temperature=0.15,
    )
    confirm_val = run_val_only(final_model, val_cache)
    confirm_usable = judge_usable(confirm_val, confirm_closed)

    export_dir = ROOT / "models_v1"
    export_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = export_dir / "fulda_bot_v1.onnx"
    ck = torch.load(best_ckpt, map_location="cpu", weights_only=False)
    export_model(final_model.cpu().eval(), onnx_path, ck["model_config"], source=f"v1 best: {best_ckpt}", int8=True)
    cs_verify = csharp_onnx_verify(onnx_path)

    report["final"] = {
        "best_ckpt": best_ckpt,
        "selection_val": best_val, "selection_closed_overall": best_closed_sel.get("overall") if best_closed_sel else None,
        "selection_usable": judge_usable(best_val, best_closed_sel)["usable"] if best_closed_sel else False,
        "confirmation_val": confirm_val,
        "confirmation_closed_overall": confirm_closed["overall"],
        "confirmation_closed_per_opponent": confirm_closed["per_opponent"],
        "confirmation_usable_judgement": confirm_usable,
        "exported_onnx": str(onnx_path),
        "exported_int8_onnx": str(onnx_path).replace(".onnx", ".int8.onnx"),
        "onnx_size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 3),
        "csharp_onnx_verify": cs_verify,
        "v1_total_wall_s": round(time.time() - report["started_unix"], 1),
    }
    (out_root / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (export_dir / "closed_loop_confirmation.json").write_text(json.dumps(confirm_closed, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["final"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
