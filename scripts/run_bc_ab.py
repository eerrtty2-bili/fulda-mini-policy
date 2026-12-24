"""Run controlled BC A/B experiments (Scheme C JEPA 0.1 vs JEPA 0.0) on the symmetric frontline FreePlay setup.

Identical model init seed, sample stream seeds and shared held-out validation set.
Writes summary.json after each experiment so partial results are inspectable.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fulda_ai.closed_loop_eval import evaluate_model_closed_loop  # noqa: E402
from fulda_ai.inference import TorchPolicyRunner  # noqa: E402
from fulda_ai.train_bc import run_training  # noqa: E402

USABLE_CRITERIA: dict[str, Any] = {
    "bc_validation": {
        "cmd_acc_min": 0.85,
        "cmd_acc_minus_majority_min": 0.05,
        "pos_target_err_km_max": 6.0,
    },
    "closed_loop": {
        "script0_score_rate_min": 0.30,
        "script1_score_rate_min": 0.55,
        "pos_cmd_frac_range": [0.03, 0.70],
    },
    "calibration_note": "基线：本环境下 script:0(均衡) vs script:1(强攻) 16 局为 12 胜 4 负，script:0 score_rate=0.75。",
}


def judge_usable(val: dict[str, Any], closed: dict[str, Any]) -> dict[str, Any]:
    per_opp = closed.get("per_opponent", {})
    pos_frac = sum(v.get("mean_pos_cmd_frac", 0.0) for v in per_opp.values()) / max(1, len(per_opp))
    s0_sr = per_opp.get("script:0", {}).get("score_rate", 0.0)
    s1_sr = per_opp.get("script:1", {}).get("score_rate", 0.0)
    lo, hi = USABLE_CRITERIA["closed_loop"]["pos_cmd_frac_range"]
    margin = val.get("cmd_acc", 0.0) - val.get("majority_cmd_frac", 1.0)
    checks = {
        "val_cmd_acc_min": val.get("cmd_acc", 0.0) >= USABLE_CRITERIA["bc_validation"]["cmd_acc_min"],
        "val_cmd_margin": margin >= USABLE_CRITERIA["bc_validation"]["cmd_acc_minus_majority_min"],
        "val_target_err_km": val.get("pos_target_err_km", 999.0) <= USABLE_CRITERIA["bc_validation"]["pos_target_err_km_max"],
        "vs_script0_score_rate": s0_sr >= USABLE_CRITERIA["closed_loop"]["script0_score_rate_min"],
        "vs_script1_score_rate": s1_sr >= USABLE_CRITERIA["closed_loop"]["script1_score_rate_min"],
        "healthy_command_mix": lo <= pos_frac <= hi,
    }
    return {
        "usable": all(checks.values()), "checks": checks,
        "script0_score_rate": round(s0_sr, 4), "script1_score_rate": round(s1_sr, 4),
        "pos_cmd_frac": round(pos_frac, 4), "val_cmd_minus_majority": round(margin, 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", default=str(ROOT / "runs" / "ab_frontline_geo"))
    ap.add_argument("--max-updates", type=int, default=300)
    args = ap.parse_args()
    base_dir = Path(args.base_dir)
    base_dir.mkdir(parents=True, exist_ok=True)
    val_cache = str(base_dir / "val_shared.npz")
    common_cfg = {
        "preset": "c_base",
        "seed": 42,
        "device": "cuda",
        "num_envs": 12,
        "minibatch_size": 12,
        "minibatches_per_batch": 1,
        "max_updates": int(args.max_updates),
        "lr": 4e-4,
        "weight_decay": 0.01,
        "warmup_updates": 40,
        "grad_clip": 1.0,
        "keep_weight": 1.0,
        "w_target": 0.15,
        "label_smoothing": 0.05,
        "jepa_tau": 0.996,
        "scenarios": ["mass-corridor"],
        "teacher_styles": [0, 1, 2],
        "val_cache_path": val_cache,
        "save_every": 200,
        "log_every": 10,
        "env_overrides": {
            "mode": "free", "symmetricFrontline": True, "objectiveCount": 3,
            "winHoldSeconds": 180, "decisionSeconds": 60, "maxSeconds": 3600,
        },
    }
    summary: dict[str, Any] = {
        "started_unix": int(time.time()),
        "environment": "FreePlay symmetricFrontline (3 objectives on front bisector, seed-varied, clean hold start)",
        "budget": {"updates_per_exp": int(args.max_updates), "batch_size": 12, "samples_per_exp": 12 * int(args.max_updates),
                   "game_seconds_per_sample": 60, "game_hours_demonstrations_per_exp": round(12 * int(args.max_updates) * 60 / 3600, 1)},
        "usable_criteria": USABLE_CRITERIA,
        "experiments": {},
        "comparison": {},
    }

    def flush() -> None:
        (base_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    for tag, jw in (("A_jepa_0.1", 0.1), ("B_jepa_0.0", 0.0)):
        out_dir = base_dir / f"exp_{tag}"
        out_dir.mkdir(parents=True, exist_ok=True)
        cfg = dict(common_cfg, jepa_weight=jw, out_dir=str(out_dir))
        (out_dir / "config_used.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
        t0 = time.time()
        tr = run_training(cfg, dry_run=False)
        train_s = round(time.time() - t0, 1)

        runner = TorchPolicyRunner.from_checkpoint(out_dir / "ckpt_last.pt")
        closed = evaluate_model_closed_loop(
            runner.model, opponents=("script:0", "script:1"), games_per_opponent=8, num_envs=8,
            max_seconds=2700, decision_seconds=60, seed_base=61000, temperature=0.2,
        )
        (out_dir / "closed_loop_last.json").write_text(json.dumps(closed, ensure_ascii=False, indent=2), encoding="utf-8")
        val_last = tr.get("final_val") or {}
        usable = judge_usable(val_last, closed)
        del runner

        summary["experiments"][tag] = {
            "jepa_weight": jw, "train_wall_s": train_s, "train_result": tr,
            "closed_loop_last": closed["overall"], "closed_loop_per_opponent": closed["per_opponent"],
            "usable_judgement_last": usable,
            "ckpt_last": str(out_dir / "ckpt_last.pt"),
        }
        flush()

    exps = summary["experiments"]

    def rank_key(tag: str) -> tuple:
        e = exps[tag]
        return (1 if e["usable_judgement_last"]["usable"] else 0,
                e["closed_loop_per_opponent"].get("script:1", {}).get("score_rate", 0.0),
                e["closed_loop_per_opponent"].get("script:0", {}).get("score_rate", 0.0),
                e["train_result"].get("final_val", {}).get("cmd_acc", 0.0))

    winner = max(exps.keys(), key=rank_key)
    summary["comparison"] = {
        "winner_for_v1": winner,
        "winner_jepa_weight": exps[winner]["jepa_weight"],
        "note": "闭环实战得分率为主、验证集模仿指标为辅；两组完全同预算、同初始化、同数据流顺序。",
    }
    summary["ab_finished_unix"] = int(time.time())
    summary["ab_total_wall_s"] = round(summary["ab_finished_unix"] - summary["started_unix"], 1)
    flush()
    print(json.dumps({"ab_done": True, "ab_total_wall_s": summary["ab_total_wall_s"], "winner": winner,
                      "experiments": {k: {"train_wall_s": v["train_wall_s"], "final_val": v["train_result"].get("final_val"),
                                         "closed_loop_per_opponent": v["closed_loop_per_opponent"],
                                         "usable": v["usable_judgement_last"]} for k, v in exps.items()}},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
