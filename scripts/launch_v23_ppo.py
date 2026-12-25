from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT))

from fulda_ai.budget_ppo import run_budget_ppo  # noqa: E402


def main() -> None:
    out_dir = ROOT / "runs" / "v23_ppo"
    cfg = {
        "init_checkpoint": str(ROOT / "runs" / "v22_final" / "bc" / "best.pt"),
        "out_dir": str(out_dir),
        "device": "cuda", "seed": 123,
        "num_envs": 12, "rollout_steps": 20, "iterations": 24,
        "max_wall_seconds": 3600, "cat_temp": 25.0,
        "lr": 8e-5, "lr_end": 2e-5,
        "entropy_coef": 0.001, "value_coef": 0.2, "jepa_weight": 0.05,
        "opt_steps_per_iter": 2, "ppo_minibatch_size": 30, "target_kl": 0.06,
        "gamma": 0.99, "gae_lambda": 0.95, "clip_eps": 0.2,
        "decision_seconds": 300, "episode_max_seconds": 21600,
        "min_total_loss": 12000, "seed_base": 500000,
        "save_every_iters": 4, "eval_every_iters": 4, "eval_max_seconds": 14400,
    }
    res = run_budget_ppo(cfg)
    (out_dir / "ppo_result.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("V23_PPO_TRAIN_DONE " + json.dumps({
        "iterations_done": res["iterations_done"], "wall_s": res["wall_s"],
        "candidate_ckpts": res["candidate_ckpts"], "best_ckpt": res["best_ckpt"],
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
