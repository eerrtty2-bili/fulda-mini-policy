"""Rule/environment perturbation & recovery test for co-evolving game + model (no training unless asked).

Perturbation dimensions (all runtime-controllable in the C# headless environment):
  - baseline          : original scenario settings
  - outnumbered_20    : model side starts at 80% strength (sideStrengthScale)
  - outnumbered_40    : model side starts at 60% strength
  - replan_slow_120   : command re-plan interval slowed 60s -> 120s
  - objective_shift_4 : free-play map with 4 objectives at perturbed positions
  - scenario_corridor : transfer to another scenario ('corridor' / 'highlands' / 'crossings')

For each perturbation, reports win rate & objective score delta vs baseline. With --recovery-config
and --recovery-updates > 0, also runs a user-authorized fine-tuning curve (default 0 = zero-shot only).
"""
from __future__ import annotations
from .protocol import DEFAULT_GRID


import argparse
import json
from pathlib import Path
from typing import Any

from .env import EnvStepCmd, VecHeadlessEnv, default_env_config, game_git_commit
from .inference import TorchPolicyRunner


PERTURBATIONS: dict[str, dict[str, Any]] = {
    "baseline": {},
    "outnumbered_20": {"sideStrengthScale": [0.8, 1.0]},
    "outnumbered_40": {"sideStrengthScale": [0.6, 1.0]},
    "replan_slow_120": {"decisionSeconds": 120},
    "objective_shift_4": {"mode": "free", "objectiveCount": 4},
    "scenario_corridor": {"scenarioId": "corridor"},
    "scenario_highlands": {"scenarioId": "highlands"},
}


def eval_checkpoint_on_config(
    ckpt_path: str,
    env_overrides: dict[str, Any],
    opponent: str = "script:1",
    num_envs: int = 4,
    max_seconds: int = 3600,
    decision_seconds: int = 60,
    seed: int = 777,
    temperature: float = 0.2,
) -> dict[str, Any]:
    runner = TorchPolicyRunner.from_checkpoint(ckpt_path)
    venv = VecHeadlessEnv(num_envs)
    wins = 0
    draws = 0
    obj_diff_sum = 0.0
    loss_ratio_sum = 0.0
    games = 0
    try:
        base = default_env_config(maxSeconds=max_seconds, decisionSeconds=decision_seconds)
        base.update(env_overrides)
        cfgs = []
        sides_model = []
        for i in range(num_envs):
            side_m = i % 2
            sides_model.append(side_m)
            opp_side = 1 - side_m
            c = dict(base)
            c["seed"] = seed + i * 17
            ts = [0, 0]
            bs = [False, False]
            if opponent.startswith("script:"):
                ts[opp_side] = int(opponent.split(":")[1])
            elif opponent == "builtin":
                bs[opp_side] = True
            c["teacherStyles"] = ts
            c["builtinSides"] = bs
            if "sideStrengthScale" in c and isinstance(c["sideStrengthScale"], list):
                # Keep scale attached to model side regardless of which side index it occupies.
                ms = c["sideStrengthScale"]
                scales = [1.0, 1.0]
                scales[side_m] = ms[0]
                c["sideStrengthScale"] = scales
            cfgs.append(c)
        obs_list = venv.reset(cfgs)
        runner.reset_states(list(range(num_envs)))
        finished = [False] * num_envs

        while not all(finished):
            active = [i for i in range(num_envs) if not finished[i]]
            acts = runner.act(obs_list, sides_model, active, temperature=temperature)
            cmds = []
            for i in active:
                ext = {sides_model[i]: acts[i]}
                cmds.append(EnvStepCmd(external=ext, steps=int(base["decisionSeconds"])))
            results_map = venv.step_subset({c_i: cmds[j] for j, c_i in enumerate(active)})
            obs_list_new = list(obs_list)
            for i in active:
                res = results_map[i]
                if res.done:
                    finished[i] = True
                    sm = sides_model[i]
                    so = 1 - sm
                    rm, ro = res.rewards[sm], res.rewards[so]
                    if res.winner == sm:
                        wins += 1
                    elif res.winner < 0 and abs(rm - ro) < 0.5:
                        draws += 1
                    os = res.info.get("objectiveScore", [0.0, 0.0])
                    obj_diff_sum += (os[sm] - os[so])
                    games += 1
                else:
                    obs_list_new[i] = res.obs
            obs_list = obs_list_new
        return {
            "games": games, "win_rate": round(wins / max(1, games), 4), "draw_rate": round(draws / max(1, games), 4),
            "mean_objective_diff": round(obj_diff_sum / max(1, games), 4),
        }
    finally:
        venv.close()


def run_suite(ckpt_path: str, num_envs: int = 4, max_seconds: int = 3600, perturbations: list[str] | None = None) -> dict[str, Any]:
    names = perturbations or list(PERTURBATIONS.keys())
    results = {}
    for p in names:
        results[p] = eval_checkpoint_on_config(ckpt_path, PERTURBATIONS[p], num_envs=num_envs, max_seconds=max_seconds)
    base_w = results["baseline"]["win_rate"]
    for p, r in results.items():
        r["win_rate_drop_vs_baseline"] = round(r["win_rate"] - base_w, 4)
    return {
        "checkpoint": ckpt_path,
        "game_commit": game_git_commit(),
        "max_seconds": max_seconds,
        "results": results,
        "note": "零样本扰动测试结果；恢复微调需另行显式运行 train_bc.py --config 指定 init_checkpoint。",
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Zero-shot perturbation suite (no training)")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--num-envs", type=int, default=4)
    ap.add_argument("--max-seconds", type=int, default=3600)
    ap.add_argument("--perturbations", nargs="*", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    report = run_suite(args.checkpoint, args.num_envs, args.max_seconds, args.perturbations)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()