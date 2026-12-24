"""Benchmark suite & round-robin Elo evaluation (no training performed).

Agent specs:
  script:0 | script:1 | script:2   (three heuristic teachers)
  builtin                           (game native Command()/FreeMovement auto command)
  ckpt:<path/to/model.pt>           (PyTorch checkpoint, batched on GPU)
  onnx:<path/to/model.onnx>         (exported ONNX via onnxruntime)

Examples (user-triggered):
  python -m fulda_ai.eval_elo --agents script:0 script:1 script:2 --num-envs 6 --rounds 2 --max-seconds 3600
"""
from __future__ import annotations
from .protocol import DEFAULT_GRID, ObsBatch, teacher_labels_to_c_actions


import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from .env import EnvStepCmd, VecHeadlessEnv, default_env_config, game_git_commit
from .inference import OnnxPolicyRunner, TorchPolicyRunner


def _compute_elo(results: list[tuple[str, str, float]], initial: float = 1500.0, k: float = 24.0) -> dict[str, float]:
    names = sorted({n for r in results for n in r[:2]})
    rating = {n: initial for n in names}
    for a, b, sa in results:
        ea = 1.0 / (1.0 + 10 ** ((rating[b] - rating[a]) / 400.0))
        rating[a] += k * (sa - ea)
        rating[b] -= k * (sa - ea)
    return {n: round(v, 1) for n, v in sorted(rating.items())}


class AgentEvaluator:
    def __init__(self, specs: dict[str, str], device: str | None = None):
        self.specs = specs
        self.device = device
        self._torch_runners: dict[str, TorchPolicyRunner] = {}
        self._onnx_runners: dict[str, OnnxPolicyRunner] = {}
        for name, spec in specs.items():
            if spec.startswith("ckpt:"):
                self._torch_runners[name] = TorchPolicyRunner.from_checkpoint(spec[5:], device)
            elif spec.startswith("onnx:"):
                self._onnx_runners[name] = OnnxPolicyRunner(spec[5:])

    def reset_episode(self) -> None:
        for r in self._torch_runners.values():
            r.reset_states()
        for r in self._onnx_runners.values():
            r.reset_states()

    def actions_for_side(self, agent_name: str, obs_list: list[ObsBatch], side_list: list[int],
                         temperature: float = 0.2, grid_cfg: dict[str, Any] | None = None) -> dict[int, np.ndarray]:
        spec = self.specs[agent_name]
        idxs = [i for i in range(len(obs_list)) if side_list[i] >= 0]
        if not idxs:
            return {}
        if spec.startswith("ckpt:"):
            return self._torch_runners[agent_name].act(obs_list, side_list, idxs, temperature=temperature)
        if spec.startswith("onnx:"):
            return {i: self._onnx_runners[agent_name].act(obs_list[i], side_list[i], env_index=i, temperature=temperature)
                    for i in idxs}
        raise ValueError(f"{agent_name} ({spec}) 不使用模型动作接口")

    @staticmethod
    def side_env_control(spec: str, teacher_style_hint: int | None = None) -> dict[str, Any]:
        if spec.startswith("script:"):
            st = int(spec.split(":")[1])
            return {"kind": "script", "style": st}
        if spec == "builtin":
            return {"kind": "builtin"}
        return {"kind": "external"}


def run_round_robin(
    agents: dict[str, str],
    num_envs: int = 4,
    rounds: int = 2,
    max_seconds: int = 3600,
    decision_seconds: int = 60,
    scenarios: list[str] | None = None,
    seed_base: int = 12345,
    suite_name: str = "adhoc",
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    scenarios = scenarios or ["mass-corridor"]
    evaluator = AgentEvaluator(agents)
    venv = VecHeadlessEnv(num_envs)
    names = list(agents.keys())
    game_records: list[dict[str, Any]] = []
    t0 = time.time()
    try:
        for ai in range(len(names)):
            for bi in range(ai, len(names)):
                na, nb = names[ai], names[bi]
                if na == nb:
                    continue
                sa, sb = agents[na], agents[nb]
                for r in range(rounds):
                    # Build per-env control configs; side A alternates by env index to cancel side bias.
                    learn_map_a, learn_map_b = [], []
                    reset_cfgs: list[dict[str, Any]] = []
                    styles_side = [0, 0]
                    for i in range(num_envs):
                        side_a = i % 2  # 0 or 1
                        side_b = 1 - side_a
                        learn_map_a.append(side_a)
                        learn_map_b.append(side_b)
                        ca, cb = evaluator.side_env_control(sa), evaluator.side_env_control(sb)
                        ts = [0, 0]
                        bs = [False, False]
                        for side, cc in ((side_a, ca), (side_b, cb)):
                            if cc["kind"] == "script":
                                ts[side] = cc["style"]
                            elif cc["kind"] == "builtin":
                                bs[side] = True
                        cfg_i = default_env_config(
                            scenarioId=scenarios[(r * num_envs + i) % len(scenarios)],
                            seed=seed_base + r * 1000 + i,
                            maxSeconds=max_seconds,
                            decisionSeconds=decision_seconds,
                            teacherStyles=ts,
                            builtinSides=bs,
                        )
                        reset_cfgs.append(cfg_i)
                    obs_list = venv.reset(reset_cfgs)
                    evaluator.reset_episode()
                    finished: list[dict[str, Any] | None] = [None] * num_envs

                    while any(f is None for f in finished):
                        active = [i for i in range(num_envs) if finished[i] is None]
                        cmds = {i: EnvStepCmd(steps=decision_seconds) for i in active}
                        for name, spec, side_list in ((na, sa, learn_map_a), (nb, sb, learn_map_b)):
                            ctrl = evaluator.side_env_control(spec)
                            sub_sides = [-1] * num_envs
                            if ctrl["kind"] == "external":
                                for i in active:
                                    sub_sides[i] = side_list[i]
                                grid_cfg = dict(DEFAULT_GRID)
                                acts = evaluator.actions_for_side(name, obs_list, sub_sides, temperature=0.2, grid_cfg=grid_cfg)
                                for i, a in acts.items():
                                    cmds[i].external[side_list[i]] = a
                            elif ctrl["kind"] == "script":
                                for i in active:
                                    obs = obs_list[i]
                                    t_labels = obs.teacher_for_side(side_list[i]).copy()
                                    # Labels already come from configured teacherStyles on that side.
                                    cmds[i].external[side_list[i]] = teacher_labels_to_c_actions(t_labels)
                            # builtin: nothing to send for that side (builtinSides handles it)
                        res_map = venv.step_subset({i: cmds[i] for i in active})
                        new_obs: dict[int, ObsBatch] = {}
                        for i in active:
                            res = res_map[i]
                            if res.done or finished[i] is not None:
                                sa_side, sb_side = learn_map_a[i], learn_map_b[i]
                                ra, rb = res.rewards[sa_side], res.rewards[sb_side]
                                winner = res.winner
                                score_a = 1.0 if (winner == sa_side or (winner < 0 and ra > rb + 0.5)) else (
                                    0.0 if (winner == sb_side or rb > ra + 0.5) else 0.5)
                                finished[i] = {
                                    "a": na, "b": nb, "round": r, "env": i,
                                    "side_a": sa_side, "winner": winner,
                                    "score_a": score_a,
                                    "rewards": [round(ra, 3), round(rb, 3)],
                                    "cum_losses": res.info.get("cumLosses"),
                                    "ticks": res.info.get("ticks"),
                                }
                            else:
                                new_obs[i] = res.obs
                        # Update obs_list for continuing envs; finished envs keep last obs (unused).
                        for i in active:
                            if finished[i] is None and i in new_obs:
                                obs_list[i] = new_obs[i]
                        if all(f is not None for f in finished):
                            break

                    game_records.extend(f for f in finished if f is not None)

        elo_pairs = [(g["a"], g["b"], float(g["score_a"])) for g in game_records]
        summary: dict[str, Any] = {}
        for name in names:
            games = [g for g in game_records if g["a"] == name or g["b"] == name]
            wins = sum(1 for g in games if (g["a"] == name and g["score_a"] == 1.0) or (g["b"] == name and g["score_a"] == 0.0))
            draws = sum(1 for g in games if g["score_a"] == 0.5)
            summary[name] = {
                "games": len(games), "wins": wins, "draws": draws, "losses": len(games) - wins - draws,
                "win_rate": round(wins / max(1, len(games)), 4),
            }
        report = {
            "suite": suite_name,
            "game_commit": game_git_commit(),
            "rules_reference": "central-europe.json (see runtime meta rules_hash per worker)",
            "wall_s": round(time.time() - t0, 2),
            "config": {"num_envs": num_envs, "rounds": rounds, "max_seconds": max_seconds,
                       "decision_seconds": decision_seconds, "scenarios": scenarios, "seed_base": seed_base},
            "agents": agents,
            "summary": summary,
            "elo": _compute_elo(elo_pairs),
            "games": game_records,
            "note": "胜率分母=总局数(含平局)；Elo 仅作相对参考，改动评测口径需另起可比性记录。",
        }
        if out_path is not None:
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            Path(out_path).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return report
    finally:
        venv.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Round-robin benchmark & Elo runner (no training)")
    ap.add_argument("--agents", nargs="+", default=None, help="name=spec pairs, e.g. t0=script:0 ckpt1=ckpt:runs/bc/ckpt_last.pt")
    ap.add_argument("--spec-list", nargs="+", default=None, help="shorthand: specs auto-named, e.g. script:0 script:1")
    ap.add_argument("--suite", type=str, default=None, help="Benchmark JSON manifest path")
    ap.add_argument("--num-envs", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--max-seconds", type=int, default=3600)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    if args.suite:
        manifest = json.loads(Path(args.suite).read_text(encoding="utf-8"))
        report = run_round_robin(
            agents=manifest["agents"], num_envs=args.num_envs if args.num_envs else manifest.get("num_envs", 8),
            rounds=manifest.get("rounds", 4), max_seconds=manifest.get("max_seconds", 3600),
            decision_seconds=manifest.get("decision_seconds", 60), scenarios=manifest.get("scenarios", ["mass-corridor"]),
            seed_base=manifest.get("seed_base", 20261224), suite_name=manifest.get("name", "suite"),
            out_path=args.out or manifest.get("report_path", "runs/eval/suite_report.json"),
        )
    else:
        agents: dict[str, str] = {}
        if args.spec_list:
            for i, s in enumerate(args.spec_list):
                agents[f"{s.replace(':', '_').replace('/', '_')}_{i}"] = s
        for pair in (args.agents or []):
            k, v = pair.split("=", 1)
            agents[k] = v
        report = run_round_robin(agents, num_envs=args.num_envs, rounds=args.rounds, max_seconds=args.max_seconds, out_path=args.out)
    print(json.dumps({k: report[k] for k in ("suite", "wall_s", "summary", "elo")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()