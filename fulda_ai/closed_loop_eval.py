from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import torch

from .env import EnvStepCmd, VecHeadlessEnv, default_env_config
from .inference import TorchPolicyRunner
from .protocol import DEFAULT_GRID, ObsBatch


def evaluate_model_closed_loop(
    model,
    opponents: Sequence[str] = ("builtin", "script:0"),
    games_per_opponent: int = 4,
    num_envs: int | None = None,
    max_seconds: int = 2700,
    decision_seconds: int = 60,
    seed_base: int = 61000,
    scenarios: Sequence[str] = ("mass-corridor",),
    temperature: float = 0.1,
    device: str | torch.device | None = None,
    grid_cfg: dict[str, Any] | None = None,
    progress_callback=None,
    env_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Closed-loop evaluation: model alternates side0/side1; fixed seeds per opponent across candidates.

    Uses C# teacher labels as actions for script opponents and game Command() for builtin opponent.
    Tracks model command mix to detect degenerate all-Keep policies.
    """
    num_envs = int(num_envs or max(4, games_per_opponent))
    num_envs = max(1, num_envs)
    grid_cfg = dict(grid_cfg or DEFAULT_GRID)
    runner = TorchPolicyRunner(model, device)
    venv = VecHeadlessEnv(num_envs)
    per_opp: dict[str, Any] = {}
    all_games: list[dict[str, Any]] = []
    try:
        for opp_idx, opp in enumerate(opponents):
            rounds = math.ceil(games_per_opponent / num_envs)
            opp_games: list[dict[str, Any]] = []
            for r in range(rounds):
                sides_model: list[int] = []
                reset_cfgs: list[dict[str, Any]] = []
                for i in range(num_envs):
                    model_side = i % 2
                    opp_side = 1 - model_side
                    sides_model.append(model_side)
                    ts = [0, 0]
                    bs = [False, False]
                    if opp.startswith("script:"):
                        ts[opp_side] = int(opp.split(":")[1])
                    elif opp == "builtin":
                        bs[opp_side] = True
                    else:
                        raise ValueError(f"closed_loop_eval 暂不支持的对手描述: {opp}")
                    cfg = default_env_config(
                        scenarioId=scenarios[(r + i) % len(scenarios)],
                        seed=seed_base + opp_idx * 10000 + r * 100 + i,
                        decisionSeconds=decision_seconds,
                        maxSeconds=max_seconds,
                        teacherStyles=ts,
                        builtinSides=bs,
                        grid=grid_cfg,
                    )
                    default_fair = {"mode": "free", "symmetricFrontline": True, "objectiveCount": 3, "winHoldSeconds": 180}
                    cfg.update(env_overrides if env_overrides is not None else default_fair)
                    cfg["teacherStyles"] = ts
                    cfg["builtinSides"] = bs
                    reset_cfgs.append(cfg)
                obs_list = venv.reset(reset_cfgs)
                runner.reset_states(range(num_envs))
                finished: list[dict[str, Any] | None] = [None] * num_envs
                # Per-slot running action stats
                keep_sum = [0.0] * num_envs
                pos_sum = [0.0] * num_envs
                step_cnt = [0] * num_envs

                while any(f is None for f in finished):
                    active = [i for i in range(num_envs) if finished[i] is None]
                    acts = runner.act(obs_list, sides_model, active, temperature=temperature)
                    step_cmds = {i: EnvStepCmd(steps=decision_seconds) for i in active}
                    for i in active:
                        ms = sides_model[i]
                        cmd_arr = acts[i]
                        step_cmds[i].external[ms] = cmd_arr
                        if opp.startswith("script:"):
                            step_cmds[i].teacher = (1 - ms,)
                        keep_sum[i] += float(np.mean(cmd_arr[:, 0] == 0))
                        pos_sum[i] += float(np.mean((cmd_arr[:, 0] == 1) | (cmd_arr[:, 0] == 2) | (cmd_arr[:, 0] == 5)))
                        step_cnt[i] += 1

                    res_map = venv.step_subset(step_cmds)
                    for i in active:
                        res = res_map[i]
                        if res.done:
                            ms = sides_model[i]
                            os = res.info.get("objectiveScore", [0.0, 0.0])
                            cl = res.info.get("cumLosses", [0, 0])
                            official_winner = res.winner
                            # Timeout tie-break: objective score first, then losses inflicted (fewer own losses better).
                            eff_winner = official_winner
                            if eff_winner < 0:
                                if abs(os[0] - os[1]) > 1e-6:
                                    eff_winner = 0 if os[0] > os[1] else 1
                                elif cl[0] != cl[1]:
                                    eff_winner = 0 if cl[0] < cl[1] else 1
                            if eff_winner == ms:
                                result = "win"
                            elif eff_winner < 0:
                                result = "draw"
                            else:
                                result = "loss"
                            finished[i] = {
                                "opp": opp, "round": r, "env": i, "model_side": ms,
                                "result": result, "winner": eff_winner, "official_winner": official_winner,
                                "ticks": res.info.get("ticks"),
                                "obj_diff": round(float(os[ms] - os[1 - ms]), 3),
                                "loss_diff": int(cl[ms] - cl[1 - ms]),
                                "model_keep_frac": round(keep_sum[i] / max(1, step_cnt[i]), 4),
                                "model_pos_cmd_frac": round(pos_sum[i] / max(1, step_cnt[i]), 4),
                            }
                        else:
                            obs_list[i] = res.obs

                opp_games.extend(f for f in finished if f is not None)
                if progress_callback is not None:
                    progress_callback(f"closed_loop opp={opp} round={r+1}/{rounds} done")
            wins = sum(1 for g in opp_games if g.get("result") == "win")
            draws = sum(1 for g in opp_games if g.get("result") == "draw")
            losses = sum(1 for g in opp_games if g.get("result") == "loss")
            n = len(opp_games)
            per_opp[opp] = {
                "games": n, "wins": wins, "draws": draws, "losses": losses,
                "win_rate": round(wins / max(1, n), 4),
                "non_loss_rate": round((wins + draws) / max(1, n), 4),
                "score_rate": round((wins + 0.5 * draws) / max(1, n), 4),
                "mean_obj_diff": round(sum(g.get("obj_diff", 0.0) for g in opp_games) / max(1, n), 3),
                "mean_loss_diff": round(sum(g.get("loss_diff", 0) for g in opp_games) / max(1, n), 1),
                "mean_keep_frac": round(sum(g.get("model_keep_frac", 0.0) for g in opp_games) / max(1, n), 4),
                "mean_pos_cmd_frac": round(sum(g.get("model_pos_cmd_frac", 0.0) for g in opp_games) / max(1, n), 4),
                "mean_ticks": round(sum(g.get("ticks") or 0 for g in opp_games) / max(1, n), 1),
            }
            all_games.extend(opp_games)
        tot_w = sum(v["wins"] for v in per_opp.values())
        tot_d = sum(v["draws"] for v in per_opp.values())
        tot_n = sum(v["games"] for v in per_opp.values())
        return {
            "per_opponent": per_opp,
            "overall": {
                "games": tot_n, "wins": tot_w, "draws": tot_d, "losses": tot_n - tot_w - tot_d,
                "win_rate": round(tot_w / max(1, tot_n), 4),
                "score_rate": round((tot_w + 0.5 * tot_d) / max(1, tot_n), 4),
            },
            "games": all_games,
        }
    finally:
        venv.close()
