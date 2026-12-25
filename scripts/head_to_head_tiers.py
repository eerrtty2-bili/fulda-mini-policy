"""Head-to-head closed-loop matches between candidate policy checkpoints (both sides external budget records)."""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fulda_ai.budget_train import BudgetPolicyRunner  # noqa: E402
from fulda_ai.env import EnvStepCmd, VecHeadlessEnv, default_env_config  # noqa: E402
from fulda_ai.models.budget_policy import BudgetCommandModel  # noqa: E402
import torch  # noqa: E402


def load_runner(ckpt: str | Path, device) -> BudgetPolicyRunner:
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    m = BudgetCommandModel(ck["model_config"])
    m.load_state_dict(ck["model_state"])
    m.eval()
    return BudgetPolicyRunner(m, device)


def play_matchup(ck_a: str, ck_b: str, label_a: str, label_b: str, games: int = 24, num_envs: int = 12,
                 max_seconds: int = 21600, decision_seconds: int = 600, seed_base: int = 920000,
                 formation_mode: str = "scenario") -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ra = load_runner(ck_a, device)
    rb = load_runner(ck_b, device)
    venv = VecHeadlessEnv(num_envs)
    results = []
    t0 = time.time()
    try:
        rounds = math.ceil(games / num_envs)
        for r in range(rounds):
            sides_a = [i % 2 for i in range(num_envs)]
            cfgs = []
            for i in range(num_envs):
                ms_a = sides_a[i]
                cfg = default_env_config(seed=seed_base + r * 1000 + i * 31, cmdBudget=24,
                                         decisionSeconds=decision_seconds, maxSeconds=max_seconds,
                                         winHoldSeconds=21600, lossShareWin=0.30, minTotalLossForRatio=12000,
                                         teacherStyles=[0, 0], formationMode=formation_mode)
                cfg["modelSideA"] = ms_a
                cfgs.append(cfg)
            obs = venv.reset(cfgs)
            ra.reset_states()
            rb.reset_states()
            active = list(range(num_envs))
            while active:
                ra_a = ra.act(obs, sides_a, active, threshold=0.5)
                sides_b = [1 - s for s in sides_a]
                rb_a = rb.act(obs, sides_b, active, threshold=0.5)
                cmds = {}
                for i in active:
                    ext = {sides_a[i]: ra_a[i], (1 - sides_a[i]): rb_a[i]}
                    cmds[i] = EnvStepCmd(external=ext, teacher=(), steps=decision_seconds)
                rmap = venv.step_subset(cmds)
                still = []
                for i in active:
                    res = rmap[i]
                    if res.done:
                        ms_a = sides_a[i]
                        l0, l1 = res.info.get("cumLosses") or [0, 0]
                        la, lb = (l0, l1) if ms_a == 0 else (l1, l0)
                        w = res.winner
                        a_res = "win" if w == ms_a else ("loss" if w == (1 - ms_a) else "draw")
                        results.append({"a_result": a_res, "winner": w, "game_hours": round(res.info["ticks"] / 3600.0, 2),
                                        "a_losses": la, "b_losses": lb, "a_loss_share": round(la / max(1, la + lb), 4),
                                        "round": r, "model_side_a": ms_a})
                    else:
                        obs[i] = res.obs
                        still.append(i)
                active = still
    finally:
        venv.close()
    n = len(results)
    aw = sum(1 for x in results if x["a_result"] == "win")
    lw = sum(1 for x in results if x["a_result"] == "loss")
    dw = n - aw - lw
    return {
        "a_label": label_a, "b_label": label_b, "games": n,
        "a_wins": aw, "b_wins": lw, "draws": dw,
        "a_score_rate": round((aw + 0.5 * dw) / max(1, n), 4),
        "a_win_rate": round(aw / max(1, n), 4),
        "a_mean_loss_share": round(sum(x["a_loss_share"] for x in results) / max(1, n), 4),
        "mean_game_hours": round(sum(x["game_hours"] for x in results) / max(1, n), 2),
        "max_seconds": max_seconds, "wall_s": round(time.time() - t0, 1),
        "games_detail": results,
    }


def main() -> None:
    cands = [
        ("ppo_iter24", str(ROOT / "runs/v23_ppo/ckpt_iter_024.pt")),
        ("ppo_iter20", str(ROOT / "runs/v23_ppo/ckpt_iter_020.pt")),
        ("ppo_iter12", str(ROOT / "runs/v23_ppo/best_ppo.pt")),
    ]
    bc = ("bc_best", str(ROOT / "runs/v22_final/bc/best.pt"))
    out = []
    for name, p in cands:
        r = play_matchup(p, bc[1], name, bc[0], games=24, num_envs=12, max_seconds=21600, seed_base=920000)
        out.append(r)
        print("H2H_VS_BC " + json.dumps({k: r[k] for k in ("a_label", "b_label", "a_wins", "b_wins", "draws", "a_score_rate", "a_mean_loss_share", "mean_game_hours", "wall_s")}, ensure_ascii=False), flush=True)
        (ROOT / "runs/v23_ppo/head_to_head.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
