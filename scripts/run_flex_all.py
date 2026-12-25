"""End-to-end self-play + formation-randomization PPO -> cross-formation eval + model-vs-model H2H -> ONNX -> replay & card."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fulda_ai.budget_train import evaluate_budget_model, export_budget_onnx  # noqa: E402
from fulda_ai.env import EnvStepCmd, HeadlessProcess, default_env_config  # noqa: E402
from fulda_ai.self_play_ppo import run_self_play_ppo  # noqa: E402
from fulda_ai.models.budget_policy import BudgetCommandModel, parameter_report_budget  # noqa: E402
from scripts.head_to_head_tiers import play_matchup  # noqa: E402


def load_any(ckpt: str | Path) -> BudgetCommandModel:
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    m = BudgetCommandModel(ck["model_config"])
    m.load_state_dict(ck["model_state"])
    m.eval()
    return m


def main() -> None:
    out_root = ROOT / "runs" / "flex_v3"
    out_root.mkdir(parents=True, exist_ok=True)
    init_ckpt = str(ROOT / "runs" / "v23_ppo" / "ckpt_iter_024.pt")

    ppo_cfg = {
        "init_checkpoint": init_ckpt, "out_dir": str(out_root), "num_orders": 6,
        "device": "cuda", "seed": 2026,
        "num_envs": 8, "n_self_lanes": 3, "n_pool_lanes": 2,
        "rollout_steps": 16, "iterations": 24, "max_wall_seconds": 3000,
        "decision_seconds": 600, "episode_max_seconds": 28800,
        "lr": 6e-5, "lr_end": 1.5e-5, "cat_temp": 25.0, "target_kl": 0.06, "opt_steps_per_iter": 2,
        "ppo_minibatch_size": 24,
        "formation_mix": [["scenario", 0.25], ["wide", 0.35], ["scrambled", 0.40]],
        "save_every_iters": 4, "eval_every_iters": 4,
    }
    ppo_res = run_self_play_ppo(ppo_cfg)
    (out_root / "ppo_result.json").write_text(json.dumps(ppo_res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("FLEX_PPO_DONE " + json.dumps({"iters": ppo_res["iterations_done"], "wall_s": ppo_res["wall_s"]}, ensure_ascii=False), flush=True)

    best_sp = ppo_res["best_ckpt"]
    final_sp = ppo_res["final_ckpt"]

    # Cross-formation evaluation vs aggressive script teacher (style 1 uses Attack order 5)
    cross = {}
    seed_counter = 9300000
    new_models_to_eval = [("best_sp", best_sp)]
    if Path(final_sp).resolve() != Path(best_sp).resolve():
        new_models_to_eval.append(("final_sp", final_sp))

    new_evals: dict[str, dict] = {}
    for tag, cpath in new_models_to_eval:
        m = load_any(cpath)
        new_evals[tag] = {}
        for fm in ("scenario", "wide", "scrambled"):
            seed_counter += 77777
            ev = evaluate_budget_model(
                m, opponents=(1,), games_per_opponent=12, num_envs=12, decision_seconds=600,
                max_seconds=21600, win_hold_seconds=21600, loss_share_win=0.30,
                seed_base=seed_counter, cmd_budget=24, formation_mode=fm,
            )
            p = ev["per_opponent"]["script:1"]
            new_evals[tag][fm] = {k: p[k] for k in ("wins", "losses", "draws", "win_rate", "mean_own_loss_share", "mean_game_hours", "finish_reasons", "worker_errors")}
            print(f"CROSS_NEW {tag} {fm} win={p['win_rate']} share={p['mean_own_loss_share']} reasons={p['finish_reasons']}", flush=True)

    old_m = load_any(init_ckpt)
    old_evals = {}
    for fm in ("scenario", "wide", "scrambled"):
        seed_counter += 55555
        ev = evaluate_budget_model(
            old_m, opponents=(1,), games_per_opponent=12, num_envs=12, decision_seconds=600,
            max_seconds=21600, win_hold_seconds=21600, loss_share_win=0.30,
            seed_base=seed_counter, cmd_budget=24, formation_mode=fm,
        )
        p = ev["per_opponent"]["script:1"]
        old_evals[fm] = {k: p[k] for k in ("wins", "losses", "draws", "win_rate", "mean_own_loss_share", "mean_game_hours", "finish_reasons", "worker_errors")}
        print(f"CROSS_OLD {fm} win={p['win_rate']} share={p['mean_own_loss_share']}", flush=True)

    # Pick best new checkpoint by mean own_loss_share across 3 formations (lower better)
    best_tag = min(new_evals, key=lambda t: sum(new_evals[t][fm]["mean_own_loss_share"] for fm in ("scenario", "wide", "scrambled")))
    chosen_ckpt = dict(new_models_to_eval)[best_tag] if best_tag in dict(new_models_to_eval) else best_sp
    for fm in ("scenario", "wide", "scrambled"):
        cross[fm] = {"new": new_evals[best_tag][fm], "old_hard": old_evals[fm]}
    cross["chosen_new_tag"] = best_tag
    cross["chosen_ckpt"] = chosen_ckpt

    # Head-to-head: new chosen model vs old hard model directly on each formation with fresh random seeds
    h2h = []
    for fm in ("scenario", "wide", "scrambled"):
        seed_counter += 31337
        r = play_matchup(chosen_ckpt, init_ckpt, "new_selfplay", "old_hard", games=24, num_envs=12,
                         max_seconds=21600, decision_seconds=600, seed_base=seed_counter, formation_mode=fm)
        row = {k: r[k] for k in ("a_label", "b_label", "games", "a_wins", "b_wins", "draws", "a_win_rate", "a_score_rate", "a_mean_loss_share", "mean_game_hours", "wall_s")}
        row["formation_mode"] = fm
        h2h.append(row)
        print(f"H2H_FLEX {fm} new {r['a_wins']}:{r['b_wins']} old share_new={r['a_mean_loss_share']}", flush=True)

    # Export ONNX FP32 + INT8 (to models_v3 to keep v2 models intact)
    mdir = ROOT / "models_v3"
    mdir.mkdir(exist_ok=True)
    onnx_path = mdir / "fulda_selfplay_v3.onnx"
    meta = export_budget_onnx(chosen_ckpt, onnx_path, int8=True)
    with HeadlessProcess() as env:
        env.reset(default_env_config(cmdBudget=24, maxSeconds=172800, decisionSeconds=600, formationMode="scrambled", teacherStyles=[1, 1]))
        info = env.load_onnx(onnx_path, side=0)
        max_exec = 0
        for _ in range(4):
            r = env.step(EnvStepCmd(onnx=(0,), teacher=(1,), steps=600))
            max_exec = max(max_exec, int(r.info["ordersExecuted"][0]))
    cs_verify = {"load_ok": bool(info.get("ok")), "max_orders_seen": max_exec, "budget_K": 24, "budget_respected": max_exec <= 24}
    print("FLEX_ONNX_CS " + json.dumps(cs_verify), flush=True)

    # Render scrambled-formation battle replay video
    from scripts.render_budget_replay import record_budget_matches, render_budget_video
    matches = record_budget_matches(Path(chosen_ckpt), num_matches=4, max_seconds=172800, decision_seconds=600,
                                    record_cap_seconds=43200, formation_mode="scrambled", opp_style=1)
    rk = lambda m: (1.0 if m["result"] == "win" else (0.6 if m["result"] == "draw" else 0.2)) + min(1.0, sum(m["losses"]) / 25000.0) * 0.6
    chosen_m = max(matches, key=rk)
    vinfo = render_budget_video(chosen_m, Path(chosen_ckpt), ROOT / "promo" / "replay_flex_scrambled.mp4",
                                ROOT / "promo" / "replay_stills_flex", sub_per_step=5)
    print("FLEX_VIDEO " + json.dumps(vinfo), flush=True)

    report = {
        "schema_version": "3.0.0-flex",
        "description": "Domain-randomized self-play PPO + model pool + style-diverse scripts, formation modes scenario/wide/scrambled, Attack order (5)",
        "parameter_report": parameter_report_budget(load_any(chosen_ckpt)),
        "ppo": {k: ppo_res[k] for k in ("iterations_done", "wall_s", "best_ckpt", "final_ckpt", "best_score")},
        "cross_formation_script1": cross, "chosen_ckpt": chosen_ckpt,
        "head_to_head": h2h, "onnx": str(onnx_path), "onnx_int8": str(onnx_path).replace(".onnx", ".int8.onnx"),
        "onnx_meta": meta["export_report"], "csharp_onnx_verify": cs_verify,
        "replay": {"mp4": str(ROOT / "promo" / "replay_flex_scrambled.mp4"), "info": vinfo,
                   "chosen": {k: chosen_m[k] for k in ("model_side", "result", "game_hours", "losses", "own_loss_share")}},
    }
    (out_root / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (mdir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    import subprocess
    subprocess.run([sys.executable, "-m", "scripts.make_flex_card"], cwd=ROOT, check=True)
    print("FLEX_ALL_DONE " + json.dumps({"h2h": [(h["formation_mode"], h["a_wins"], h["b_wins"]) for h in h2h],
                                         "cs": cs_verify}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
