"""Post-PPO pipeline: difficulty ladder selection -> ONNX/INT8 export -> C# verify -> fresh-seed & 48h eval -> video & promo."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fulda_ai.budget_train import evaluate_budget_model, export_budget_onnx  # noqa: E402
from fulda_ai.env import EnvStepCmd, HeadlessProcess, default_env_config  # noqa: E402
from fulda_ai.models.budget_policy import BudgetCommandModel, parameter_report_budget  # noqa: E402


def eval_retry(model, **kw) -> dict:
    for attempt in range(2):
        try:
            return evaluate_budget_model(model, **kw)
        except Exception as e:
            print(f"EVAL_RETRY attempt={attempt+1} err={repr(e)}", flush=True)
    return evaluate_budget_model(model, **kw)


def load_model(ckpt: str | Path) -> BudgetCommandModel:
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    m = BudgetCommandModel(ck["model_config"])
    m.load_state_dict(ck["model_state"])
    m.eval()
    return m


def ckpt_hash(path: str | Path) -> str:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    h = hashlib.sha256()
    for k in sorted(ck["model_state"]):
        t = ck["model_state"][k]
        if t.numel() > 0:
            h.update(t.numpy().tobytes())
            break
    h.update(str(sum(v.sum().item() for v in ck["model_state"].values())).encode())
    return h.hexdigest()[:16]


def np_linspace_indices(n_mid: int, k: int) -> list[int]:
    if n_mid <= k:
        return list(range(n_mid))
    return [int(round(i * (n_mid - 1) / (k - 1))) for i in range(k)]


def compact_eval(ev: dict) -> dict:
    p = ev["per_opponent"]["script:0"]
    return {k: p[k] for k in ("games", "wins", "draws", "losses", "worker_errors", "win_rate", "score_rate",
                              "mean_game_hours", "mean_own_loss_share", "max_orders_seen", "budget_K",
                              "finish_reasons", "game_details")}


def main() -> None:
    t0 = time.time()
    out_root = ROOT / "runs" / "v23_ppo"
    ppo_res = json.loads((out_root / "ppo_result.json").read_text(encoding="utf-8"))

    curated = [
        ("bc_best", ROOT / "runs" / "v22_final" / "bc" / "best.pt"),
        ("ppo_iter12_best", ROOT / "runs" / "v23_ppo" / "best_ppo.pt"),
        ("ppo_iter12_ckpt", ROOT / "runs" / "v23_ppo" / "ckpt_iter_012.pt"),
        ("ppo_iter20", ROOT / "runs" / "v23_ppo" / "ckpt_iter_020.pt"),
        ("ppo_iter24", ROOT / "runs" / "v23_ppo" / "ckpt_iter_024.pt"),
        ("prev_ppo_iter04", ROOT / "runs" / "v23_ppo_preserve" / "ckpt_iter_004.pt"),
        ("prev_ppo_iter16", ROOT / "runs" / "v23_ppo_preserve" / "ckpt_iter_016.pt"),
    ]
    uniq_cands = []
    seen_hash = set()
    for label, pp in curated:
        if not pp.exists():
            continue
        hh = ckpt_hash(pp)
        if hh in seen_hash:
            continue
        seen_hash.add(hh)
        uniq_cands.append((label, str(pp)))

    ladder_rows = []
    for idx, (label, cpath) in enumerate(uniq_cands):
        m = load_model(cpath)
        ev = eval_retry(
            m, opponents=(0,), games_per_opponent=12, num_envs=12,
            max_seconds=21600, decision_seconds=300, win_hold_seconds=21600,
            loss_share_win=0.30, seed_base=60000, threshold=0.5, cmd_budget=24,
        )
        p = ev["per_opponent"]["script:0"]
        sc = round(p["score_rate"] - 0.5 * p["mean_own_loss_share"], 5)
        ladder_rows.append({"ckpt": cpath, "label": label, "bench_window_hours": 6,
                            "composite_score": sc, "eval": compact_eval(ev)})
        print(f"LADDER_BENCH {idx+1}/{len(uniq_cands)} {label} score={sc} win={p['win_rate']} loss_share={p['mean_own_loss_share']} werr={p.get('worker_errors')}", flush=True)

    ranked = sorted(ladder_rows, key=lambda r: r["composite_score"], reverse=True)
    hard_row = ranked[0]
    easy_row = ranked[-1] if ranked[-1]["ckpt"] != hard_row["ckpt"] else ranked[0]
    remaining = [r for r in ranked if r["ckpt"] not in (hard_row["ckpt"], easy_row["ckpt"])]
    mid_target = 0.5 * (hard_row["composite_score"] + easy_row["composite_score"])
    med_row = min(remaining, key=lambda r: abs(r["composite_score"] - mid_target)) if remaining else hard_row
    tier_map = {"easy": easy_row, "medium": med_row, "hard": hard_row}

    models_dir = ROOT / "models_v2"
    models_dir.mkdir(exist_ok=True)
    tier_exports = {}
    cs_checks = {}
    for tier, row in tier_map.items():
        onnx_p = models_dir / f"fulda_policy_v2_{tier}.onnx"
        meta = export_budget_onnx(row["ckpt"], onnx_p, int8=True)
        tier_exports[tier] = {"onnx": str(onnx_p), "int8": str(onnx_p).replace(".onnx", ".int8.onnx"),
                              "ckpt": row["ckpt"], "max_abs_err": meta["export_report"]["max_abs_err"],
                              "int8_size_mb": meta["export_report"]["int8_size_mb"]}
        cs_ok = {}
        for tag, pth in (("fp32", onnx_p), ("int8", Path(tier_exports[tier]["int8"]))):
            with HeadlessProcess() as env:
                env.reset(default_env_config(cmdBudget=24, maxSeconds=172800, decisionSeconds=300))
                info = env.load_onnx(pth, side=0)
                max_exec = 0
                for _ in range(4):
                    r = env.step(EnvStepCmd(onnx=(0,), teacher=(1,), steps=300))
                    max_exec = max(max_exec, int(r.info["ordersExecuted"][0]))
                cs_ok[tag] = {"load_ok": bool(info.get("ok")), "max_orders_seen": max_exec,
                              "budget_respected": max_exec <= 24}
        cs_checks[tier] = cs_ok
        print(f"TIER_EXPORTED {tier} {tier_exports[tier]} cs={cs_ok}", flush=True)

    import shutil
    shutil.copy2(models_dir / "fulda_policy_v2_hard.onnx", models_dir / "fulda_budget_v2.onnx")
    shutil.copy2(models_dir / "fulda_policy_v2_hard.int8.onnx", models_dir / "fulda_budget_v2.int8.onnx")
    shutil.copy2(models_dir / "fulda_policy_v2_hard.meta.json", models_dir / "fulda_budget_v2.meta.json")

    # Apples-to-apples 12h window on fresh seeds 880000 (same seeds used by BC confirmation)
    confirm_12h = {}
    for tier in ("easy", "medium", "hard"):
        m = load_model(tier_map[tier]["ckpt"])
        ev = eval_retry(
            m, opponents=(0,), games_per_opponent=12, num_envs=12,
            max_seconds=43200, decision_seconds=300, win_hold_seconds=21600,
            loss_share_win=0.30, seed_base=880000, threshold=0.5, cmd_budget=24,
        )
        confirm_12h[tier] = compact_eval(ev)
        print(f"CONFIRM_12H {tier} {confirm_12h[tier]['wins']}W-{confirm_12h[tier]['losses']}L hours={confirm_12h[tier]['mean_game_hours']} share={confirm_12h[tier]['mean_own_loss_share']}", flush=True)

    # Full 48h official rules evaluation on hard model (fresh seeds 660000)
    hard_m = load_model(tier_map["hard"]["ckpt"])
    full_48h = compact_eval(eval_retry(
        hard_m, opponents=(0,), games_per_opponent=12, num_envs=12,
        max_seconds=172800, decision_seconds=300, win_hold_seconds=21600,
        loss_share_win=0.30, seed_base=660000, threshold=0.5, cmd_budget=24,
    ))
    print("FULL_48H_HARD " + json.dumps({k: full_48h[k] for k in ("wins", "losses", "draws", "mean_game_hours", "mean_own_loss_share", "finish_reasons")}, ensure_ascii=False), flush=True)

    # Render god-view replay video of hard model under full 48h rules
    from scripts.render_budget_replay import record_budget_matches, render_budget_video
    matches = record_budget_matches(Path(tier_map["hard"]["ckpt"]), num_matches=4, max_seconds=172800,
                                    decision_seconds=300, win_hold=21600, loss_share=0.30, record_cap_seconds=43200)

    def rank(m):
        rb = 1.0 if m["result"] == "win" else (0.6 if m["result"] == "draw" else 0.2)
        return rb + min(1.0, m["game_hours"] / 6.0) * 0.3 + min(1.0, sum(m["losses"]) / 30000.0) * 0.4

    chosen = max(matches, key=rank)
    info = render_budget_video(chosen, Path(tier_map["hard"]["ckpt"]), ROOT / "promo" / "replay_v2.mp4",
                               ROOT / "promo" / "replay_stills_v2", sub_per_step=5)
    replay_rep = {"chosen": {k: chosen[k] for k in ("model_side", "result", "game_hours", "losses", "own_loss_share")},
                  "all_4": [{k: m[k] for k in ("match_idx", "model_side", "result", "game_hours", "losses", "own_loss_share")} for m in matches],
                  "video": info}
    (ROOT / "promo" / "replay_v2_report.json").write_text(json.dumps(replay_rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print("REPLAY_V2_DONE " + json.dumps(replay_rep, ensure_ascii=False), flush=True)

    report = {
        "schema_version": "2.1.0",
        "rules": {"max_game_hours": 48, "favorable_hold_hours": 6, "suppression_loss_share": 0.30,
                  "min_total_loss_for_ratio": 12000, "annihilation_frac": 0.20},
        "parameter_report": parameter_report_budget(hard_m),
        "ppo_train": {k: ppo_res[k] for k in ("iterations_done", "wall_s", "best_ckpt", "best_score")},
        "ladder_benchmark": ladder_rows,
        "tiers": {t: {"ckpt": tier_map[t]["ckpt"], "bench_6h_score": tier_map[t]["composite_score"],
                      "bench_6h_eval": tier_map[t]["eval"], "export": tier_exports[t]} for t in tier_map},
        "csharp_onnx_verify": cs_checks,
        "confirm_12h_fresh_seeds": confirm_12h,
        "bc_baseline_12h_ref": {"wins": 2, "losses": 6, "win_rate": 0.25, "mean_game_hours": 12.0,
                                "mean_own_loss_share": 0.5067,
                                "note": "BC run used minTotalLossForRatio=20000 and old hotspot rule; all v2.1 PPO tiers here evaluated with minTotalLossForRatio=12000 and unit-based 64-cell favorable control."},
        "hard_full_48h_eval": full_48h,
        "replay": replay_rep,
        "post_ppo_wall_s": round(time.time() - t0, 1),
    }
    (out_root / "final_v2_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (models_dir / "v2_ppo_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    subprocess.run([sys.executable, "-m", "scripts.make_promo_v23"], cwd=ROOT, check=True)
    print("V23_POST_PPO_ALL_DONE " + json.dumps({
        "confirm_12h": {t: {k: confirm_12h[t][k] for k in ("wins", "losses", "mean_own_loss_share", "mean_game_hours")} for t in confirm_12h},
        "full_48h": {k: full_48h[k] for k in ("wins", "losses", "mean_game_hours", "mean_own_loss_share", "finish_reasons")},
        "post_wall_s": report["post_ppo_wall_s"],
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
