"""End-to-end v1 pipeline: chunked PPO from BC init -> closed-loop eval per chunk (early stop when usable)
-> fresh-seed confirmation -> ONNX/INT8 export -> C# ORT verify -> promo posters -> god-view replay MP4."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fulda_ai.closed_loop_eval import evaluate_model_closed_loop  # noqa: E402
from fulda_ai.env import EnvStepCmd, HeadlessProcess, default_env_config  # noqa: E402
from fulda_ai.export_onnx import export_model  # noqa: E402
from fulda_ai.models import build_model, load_compatible_weights, parameter_report  # noqa: E402
from fulda_ai.train_ppo import run_ppo  # noqa: E402

FRONTLINE_ENV = {
    "mode": "free", "symmetricFrontline": True, "objectiveCount": 3,
    "winHoldSeconds": 180, "decisionSeconds": 60, "maxSeconds": 3600,
}

V1_RL_USABLE = {
    "script0_score_rate_min": 0.35,
    "script1_score_rate_min": 0.50,
    "pos_cmd_frac_range": [0.05, 0.95],
    "note": "PPO 精调直接优化占点与胜负，因此验收看闭环实战得分率与指令活跃区间，不再以模仿老师标签准确率为硬指标。",
}


def judge_rl_usable(closed: dict[str, Any]) -> dict[str, Any]:
    per_opp = closed.get("per_opponent", {})
    s0_sr = per_opp.get("script:0", {}).get("score_rate", 0.0)
    s1_sr = per_opp.get("script:1", {}).get("score_rate", 0.0)
    pos_frac = sum(v.get("mean_pos_cmd_frac", 0.0) for v in per_opp.values()) / max(1, len(per_opp))
    lo, hi = V1_RL_USABLE["pos_cmd_frac_range"]
    checks = {
        "vs_script0_score_rate": s0_sr >= V1_RL_USABLE["script0_score_rate_min"],
        "vs_script1_score_rate": s1_sr >= V1_RL_USABLE["script1_score_rate_min"],
        "active_commands": lo <= pos_frac <= hi,
    }
    return {"usable": all(checks.values()), "checks": checks,
            "script0_score_rate": s0_sr, "script1_score_rate": s1_sr, "pos_cmd_frac": round(pos_frac, 4)}


def load_model_from_ckpt(path: str | Path, device: torch.device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = build_model(ck["model_config"])
    load_compatible_weights(m, ck["model_state"])
    m.to(device).eval()
    return m, ck["model_config"]


def main() -> None:
    t_start = time.time()
    base_out = ROOT / "runs" / "v1_ppo"
    base_out.mkdir(parents=True, exist_ok=True)
    pool_dir = base_out / "pool"
    pool_dir.mkdir(exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    init_ckpt = str(ROOT / "runs" / "v1_s0_linear_target" / "train" / "ckpt_last.pt")
    best_ckpt = init_ckpt
    best_score = -1.0
    best_closed_sel: dict[str, Any] = {}
    best_usable_sel = False

    max_chunks = 10
    updates_per_chunk = 6
    report: dict[str, Any] = {
        "method": "BC init -> chunked PPO with opponent pool (script:0, script:1, past checkpoints)",
        "usable_criteria": V1_RL_USABLE,
        "selection_seed_base": 61000, "confirmation_seed_base": 880000,
        "chunks": [], "started_unix": int(time.time()),
    }

    for c_idx in range(max_chunks):
        chunk_dir = base_out / f"chunk_{c_idx+1:02d}"
        chunk_dir.mkdir(parents=True, exist_ok=True)
        lr_c = 3e-4 * (0.92 ** c_idx)
        ppo_cfg = {
            "model": torch.load(best_ckpt, map_location="cpu", weights_only=False)["model_config"],
            "init_checkpoint": best_ckpt,
            "device": str(device),
            "num_envs": 8, "rollout_steps": 16,
            "max_updates": updates_per_chunk,
            "decision_seconds": 60, "max_seconds": 3600,
            "lr": lr_c, "entropy_coef": 0.015, "value_coef": 0.5,
            "gamma": 0.995, "gae_lambda": 0.95, "clip_eps": 0.2,
            "ppo_epochs": 2, "ppo_minibatch_steps": 8,
            "target_kl": 0.05, "reward_scale": 10.0, "xy_std": 0.018,
            "opponent_types": ["script:0", "script:1", "self_past"],
            "opponent_pool_dir": str(pool_dir),
            "out_dir": str(chunk_dir),
            "save_every": 2,
            "env_overrides": FRONTLINE_ENV,
            "reward_weights": {"objective": 4.0, "casualty": 0.3, "terminal": 20.0, "progress": 0.5},
        }
        (chunk_dir / "config_used.json").write_text(json.dumps(ppo_cfg, ensure_ascii=False, indent=2), encoding="utf-8")
        t0 = time.time()
        run_ppo(ppo_cfg, dry_run=False)
        train_s = round(time.time() - t0, 1)

        chunk_last = str(chunk_dir / "ckpt_last.pt")
        model, _ = load_model_from_ckpt(chunk_last, device)
        closed = evaluate_model_closed_loop(
            model, opponents=("script:0", "script:1"), games_per_opponent=8, num_envs=8,
            max_seconds=2700, decision_seconds=60, seed_base=61000, temperature=0.05, device=device,
        )
        judge = judge_rl_usable(closed)
        comp_score = round(0.5 * judge["script0_score_rate"] + 0.5 * judge["script1_score_rate"] + (0.3 if judge["usable"] else 0.0), 5)
        if comp_score > best_score:
            best_score = comp_score
            best_ckpt = chunk_last
            best_closed_sel = closed
            best_usable_sel = judge["usable"]
        del model

        ch_rec = {
            "chunk": c_idx + 1, "train_wall_s": train_s, "lr": lr_c,
            "eval_ckpt": chunk_last, "closed_overall": closed["overall"],
            "closed_per_opp": {k: {"wins": v["wins"], "draws": v["draws"], "losses": v["losses"], "score_rate": v["score_rate"]}
                               for k, v in closed["per_opponent"].items()},
            "judge": judge, "global_best_ckpt": best_ckpt, "global_best_score": best_score,
        }
        report["chunks"].append(ch_rec)
        (base_out / "status.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print("PPO_CHUNK " + json.dumps(ch_rec, ensure_ascii=False), flush=True)
        if judge["usable"]:
            break

    # Final confirmation on fresh unseen seeds vs 3 script styles
    final_model, model_cfg = load_model_from_ckpt(best_ckpt, device)
    confirm_closed = evaluate_model_closed_loop(
        final_model, opponents=("script:0", "script:1", "script:2"),
        games_per_opponent=8, num_envs=8, max_seconds=3600, decision_seconds=60,
        seed_base=880000, temperature=0.05, device=device,
    )
    # Build confirmation judge using script:0/1 subset (same thresholds)
    sub_closed = {"per_opponent": {k: confirm_closed["per_opponent"][k] for k in ("script:0", "script:1") if k in confirm_closed["per_opponent"]}}
    confirm_usable = judge_rl_usable(sub_closed)

    models_dir = ROOT / "models_v1"
    models_dir.mkdir(exist_ok=True)
    onnx_path = models_dir / "fulda_bot_v1.onnx"
    export_model(final_model.cpu().eval(), onnx_path, model_cfg, source=f"v1 PPO best: {best_ckpt}", int8=True)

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
        "parameter_report": parameter_report(build_model(model_cfg)),
        "selection_usable": best_usable_sel,
        "selection_closed_overall": best_closed_sel.get("overall"),
        "confirmation_closed_overall": confirm_closed["overall"],
        "confirmation_closed_per_opponent": confirm_closed["per_opponent"],
        "confirmation_usable_judgement": confirm_usable,
        "exported_onnx": str(onnx_path),
        "exported_int8_onnx": str(onnx_path).replace(".onnx", ".int8.onnx"),
        "onnx_size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 3),
        "csharp_onnx_verify": cs_verify,
        "v1_total_wall_s": round(time.time() - t_start, 1),
    }
    (ROOT / "runs" / "v1_usable_geo").mkdir(parents=True, exist_ok=True)
    (ROOT / "runs" / "v1_usable_geo" / "report.json").write_text(
        json.dumps({"method": "PPO", "final": report["final"]}, ensure_ascii=False, indent=2), encoding="utf-8")
    (models_dir / "closed_loop_confirmation.json").write_text(json.dumps(confirm_closed, ensure_ascii=False, indent=2), encoding="utf-8")

    # Promo images
    subprocess.run([sys.executable, "scripts/make_promo_materials.py"], cwd=ROOT, check=True)
    # God-view replay video on best v1 model (vs script:0 strong opponent for rich engagement)
    subprocess.run([sys.executable, "scripts/render_god_view_replay.py", "--checkpoint", best_ckpt,
                    "--out", str(ROOT / "promo" / "replay_v1.mp4"), "--opp-style", "0"], cwd=ROOT, check=True)

    print(json.dumps({"v1_pipeline_done": True, "final": report["final"]}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
