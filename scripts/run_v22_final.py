"""v2.1 scenario-mode final pipeline: BC (soft spatial KL) -> 12h closed-loop eval -> teacher mirror ref -> ONNX/INT8 + C# -> replay video."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fulda_ai.budget_train import (evaluate_budget_model, export_budget_onnx, make_budget_config,  # noqa: E402
                                   run_budget_bc)
from fulda_ai.env import EnvStepCmd, HeadlessProcess, VecHeadlessEnv, default_env_config  # noqa: E402
from fulda_ai.models.budget_policy import BudgetCommandModel  # noqa: E402


def teacher_mirror_reference(num_envs: int = 8, max_seconds: int = 43200, decision_seconds: int = 300) -> dict:
    venv = VecHeadlessEnv(num_envs)
    games = []
    try:
        cfgs = [default_env_config(seed=770000 + i, cmdBudget=24, decisionSeconds=decision_seconds,
                                   maxSeconds=max_seconds, winHoldSeconds=21600, lossShareWin=0.30,
                                   teacherStyles=[0, 0]) for i in range(num_envs)]
        venv.reset(cfgs)
        active = set(range(num_envs))
        while active:
            cmds = {i: EnvStepCmd(teacher=(0, 1), steps=decision_seconds) for i in active}
            rmap = venv.step_subset(cmds)
            for i in list(active):
                r = rmap[i]
                if r.done or r.info["ticks"] >= max_seconds:
                    l0, l1 = r.info.get("cumLosses", [0, 0])
                    games.append({"ticks": int(r.info["ticks"]), "winner": int(r.winner),
                                  "done_early": bool(r.done), "losses": [int(l0), int(l1)]})
                    active.discard(i)
    finally:
        venv.close()
    return {"games": games,
            "mean_hours": round(sum(g["ticks"] / 3600.0 for g in games) / max(1, len(games)), 2),
            "early_finish_count": sum(1 for g in games if g["done_early"]),
            "mean_total_losses": round(sum(sum(g["losses"]) for g in games) / max(1, len(games)), 1)}


def main() -> None:
    t_start = time.time()
    out_root = ROOT / "runs" / "v22_final"
    out_root.mkdir(parents=True, exist_ok=True)

    mc = make_budget_config(command_budget=24)
    bc_cfg = {
        "model": mc, "seed": 42, "device": "cuda",
        "num_envs": 12, "minibatch_size": 6, "max_updates": 600,
        "lr": 5e-4, "warmup": 20, "decision_seconds": 300,
        "env_max_seconds": 172800, "env_win_hold": 21600,
        "eval_every": 100, "log_every": 10,
        "val_cache": str(out_root / "val_cache.npz"),
        "out_dir": str(out_root / "bc"),
    }
    bc_res = run_budget_bc(bc_cfg, smoke=False)
    (out_root / "bc_result.json").write_text(json.dumps(bc_res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("V22_BC_DONE " + json.dumps({k: bc_res[k] for k in ("updates", "wall_s", "initial_val", "final_val")}, ensure_ascii=False), flush=True)

    ck = torch.load(bc_res["chosen_ckpt"], map_location="cpu", weights_only=False)
    model = BudgetCommandModel(ck["model_config"])
    model.load_state_dict(ck["model_state"])

    ref = teacher_mirror_reference(num_envs=8, max_seconds=43200, decision_seconds=300)
    print("V22_TEACHER_MIRROR " + json.dumps(ref, ensure_ascii=False), flush=True)

    sel_eval = evaluate_budget_model(
        model, opponents=(0,), games_per_opponent=8, num_envs=8,
        max_seconds=43200, decision_seconds=300, win_hold_seconds=21600,
        loss_share_win=0.30, seed_base=60000, threshold=0.5, cmd_budget=24,
    )
    print("V22_SEL_EVAL " + json.dumps(sel_eval, ensure_ascii=False), flush=True)

    conf_eval = evaluate_budget_model(
        model, opponents=(0,), games_per_opponent=8, num_envs=8,
        max_seconds=43200, decision_seconds=300, win_hold_seconds=21600,
        loss_share_win=0.30, seed_base=880000, threshold=0.5, cmd_budget=24,
    )
    print("V22_CONF_EVAL " + json.dumps(conf_eval, ensure_ascii=False), flush=True)

    models_dir = ROOT / "models_v2"
    models_dir.mkdir(exist_ok=True)
    onnx_path = models_dir / "fulda_budget_v2.onnx"
    onnx_meta = export_budget_onnx(bc_res["chosen_ckpt"], onnx_path, int8=True)
    print("V22_ONNX_EXPORTED " + json.dumps(onnx_meta, ensure_ascii=False), flush=True)

    cs_verify = {}
    with HeadlessProcess() as env:
        env.reset(default_env_config(cmdBudget=24, maxSeconds=172800, decisionSeconds=300))
        info = env.load_onnx(onnx_path, side=0)
        max_exec = 0
        r = None
        for _ in range(4):
            r = env.step(EnvStepCmd(onnx=(0,), teacher=(1,), steps=300))
            max_exec = max(max_exec, int(r.info["ordersExecuted"][0]))
        cs_verify = {"load_info": info, "ticks_after_4_steps": r.obs.meta["ticks"], "max_model_orders_seen": max_exec,
                     "budget_K": 24, "budget_respected": max_exec <= 24}
    print("V22_CS_VERIFY " + json.dumps(cs_verify, ensure_ascii=False), flush=True)

    report = {
        "schema_version": "2.1.0",
        "mode": "scenario (mass-corridor duties/terrain rates, game objectives ignored)",
        "rules": {"max_game_hours": 48, "favorable_hold_hours": 6, "suppression_loss_share": 0.30,
                  "annihilation_frac": 0.20, "eval_window_hours": 12},
        "bc": bc_res, "teacher_mirror_reference": ref,
        "selection_eval": sel_eval, "confirmation_eval": conf_eval,
        "onnx": str(onnx_path), "onnx_meta": onnx_meta,
        "csharp_onnx_verify": cs_verify,
        "train_eval_wall_s": round(time.time() - t_start, 1),
    }
    (out_root / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (models_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    arg_json = out_root / "video_args.json"
    arg_json.write_text(json.dumps({"ckpt": str(bc_res["chosen_ckpt"])}), encoding="utf-8")
    render_code = (
        "import json, sys; from pathlib import Path; "
        "sys.path.insert(0, '.'); sys.path.insert(0, 'scripts'); "
        "from render_budget_replay import record_budget_matches, render_budget_video; "
        f"d=json.loads(Path(r'{arg_json}').read_text(encoding='utf-8'));"
        "ck=Path(d['ckpt']); ms=record_budget_matches(ck, max_seconds=43200, record_cap_seconds=43200); "
        "rk=lambda m: (1.0 if m['result']=='win' else (0.6 if m['result']=='draw' else 0.2))+min(1.0,m['game_hours']/6.0)*0.4+min(1.0,sum(m['losses'])/30000.0)*0.4; "
        "ch=max(ms,key=rk); ch['max_h']=12; "
        f"info=render_budget_video(ch, ck, Path(r'{ROOT / 'promo' / 'replay_v2.mp4'}'), Path(r'{ROOT / 'promo' / 'replay_stills_v2'}'), sub_per_step=5);"
        "rep={'chosen':{k:ch[k] for k in ('model_side','result','game_hours','losses','own_loss_share')},"
        "'all_4':[{k:m[k] for k in ('match_idx','model_side','result','game_hours','losses','own_loss_share')} for m in ms],'video':info};"
        f"Path(r'{ROOT / 'promo' / 'replay_v2_report.json'}').write_text(json.dumps(rep,ensure_ascii=False,indent=2),encoding='utf-8');"
        "print('VIDEO_OK', json.dumps(info))"
    )
    subprocess.run([sys.executable, "-c", render_code], cwd=ROOT, check=True)

    report["replay_video"] = str(ROOT / "promo" / "replay_v2.mp4")
    report["replay_info"] = json.loads((ROOT / "promo" / "replay_v2_report.json").read_text(encoding="utf-8"))
    report["total_wall_s"] = round(time.time() - t_start, 1)
    (out_root / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (models_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("V22_PIPELINE_ALL_DONE " + json.dumps({"sel": sel_eval["overall"], "conf": conf_eval["overall"],
                                               "cs": cs_verify, "total_wall_s": report["total_wall_s"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
