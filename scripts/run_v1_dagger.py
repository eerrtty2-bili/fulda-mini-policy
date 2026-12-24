"""End-to-end v1 pipeline: clean held-out val -> DAgger training -> fresh-seed confirmation -> ONNX/INT8 -> C# check -> promo images."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_bc_ab import judge_usable  # noqa: E402
from fulda_ai.closed_loop_eval import evaluate_model_closed_loop  # noqa: E402
from fulda_ai.env import EnvStepCmd, HeadlessProcess, VecHeadlessEnv, default_env_config  # noqa: E402
from fulda_ai.export_onnx import export_model  # noqa: E402
from fulda_ai.models import build_model, load_compatible_weights, parameter_report  # noqa: E402
from fulda_ai.train_bc import bc_accuracy_metrics  # noqa: E402
from fulda_ai.train_dagger import FRONTLINE_ENV, run_dagger  # noqa: E402


def build_clean_val(val_path: Path, num_envs: int = 8) -> None:
    if val_path.exists():
        return
    val_path.parent.mkdir(parents=True, exist_ok=True)
    vu, vs, vo, vt = [], [], [], []
    with VecHeadlessEnv(num_envs) as venv:
        cfgs, sides = [], []
        for i in range(num_envs):
            ls = i % 2
            sides.append(ls)
            ts = [0, 0]
            ts[ls] = i % 3
            ts[1 - ls] = (i // 2) % 3
            c = default_env_config(seed=910000 + i, teacherStyles=ts)
            c.update(FRONTLINE_ENV)
            c["seed"] = 910000 + i
            cfgs.append(c)
        obs = venv.reset(cfgs)
        for _r in range(8):
            for i, ob in enumerate(obs):
                ls = sides[i]
                vu.append(ob.unit_feat.astype(np.float16))
                vs.append(ob.slots_for_side(ls).copy())
                vo.append(ob.obj_feat.copy())
                vt.append(ob.teacher_for_side(ls).copy())
            cmds = []
            for i, ob in enumerate(obs):
                ls = sides[i]
                tc = ob.teacher_for_side(ls).copy()
                tc[:, 3] = np.where(tc[:, 0] == 5, 1, 0)
                cmds.append(EnvStepCmd(external={ls: tc}, steps=60))
            obs = [r.obs for r in venv.step(cmds)]
    np.savez(val_path, u=np.stack(vu), s=np.stack(vs), o=np.stack(vo), t=np.stack(vt))
    z = np.load(val_path)
    t = z["t"][..., 0].astype(int)
    print("clean val built:", val_path, "label cmd bincount=", np.bincount(t.ravel(), minlength=6).tolist(), flush=True)


def eval_val(model, val_path: Path, device) -> dict:
    z = np.load(val_path)
    u_a, s_a, o_a, t_a = z["u"], z["s"], z["o"], z["t"]
    model.eval()
    accs = []
    with torch.no_grad():
        for st0 in range(0, u_a.shape[0], 12):
            accs.append(bc_accuracy_metrics(
                model, torch.from_numpy(u_a[st0:st0+12].astype(np.float32)).to(device),
                torch.from_numpy(s_a[st0:st0+12]).to(device),
                torch.from_numpy(o_a[st0:st0+12]).to(device),
                torch.from_numpy(t_a[st0:st0+12]).to(device),
            ))
    return {k: round(sum(a[k] for a in accs) / len(accs), 4) for k in accs[0]}


def main() -> None:
    t_all_start = time.time()
    val_path = ROOT / "runs" / "dagger_val_clean.npz"
    build_clean_val(val_path)

    init_ckpt = str(ROOT / "runs" / "ab_frontline_geo" / "exp_A_jepa_0.1" / "ckpt_last.pt")
    dagger_out = ROOT / "runs" / "dagger_v1_clean"
    cfg = {
        "init_checkpoint": init_ckpt,
        "out_dir": str(dagger_out),
        "val_cache": str(val_path),
        "seed": 2026,
        "num_envs": 12,
        "minibatch_size": 12,
        "grad_per_block": 3,
        "window_frames": 240,
        "max_blocks": 160,
        "eval_every_blocks": 20,
        "lr": 2.5e-4,
        "beta_start": 0.45,
        "beta_end": 0.1,
        "w_target": 0.25,
        "keep_weight": 1.0,
    }
    dagger_res = run_dagger(cfg, smoke=False)
    print("DAgger training finished:", json.dumps({k: dagger_res[k] for k in ("blocks", "updates", "wall_s", "best_ckpt", "best_usable_on_selection")}, ensure_ascii=False), flush=True)

    best_ckpt = dagger_res["best_ckpt"]
    ck = torch.load(best_ckpt, map_location="cpu", weights_only=False)
    model = build_model(ck["model_config"])
    load_compatible_weights(model, ck["model_state"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    # Fresh confirmation seeds (never used for training or best-checkpoint selection)
    confirm_closed = evaluate_model_closed_loop(
        model, opponents=("script:0", "script:1", "script:2"),
        games_per_opponent=8, num_envs=8, max_seconds=3600, decision_seconds=60,
        seed_base=880000, temperature=0.1, device=device,
    )
    confirm_val = eval_val(model, val_path, device)
    confirm_usable = judge_usable(confirm_val, confirm_closed)

    models_dir = ROOT / "models_v1"
    models_dir.mkdir(exist_ok=True)
    onnx_path = models_dir / "fulda_bot_v1.onnx"
    export_model(model.cpu().eval(), onnx_path, ck["model_config"], source=f"v1 DAgger best: {best_ckpt}", int8=True)
    # reload onnx-backed model back not needed for verify; check C# ORT on trained model
    cs_verify = {}
    with HeadlessProcess() as env:
        env.reset(default_env_config(mode="free", symmetricFrontline=True, maxSeconds=900, decisionSeconds=60))
        info = env.load_onnx(onnx_path, side=0)
        r = None
        for _ in range(4):
            r = env.step(EnvStepCmd(onnx=(0,), teacher=(1,), steps=60))
        cs_verify = {"load_info": info, "ticks_after_4_steps": r.obs.meta["ticks"], "ok": True}

    report_final = {
        "best_ckpt": best_ckpt,
        "parameter_report": parameter_report(build_model(ck["model_config"])),
        "selection_usable_on_selection": dagger_res["best_usable_on_selection"],
        "selection_best_info": dagger_res["best_info"],
        "confirmation_val": confirm_val,
        "confirmation_closed_overall": confirm_closed["overall"],
        "confirmation_closed_per_opponent": confirm_closed["per_opponent"],
        "confirmation_usable_judgement": confirm_usable,
        "exported_onnx": str(onnx_path),
        "exported_int8_onnx": str(onnx_path).replace(".onnx", ".int8.onnx"),
        "onnx_size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 3),
        "csharp_onnx_verify": cs_verify,
        "dagger_train_wall_s": dagger_res["wall_s"],
        "v1_total_wall_s": round(time.time() - t_all_start, 1),
    }
    out_report_dir = ROOT / "runs" / "v1_usable_geo"
    out_report_dir.mkdir(parents=True, exist_ok=True)
    (out_report_dir / "report.json").write_text(
        json.dumps({"jepa_weight": 0.1, "final": report_final, "dagger": dagger_res}, ensure_ascii=False, indent=2), encoding="utf-8")
    (models_dir / "closed_loop_confirmation.json").write_text(json.dumps(confirm_closed, ensure_ascii=False, indent=2), encoding="utf-8")

    # Generate promo images (A/B curve + scorecard poster)
    subprocess.run([sys.executable, "scripts/make_promo_materials.py"], cwd=ROOT, check=True)

    print(json.dumps({"v1_done": True, "final": report_final}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
