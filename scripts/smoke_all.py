"""One-shot non-training smoke check across the whole stack.

What it DOES: compiles/checks runtime files, runs short simulation steps (no weight updates),
tests model forward/backward on random tensors, exports ONNX and verifies C# ORT loading,
and plays one tiny scripted-vs-scripted / untrained-model benchmark match (maxSeconds=300s game time).
What it NEVER does: call train_bc / train_ppo gradient training loops.

Writes runs/smoke_report.json.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fulda_ai.env import VecHeadlessEnv, default_env_config, game_git_commit  # noqa: E402
from fulda_ai.eval_elo import run_round_robin  # noqa: E402
from fulda_ai.export_onnx import export_model  # noqa: E402
from fulda_ai.models import DEFAULT_PRESETS, build_model, make_config, parameter_report  # noqa: E402


def main() -> None:
    report: dict = {"started_unix": int(time.time()), "game_commit": game_git_commit(), "training_started": False}
    results_sub = subprocess.run([sys.executable, "-m", "pytest", "tests", "-q", "--tb=short"], cwd=ROOT,
                                 capture_output=True, text=True)
    report["pytest"] = {"returncode": results_sub.returncode, "tail": results_sub.stdout[-1500:] + results_sub.stderr[-500:]}

    # Parameter table
    report["parameter_presets"] = {}
    for name, cfg in DEFAULT_PRESETS.items():
        m = build_model(cfg)
        report["parameter_presets"][name] = parameter_report(m)

    # ONNX export + INT8 smoke (untrained preset)
    onnx_out = ROOT / "runs" / "smoke_models" / "c_base_smoke.onnx"
    meta = export_model(build_model(make_config("c_base")), onnx_out, make_config("c_base"), int8=True)
    report["onnx_export"] = {"size_mb": meta["export_report"]["onnx_size_mb"],
                             "parity": meta["export_report"]["parity"],
                             "int8_size_mb": meta.get("int8_size_mb"), "int8_ok": meta.get("int8_smoke_ok")}

    # Environment throughput (8 parallel workers, 4 decision rounds, 60 game-sec per decision)
    with VecHeadlessEnv(8) as venv:
        cfgs = [default_env_config(seed=900 + i, maxSeconds=1200, teacherStyles=[i % 3, (i + 1) % 3]) for i in range(8)]
        obs = venv.reset(cfgs)
        t0 = time.time()
        from fulda_ai.env import EnvStepCmd
        for _ in range(4):
            cmds = []
            for o in obs:
                t = o.teacher_for_side(0).copy()
                t[:, 3] = (t[:, 0] == 5).astype("float32")
                cmds.append(EnvStepCmd(external={0: t}, steps=60))
            obs = [r.obs for r in venv.step(cmds)]
        dt = time.time() - t0
        report["env_throughput_8_workers"] = {
            "game_seconds_per_wall_second": round(8 * 4 * 60 / dt, 1),
            "decisions_per_wall_second": round(8 * 4 / dt, 2),
        }

    # Tiny non-training evaluation match (script vs script, 300 game seconds) to prove Elo pipeline runs.
    eval_rep = run_round_robin(
        agents={"balanced": "script:0", "aggressive": "script:1"},
        num_envs=2, rounds=1, max_seconds=300, decision_seconds=60, scenarios=["mass-corridor"],
        out_path=ROOT / "runs" / "eval" / "smoke_match.json",
    )
    report["eval_smoke"] = {"wall_s": eval_rep["wall_s"], "summary": eval_rep["summary"]}

    out_path = ROOT / "runs" / "smoke_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report["overall_ok"] = results_sub.returncode == 0
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("overall_ok", "training_started", "pytest", "onnx_export", "env_throughput_8_workers", "eval_smoke")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
