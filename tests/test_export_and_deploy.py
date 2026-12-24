from pathlib import Path

import numpy as np
import pytest

from fulda_ai.env import HeadlessProcess, default_env_config
from fulda_ai.export_onnx import export_model
from fulda_ai.models import build_model, make_config
from fulda_ai.train_bc import run_training
from fulda_ai.train_ppo import run_ppo


def test_onnx_export_parity_and_csharp_runtime(tmp_path: Path):
    cfg = make_config("c_tiny")
    model = build_model(cfg)
    onnx_path = tmp_path / "tiny_test.onnx"
    meta = export_model(model, onnx_path, cfg, verify_n_list=(20000, 5000))
    assert (tmp_path / "tiny_test.meta.json").exists()
    for row in meta["export_report"]["parity"]:
        assert row["max_abs_err"] < 5e-3

    # End-to-end inside the C# headless worker (OnnxRuntime for .NET).
    with HeadlessProcess() as env:
        env.reset(default_env_config(maxSeconds=300, decisionSeconds=30))
        info = env.load_onnx(onnx_path, side=0)
        assert info["ok"] and info["stateDim"] == model.state_dim
        from fulda_ai.env import EnvStepCmd
        r = env.step(EnvStepCmd(onnx=(0,), teacher=(1,), steps=30))
        assert r.obs.meta["ticks"] == 30


def test_trainers_dry_run_without_optimizer_step():
    bc_res = run_training({"num_envs": 2, "model": make_config("c_tiny")}, dry_run=True)
    assert bc_res["dry_run"] and bc_res["losses_finite"]
    ppo_res = run_ppo({"model": make_config("c_tiny")}, dry_run=True)
    assert ppo_res["dry_run"]
    assert abs(ppo_res["ppo_loss_values"]["approx_kl"]) < 1e-4
