from pathlib import Path

import torch

from fulda_ai.budget_train import export_budget_onnx, make_budget_config, run_budget_bc
from fulda_ai.env import EnvStepCmd, HeadlessProcess, default_env_config


def test_budget_onnx_export_and_csharp_runtime(tmp_path: Path):
    mc = make_budget_config(hidden_size=96, unit_dim=32, num_heads=4, num_kv_heads=2, num_layers=2, routed_k=64, command_budget=16)
    from fulda_ai.models.budget_policy import BudgetCommandModel
    m = BudgetCommandModel(mc)
    ck_p = tmp_path / "tiny_budget.pt"
    torch.save({"model_config": mc, "model_state": m.state_dict()}, ck_p)
    meta = export_budget_onnx(ck_p, tmp_path / "tiny_budget.onnx", int8=False)
    assert meta["export_report"]["max_abs_err"] < 1e-3

    with HeadlessProcess() as env:
        env.reset(default_env_config(cmdBudget=16))
        info = env.load_onnx(tmp_path / "tiny_budget.onnx", side=0)
        assert info["ok"] and info["budgetK"] == 16
        r = env.step(EnvStepCmd(onnx=(0,), teacher=(1,), steps=120))
        assert r.obs.meta["ticks"] == 120
        assert all(int(x) <= 16 for x in r.info["ordersExecuted"])


def test_budget_bc_smoke_no_prefetch_hang(tmp_path: Path):
    mc = make_budget_config(command_budget=16)
    res = run_budget_bc({
        "model": mc, "num_envs": 4, "minibatch_size": 4,
        "out_dir": str(tmp_path / "bc_smoke"), "val_cache": str(tmp_path / "val.npz"),
    }, smoke=True)
    assert res["done"] and res["updates"] == 6
