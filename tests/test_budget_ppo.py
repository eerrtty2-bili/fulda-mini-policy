import numpy as np
import torch

from fulda_ai.budget_ppo import (SCOPE_RADII, BudgetJEPAHead, budget_logp_entropy, jepa_aux_loss, sample_budget_actions)
from fulda_ai.models.budget_policy import BudgetCommandModel
from fulda_ai.budget_train import make_budget_config


def test_budget_ppo_logp_and_jepa_consistency():
    torch.manual_seed(0)
    cfg = make_budget_config(command_budget=8)
    model = BudgetCommandModel(cfg).eval()
    B, C = 3, model.cand_count
    u = torch.zeros(B, 600, model.unit_feat_dim)
    s = torch.zeros(B, 64, model.ctx_feat_dim)
    o = torch.rand(B, C, model.cand_feat_dim)
    o[:, :, 0] = torch.linspace(0.2, 0.8, C)
    o[:, :, 1] = 0.5
    st = model.initial_state(B)
    with torch.no_grad():
        out = model(u, s, o, st)
        act, logp, recs = sample_budget_actions(out, o[:, :, 0:2], deterministic=False)
    logp2, ent = budget_logp_entropy(out, act)
    assert torch.allclose(logp, logp2, atol=1e-5)
    assert torch.isfinite(logp).all() and torch.isfinite(ent).all()
    assert recs.shape == (B, 8, 8) and recs.dtype == np.float32
    assert np.all((recs[..., 0] == 0) | (recs[..., 0] == 1))
    exp_r = np.asarray(SCOPE_RADII, dtype=np.float32)[act["scope"].numpy()]
    assert np.allclose(recs[..., 3], exp_r)

    jepa = BudgetJEPAHead(model.hidden_size)
    act_sum = jepa.action_summary(act, o[:, :, 0:2])
    assert act_sum.shape == (B, 7)
    z_hat, r_hat = jepa(out["z"], act_sum)
    jm = jepa_aux_loss(z_hat, torch.randn_like(z_hat), r_hat, torch.randn(B), torch.ones(B))
    jm["jepa"].backward()
    assert torch.isfinite(jm["jepa"])
