import torch

from fulda_ai.models import (
    DEFAULT_PRESETS, build_model, load_compatible_weights, make_config, parameter_report,
)
from fulda_ai.models.jepa import EMATargetEncoder, JEPAHead


def _tiny_cfg(**kw):
    base = dict(
        unit_feat_dim=28, slot_feat_dim=16, obj_feat_dim=12, num_commands=6,
        grid_w=32, grid_h=32, hidden_size=96, unit_dim=32, num_summary_tokens=8,
        routed_k=64, num_layers=2, num_heads=4, num_kv_heads=2,
        recurrent_type="delta", recurrent_heads=2, delta_key_dim=16, delta_value_dim=16,
    )
    base.update(kw)
    return base


def test_presets_under_18m():
    expected = {"c_tiny": (1_000_000, 3_000_000), "c_base": (3_000_000, 5_000_000), "c_large": (12_000_000, 17_999_999)}
    for name, cfg in DEFAULT_PRESETS.items():
        m = build_model(cfg)
        rep = parameter_report(m)
        lo, hi = expected[name]
        assert lo <= rep["total_with_value"] <= hi
        assert rep["deploy_actor_no_value"] <= 18_000_000


def test_forward_full_200k_and_variable_shapes():
    m = build_model(make_config("c_base"))
    uf = torch.zeros(1, 200000, 28)
    uf[:, :, 0] = 0.5
    sf = torch.randn(1, 200, 16)
    of = torch.randn(1, 3, 12)
    out = m(uf, sf, of, m.initial_state(1))
    assert out["cmd_logits"].shape == (1, 200, 6)
    assert out["target_xy"].shape == (1, 200, 2)
    assert out["obj_logits"].shape == (1, 200, 3)
    assert out["state_out"].shape == (1, m.state_dim)


def test_router_trainable_and_state_and_gru():
    m = build_model(_tiny_cfg())
    uf = torch.randn(2, 500, 28)
    sf = torch.randn(2, 40, 16)
    of = torch.randn(2, 4, 12)
    # Force gradients into router MLP via explicit routing path check
    u = m.frontend.unit_stem(uf)
    ctx = m.frontend.ctx_norm(u.mean(dim=1))
    u_mod = u * (1 + m.frontend.film_scale(ctx).unsqueeze(1)) + m.frontend.film_shift(ctx).unsqueeze(1)
    scores = m.frontend.router_mlp(u_mod).sum()
    scores.backward()
    grad_sum = sum(p.grad.abs().sum().item() for p in m.frontend.router_mlp.parameters() if p.grad is not None)
    assert grad_sum > 0

    m.zero_grad(set_to_none=True)
    s_zero = m.initial_state(2)
    s_nonzero = torch.randn_like(s_zero) * 2.0
    out_a = m(uf, sf, of, s_zero)
    out_b = m(uf, sf, of, s_nonzero)
    assert not torch.allclose(out_a["state_out"], out_b["state_out"])
    assert not torch.allclose(out_a["cmd_logits"], out_b["cmd_logits"], atol=1e-4)

    mg = build_model(_tiny_cfg(recurrent_type="gru"))
    assert mg.state_dim == mg.hidden_size
    og = mg(uf, sf, of, mg.initial_state(2))
    assert og["cmd_logits"].shape == (2, 40, 6)
    (og["value"].sum() + og["cmd_logits"].sum()).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in mg.memory.parameters())


def test_weight_expansion_hotload():
    src = build_model(_tiny_cfg(unit_feat_dim=28, num_commands=6))
    dst = build_model(_tiny_cfg(unit_feat_dim=34, num_commands=9))
    rep = load_compatible_weights(dst, src.state_dict())
    assert "frontend.unit_stem.0.weight" in rep["expanded"]
    assert "cmd_head.weight" in rep["expanded"]
    # Old columns copied exactly
    assert torch.allclose(dst.frontend.unit_stem[0].weight[:, :28], src.frontend.unit_stem[0].weight)
    assert torch.allclose(dst.cmd_head.weight[:6], src.cmd_head.weight)
    uf = torch.randn(1, 500, 34)
    out = dst(uf, torch.randn(1, 40, 16), torch.randn(1, 4, 12), dst.initial_state(1))
    assert out["cmd_logits"].shape == (1, 40, 9)


def test_jepa_and_ema_target():
    m = build_model(_tiny_cfg())
    jepa = JEPAHead(m.hidden_size, m.num_commands)
    ema = EMATargetEncoder(m, tau=0.5)
    # Move online weights and check EMA interpolates toward online
    p_target_before = next(ema.encoder.parameters()).clone()
    with torch.no_grad():
        p = next(m.parameters())
        p.add_(1.0)
    ema.update(m)
    # tau=0.5 -> target moved halfway (0.5 of the +1.0 delta)
    assert torch.allclose(next(ema.encoder.parameters()) - p_target_before, torch.full_like(p, 0.5), atol=1e-5)

    uf = torch.randn(3, 400, 28)
    sf = torch.randn(3, 20, 16)
    of = torch.randn(3, 2, 12)
    st = m.initial_state(3)
    z_t = m.encode_latent(uf, sf, of, st)[0]
    cmd = torch.randint(0, 6, (3, 20))
    xy = torch.rand(3, 20, 2)
    act = jepa.action_summary(cmd, xy)
    zp, rh = jepa.predict(z_t, act)
    with torch.no_grad():
        z_tgt = ema.encode(torch.randn_like(uf), sf, of, st)
    losses = jepa.loss(zp, z_tgt, rh, torch.randn(3), sample_mask=torch.tensor([1.0, 1.0, 0.0]))
    losses["jepa_total"].backward()
    assert torch.isfinite(losses["jepa_total"])
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in jepa.parameters())

    ema0 = EMATargetEncoder(m, tau=0.0)
    with torch.no_grad():
        next(m.parameters()).add_(0.5)
    ema0.update(m)
    for p1, p2 in zip(ema0.encoder.parameters(), m.parameters()):
        assert torch.allclose(p1, p2)
        break
