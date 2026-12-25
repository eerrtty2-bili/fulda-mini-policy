from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import CrossAttnLayer, DeltaNetMemory, GRUMemory, RMSNorm, SwiGLU, default_intermediate, MHA, SelfAttnLayer
from .routing import FullStreamFrontEnd

BUDGET_OUTPUT_NAMES = [
    "apply_logits", "src_logits", "dst_logits", "scope_logits",
    "duty_logits", "order_logits", "src_off", "dst_off", "value", "state_out",
]


class CtxBlock(nn.Module):
    """Context self-attn -> cross-attn to routed units -> cross-attn to global summary -> SwiGLU FFN."""

    def __init__(self, dim: int, nh: int, nkv: int, inter: int):
        super().__init__()
        self.self_attn = SelfAttnLayer(dim, nh, nkv, inter)
        self.routed_cross = CrossAttnLayer(dim, nh, nkv, inter)
        self.global_cross = CrossAttnLayer(dim, nh, nkv, inter)

    def forward(self, x: torch.Tensor, routed: torch.Tensor, glob: torch.Tensor) -> torch.Tensor:
        x = self.self_attn(x)
        x = self.routed_cross(x, routed)
        return self.global_cross(x, glob)


class BudgetCommandModel(nn.Module):
    """v2.1 budgeted commander: full 200k unit input -> self-selected read -> K command slots.

    Finest addressing = single soldier (via scope radius=0 and precise src point), but at most K
    command records per decision step. Pointer over neutral terrain candidate grid points.

    Inputs match C#: unit_feats [B,N,40], slot_feats [B,64,36] (context sectors), obj_feats [B,256,16] (terrain cands), state [B,S]
    """

    def __init__(self, config: dict[str, Any]):
        super().__init__()
        self.config = dict(config)
        self.unit_feat_dim = int(config.get("unit_feat_dim", 40))
        self.ctx_feat_dim = int(config.get("slot_feat_dim", 36))
        self.cand_feat_dim = int(config.get("obj_feat_dim", 16))
        self.cand_count = int(config.get("cand_count", 256))
        self.command_budget = int(config.get("command_budget", 24))
        self.hidden_size = int(config.get("hidden_size", 192))
        unit_dim = int(config.get("unit_dim", 64))
        n_sum = int(config.get("num_summary_tokens", 16))
        self.routed_k = int(config.get("routed_k", 512))
        num_layers = int(config.get("num_layers", 3))
        nh = int(config.get("num_heads", 6))
        nkv = int(config.get("num_kv_heads", 2))
        inter = int(config.get("intermediate_size", 0) or default_intermediate(self.hidden_size))

        self.frontend = FullStreamFrontEnd(self.unit_feat_dim, unit_dim, self.hidden_size, n_sum, self.routed_k)
        self.ctx_proj = nn.Sequential(nn.Linear(self.ctx_feat_dim, self.hidden_size), nn.SiLU(), nn.Linear(self.hidden_size, self.hidden_size))
        self.ctx_coord_proj = nn.Linear(2, self.hidden_size)
        self.ctx_id = nn.Parameter(torch.randn(1, 128, self.hidden_size) * 0.02)
        self.cand_proj = nn.Sequential(nn.Linear(self.cand_feat_dim, self.hidden_size), nn.SiLU(), nn.Linear(self.hidden_size, self.hidden_size))
        self.cand_coord_proj = nn.Linear(2, self.hidden_size)

        self.blocks = nn.ModuleList([CtxBlock(self.hidden_size, nh, nkv, inter) for _ in range(num_layers)])
        self.recurrent_type = str(config.get("recurrent_type", "delta"))
        if self.recurrent_type == "delta":
            self.memory = DeltaNetMemory(self.hidden_size, int(config.get("recurrent_heads", 2)),
                                         int(config.get("delta_key_dim", 32)), int(config.get("delta_value_dim", 32)))
        else:
            self.memory = GRUMemory(self.hidden_size)
        self.state_dim = self.memory.state_dim
        self.mem_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.ctx_norm = RMSNorm(self.hidden_size)

        # K parallel command queries
        self.cmd_queries = nn.Parameter(torch.randn(1, self.command_budget, self.hidden_size) * 0.05)
        self.budget_cross = CrossAttnLayer(self.hidden_size, nh, nkv, inter)
        self.cand_kv_norm = RMSNorm(self.hidden_size)

        self.apply_head = nn.Linear(self.hidden_size, 1)
        self.src_q = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.dst_q = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.scope_head = nn.Linear(self.hidden_size, 4)
        self.duty_head = nn.Linear(self.hidden_size, 6)
        self.num_orders = int(config.get("num_orders", 5))
        self.order_head = nn.Linear(self.hidden_size, self.num_orders)
        self.src_off_head = nn.Linear(self.hidden_size, 2)
        self.dst_off_head = nn.Linear(self.hidden_size, 2)
        self.value_head = nn.Linear(self.hidden_size, 1)

    def initial_state(self, batch_size: int, device: torch.device | str | None = None) -> torch.Tensor:
        return torch.zeros(batch_size, self.state_dim, device=device or next(self.parameters()).device)

    def forward(self, unit_feats: torch.Tensor, slot_feats: torch.Tensor, obj_feats: torch.Tensor, state: torch.Tensor) -> dict[str, torch.Tensor]:
        summary_tokens, routed_tokens, _, _ = self.frontend(unit_feats)
        b = slot_feats.shape[0]
        ctx = self.ctx_proj(slot_feats) + self.ctx_coord_proj(slot_feats[:, :, 0:2] * 4.0) + self.ctx_id[:, :slot_feats.shape[1], :]
        for blk in self.blocks:
            ctx = blk(ctx, routed_tokens, summary_tokens)
        mem_out, state_out = self.memory(ctx.mean(dim=1), state)
        ctx = self.ctx_norm(ctx + self.mem_proj(mem_out).unsqueeze(1))

        cand_t = self.cand_kv_norm(self.cand_proj(obj_feats) + self.cand_coord_proj(obj_feats[:, :, 0:2] * 4.0))
        kq = self.cmd_queries.expand(b, -1, -1)
        k = self.budget_cross(kq, ctx)
        k = k + ctx.mean(dim=1, keepdim=True)

        scale = 1.0 / math.sqrt(self.hidden_size)
        apply_logits = self.apply_head(k).squeeze(-1)
        src_logits = (self.src_q(k) @ cand_t.transpose(1, 2)) * scale
        dst_logits = (self.dst_q(k) @ cand_t.transpose(1, 2)) * scale
        return {
            "apply_logits": apply_logits,
            "src_logits": src_logits,
            "dst_logits": dst_logits,
            "scope_logits": self.scope_head(k),
            "duty_logits": self.duty_head(k),
            "order_logits": self.order_head(k),
            "src_off": torch.tanh(self.src_off_head(k)),
            "dst_off": torch.tanh(self.dst_off_head(k)),
            "value": self.value_head(ctx.mean(dim=1)),
            "z": ctx.mean(dim=1),
            "state_out": state_out,
        }


class BudgetOnnxWrapper(nn.Module):
    def __init__(self, model: BudgetCommandModel):
        super().__init__()
        self.model = model

    def forward(self, unit_feats: torch.Tensor, slot_feats: torch.Tensor, obj_feats: torch.Tensor, state: torch.Tensor):
        out = self.model(unit_feats, slot_feats, obj_feats, state)
        return tuple(out[k] for k in BUDGET_OUTPUT_NAMES)


def decode_budget_outputs(out: dict[str, np.ndarray], cand_xy_norm: np.ndarray,
                          half_norm: tuple[float, float], scope_radii: list[float] | np.ndarray,
                          threshold: float = 0.5) -> np.ndarray:
    """Decode raw numpy outputs into K x 8 float32 records for ONE environment.

    Identical math to C# OnnxSlotPolicy.ActBudget (km units in output records).
    """
    K = out["apply_logits"].shape[1] if out["apply_logits"].ndim == 2 else out["apply_logits"].shape[0]
    ap = out["apply_logits"].reshape(K)
    sc = out["src_logits"].reshape(K, -1)
    dc = out["dst_logits"].reshape(K, -1)
    sco = out["scope_logits"].reshape(K, 4)
    du = out["duty_logits"].reshape(K, 6)
    od = out["order_logits"].reshape(K, -1)
    so = out["src_off"].reshape(K, 2)
    do = out["dst_off"].reshape(K, 2)

    cxy = cand_xy_norm[:, 0:2]
    src_idx = sc.argmax(axis=-1)
    dst_idx = dc.argmax(axis=-1)
    hw_km, hh_km = half_norm[0] * 200.0, half_norm[1] * 200.0
    recs = np.zeros((K, 8), dtype=np.float32)
    prob = 1.0 / (1.0 + np.exp(-ap))
    recs[:, 0] = np.where(prob >= threshold, 1.0, 0.0)
    recs[:, 1] = cxy[src_idx, 0] * 200.0 + so[:, 0] * hw_km
    recs[:, 2] = cxy[src_idx, 1] * 200.0 + so[:, 1] * hh_km
    recs[:, 3] = np.asarray(scope_radii, dtype=np.float32)[sco.argmax(axis=-1)]
    recs[:, 4] = du.argmax(axis=-1)
    recs[:, 5] = od.argmax(axis=-1)
    recs[:, 6] = cxy[dst_idx, 0] * 200.0 + do[:, 0] * hw_km
    recs[:, 7] = cxy[dst_idx, 1] * 200.0 + do[:, 1] * hh_km
    return recs


def parameter_report_budget(model: BudgetCommandModel) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    val_p = sum(p.numel() for n, p in model.named_parameters() if n.startswith("value_head"))
    return {"total_with_value": total, "deploy_actor_no_value": total - val_p, "value_head_params": val_p}
