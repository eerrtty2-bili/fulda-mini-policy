from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import (
    CrossAttnLayer, DeltaNetMemory, GRUMemory, RMSNorm, SelfAttnLayer, default_intermediate,
)
from .routing import FullStreamFrontEnd


class HybridBlock(nn.Module):
    """One Route C block: slot self-attn -> cross-attn to routed units -> cross-attn to global/obj context -> FFN."""

    def __init__(self, dim: int, num_heads: int, num_kv_heads: int, intermediate_size: int):
        super().__init__()
        self.self_attn = SelfAttnLayer(dim, num_heads, num_kv_heads, intermediate_size)
        self.routed_cross = CrossAttnLayer(dim, num_heads, num_kv_heads, intermediate_size)
        self.global_cross = CrossAttnLayer(dim, num_heads, num_kv_heads, intermediate_size)

    def forward(self, slot_tokens: torch.Tensor, routed_tokens: torch.Tensor, global_kv: torch.Tensor) -> torch.Tensor:
        x = self.self_attn(slot_tokens)
        x = self.routed_cross(x, routed_tokens)
        return self.global_cross(x, global_kv)


class RouteCPolicy(nn.Module):
    """Scheme C: full-stream input + learned read routing + hybrid attention/recurrent trunk.

    External I/O matches C# OnnxSlotPolicy:
      inputs : unit_feats [B,N,Fu], slot_feats [B,M,Fs], obj_feats [B,O,Fo], state [B,S]
      outputs: cmd_logits [B,M,C], target_xy [B,M,2] (x_km/200, y_km/200), value [B,1], state_out [B,S]
    """

    def __init__(self, config: dict[str, Any]):
        super().__init__()
        self.config = dict(config)
        self.unit_feat_dim = int(config.get("unit_feat_dim", 28))
        self.slot_feat_dim = int(config.get("slot_feat_dim", 16))
        self.obj_feat_dim = int(config.get("obj_feat_dim", 12))
        self.num_commands = int(config.get("num_commands", 6))
        self.grid_w = int(config.get("grid_w", 64))
        self.grid_h = int(config.get("grid_h", 64))
        self.hidden_size = int(config.get("hidden_size", 192))
        unit_dim = int(config.get("unit_dim", 64))
        num_summary_tokens = int(config.get("num_summary_tokens", 16))
        routed_k = int(config.get("routed_k", 512))
        num_layers = int(config.get("num_layers", 3))
        num_heads = int(config.get("num_heads", 6))
        num_kv_heads = int(config.get("num_kv_heads", 2))
        inter = int(config.get("intermediate_size", 0) or default_intermediate(self.hidden_size))

        self.frontend = FullStreamFrontEnd(
            self.unit_feat_dim, unit_dim, self.hidden_size, num_summary_tokens, routed_k
        )
        self.slot_proj = nn.Sequential(nn.Linear(self.slot_feat_dim, self.hidden_size))
        self.slot_identity = nn.Parameter(torch.randn(1, int(config.get('max_slots', 256)), self.hidden_size) * 0.05)
        self.slot_in_norm = RMSNorm(self.hidden_size)
        self.obj_proj = nn.Sequential(nn.Linear(self.obj_feat_dim, self.hidden_size), nn.SiLU(),
                                      nn.Linear(self.hidden_size, self.hidden_size))
        self.obj_rel_proj = nn.Sequential(nn.Linear(2, self.hidden_size), nn.SiLU(), nn.Linear(self.hidden_size, self.hidden_size))
        self.blocks = nn.ModuleList([
            HybridBlock(self.hidden_size, num_heads, num_kv_heads, inter) for _ in range(num_layers)
        ])

        self.recurrent_type = str(config.get("recurrent_type", "delta"))
        if self.recurrent_type == "delta":
            self.memory = DeltaNetMemory(
                self.hidden_size,
                num_heads=int(config.get("recurrent_heads", 2)),
                key_dim=int(config.get("delta_key_dim", 32)),
                value_dim=int(config.get("delta_value_dim", 32)),
            )
        elif self.recurrent_type == "gru":
            self.memory = GRUMemory(self.hidden_size)
        else:
            raise ValueError(f"未知 recurrent_type: {self.recurrent_type}")
        self.state_dim = self.memory.state_dim
        self.mem_to_slots = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.final_norm = RMSNorm(self.hidden_size)
        self.z_pool_norm = RMSNorm(self.hidden_size)

        # Per-slot heads share weights across all slots (parameter count independent of M).
        self.cmd_head = nn.Linear(self.hidden_size, self.num_commands)
        self.obj_query = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.target_head = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size // 2), nn.SiLU(), nn.Linear(self.hidden_size // 2, 2)
        )
        self.value_head = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size // 2), nn.SiLU(), nn.Linear(self.hidden_size // 2, 1)
        )
        self._init_weights()
        nn.init.xavier_uniform_(self.slot_proj[0].weight)
        nn.init.xavier_uniform_(self.target_head[0].weight)
        nn.init.xavier_uniform_(self.target_head[2].weight, gain=1.5)
        nn.init.xavier_uniform_(self.obj_rel_proj[0].weight)
        nn.init.normal_(self.obj_rel_proj[2].weight, std=0.02)

    def _init_weights(self):
        for name, p in self.named_parameters():
            if "pool_w" in name or "identity" in name or "norm.weight" in name or "film_" in name:
                continue
            if p.ndim >= 2:
                nn.init.normal_(p, mean=0.0, std=0.02)

    def initial_state(self, batch_size: int, device: torch.device | str | None = None) -> torch.Tensor:
        return torch.zeros(batch_size, self.state_dim, device=device or next(self.parameters()).device)

    def encode_latent(self, unit_feats: torch.Tensor, slot_feats: torch.Tensor, obj_feats: torch.Tensor,
                      state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        summary_tokens, routed_tokens, _, _ = self.frontend(unit_feats)
        b, m, _ = slot_feats.shape
        slot_id = self.slot_identity[:, :m, :]
        slot_pos = slot_feats[:, :, 0:2]
        obj_pos = obj_feats[:, :, 0:2]
        rel = obj_pos.unsqueeze(1) - slot_pos.unsqueeze(2)  # [B, M, O, 2] in normalized map units
        rel_feat = self.obj_rel_proj(rel * 10.0).mean(dim=2)  # scale *10 for ~km resolution
        slot_base = self.slot_in_norm(self.slot_proj(slot_feats) + slot_id)
        slots = slot_base + rel_feat
        obj_tokens = self.obj_proj(obj_feats)
        global_kv = torch.cat([summary_tokens, obj_tokens], dim=1)
        for blk in self.blocks:
            slots = blk(slots, routed_tokens, global_kv)

        # Recurrent temporal state update once per decision step.
        pooled = slots.mean(dim=1)
        mem_out, state_out = self.memory(pooled, state)
        slots = slots + self.mem_to_slots(mem_out).unsqueeze(1)
        slots = self.final_norm(slots + slot_base)
        z = self.z_pool_norm(slots.mean(dim=1))
        return z, slots, state_out

    def _extend_slot_id(self, m: int) -> torch.Tensor:
        # For slot counts beyond pre-allocated identity table (e.g. company-level experiments), tile cyclically.
        reps = math.ceil(m / self.slot_identity.shape[1])
        return self.slot_identity.repeat(1, reps, 1)[:, :m, :]

    def heads(self, slots: torch.Tensor, obj_feats: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cmd_logits = self.cmd_head(slots)
        if obj_feats is not None:
            base_xy = obj_feats[:, :, 0:2].mean(dim=1).unsqueeze(1)
            target_xy = base_xy + 0.25 * self.target_head(slots)
        else:
            target_xy = 0.5 + 0.25 * self.target_head(slots)
        value = self.value_head(slots.mean(dim=1))
        obj_logits = None
        return cmd_logits, target_xy, value

    def pointer_logits(self, slots: torch.Tensor, obj_feats: torch.Tensor) -> torch.Tensor:
        import math as _m
        obj_t = self.obj_proj(obj_feats)
        return (self.obj_query(slots) @ obj_t.transpose(1, 2)) / _m.sqrt(self.hidden_size)

    def forward(self, unit_feats: torch.Tensor, slot_feats: torch.Tensor, obj_feats: torch.Tensor,
                state: torch.Tensor) -> dict[str, torch.Tensor]:
        _, slots, state_out = self.encode_latent(unit_feats, slot_feats, obj_feats, state)
        cmd_logits, target_xy, value = self.heads(slots, obj_feats)
        return {
            "cmd_logits": cmd_logits,
            "target_xy": target_xy,
            "obj_logits": self.pointer_logits(slots, obj_feats),
            "value": value,
            "state_out": state_out,
        }


class OnnxExportWrapper(nn.Module):
    """Tuple-returning wrapper so exported tensor names/order match C# OnnxSlotPolicy exactly."""

    def __init__(self, model: RouteCPolicy):
        super().__init__()
        self.model = model

    def forward(self, unit_feats: torch.Tensor, slot_feats: torch.Tensor, obj_feats: torch.Tensor,
                state: torch.Tensor):
        out = self.model(unit_feats, slot_feats, obj_feats, state)
        return out["cmd_logits"], out["target_xy"], out["obj_logits"], out["value"], out["state_out"]
