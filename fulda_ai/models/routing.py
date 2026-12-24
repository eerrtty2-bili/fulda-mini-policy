from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import RMSNorm


class FullStreamFrontEnd(nn.Module):
    """All N entities are embedded (nothing pre-filtered by hard rules).

    Two read paths let the model decide what to focus on:
      1) Global attention pooling over ALL N units into P summary tokens (+ mean context)
         so aggregate mass/flank shifts can never be invisible.
      2) Context-conditioned learned router selecting Top-K units for fine-grained reading
         (MSA2-style index scoring; selected tokens are gathered and projected).
    """

    def __init__(self, unit_feat_dim: int, unit_dim: int, hidden_size: int, num_summary_tokens: int, routed_k: int):
        super().__init__()
        self.routed_k = routed_k
        self.num_summary_tokens = num_summary_tokens
        self.unit_stem = nn.Sequential(
            nn.Linear(unit_feat_dim, unit_dim), nn.SiLU(),
            nn.Linear(unit_dim, unit_dim), nn.SiLU(),
        )
        self.pool_w = nn.Parameter(torch.randn(unit_dim, num_summary_tokens) * (unit_dim ** -0.5))
        self.pool_logit_scale = nn.Parameter(torch.tensor(2.0))
        self.film_scale = nn.Linear(unit_dim, unit_dim, bias=False)
        self.film_shift = nn.Linear(unit_dim, unit_dim, bias=False)
        nn.init.zeros_(self.film_scale.weight)
        nn.init.zeros_(self.film_shift.weight)
        self.router_mlp = nn.Sequential(
            nn.Linear(unit_dim, unit_dim), nn.SiLU(), nn.Linear(unit_dim, 1),
        )
        self.routed_proj = nn.Linear(unit_dim + unit_feat_dim, hidden_size)
        self.summary_proj = nn.Linear(unit_dim * 2, hidden_size)
        self.ctx_norm = RMSNorm(unit_dim)

    def forward(self, unit_feats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        u = self.unit_stem(unit_feats)                       # [B, N, U]
        ctx = self.ctx_norm(u.mean(dim=1))                   # [B, U]

        pool_scores = torch.matmul(u, self.pool_w) * self.pool_logit_scale
        pool_w = F.softmax(pool_scores, dim=1)               # [B, N, P] softmax over all entities
        pooled = pool_w.transpose(1, 2) @ u                  # [B, P, U]
        mean_vec = ctx.unsqueeze(1).expand(-1, pooled.shape[1], -1)
        summary_tokens = self.summary_proj(torch.cat([pooled, mean_vec], dim=-1))  # [B, P, H]

        u_mod = u * (1.0 + self.film_scale(ctx).unsqueeze(1)) + self.film_shift(ctx).unsqueeze(1)
        read_scores = self.router_mlp(u_mod).squeeze(-1)     # [B, N]
        k = self.routed_k
        _, top_idx = torch.topk(read_scores, k, dim=1)       # [B, K]
        idx_u = top_idx.unsqueeze(-1).expand(-1, -1, u.shape[-1])
        idx_raw = top_idx.unsqueeze(-1).expand(-1, -1, unit_feats.shape[-1])
        u_sel = torch.gather(u, 1, idx_u)
        raw_sel = torch.gather(unit_feats, 1, idx_raw)
        routed_tokens = self.routed_proj(torch.cat([u_sel, raw_sel], dim=-1))       # [B, K, H]
        return summary_tokens, routed_tokens, ctx, read_scores
