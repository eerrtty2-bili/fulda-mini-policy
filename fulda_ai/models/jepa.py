from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F


class JEPAHead(nn.Module):
    """Lightweight JEPA auxiliary head (moderate inclusion, ~lambda=0.1 in loss).

    Given current latent z_t and an action summary (mean cmd embedding + mean target offset),
    predicts next latent z_{t+1} and next-step reward. Training-only: never exported into policy ONNX.
    """

    def __init__(self, hidden_size: int, num_commands: int = 6, action_xy_dim: int = 2):
        super().__init__()
        self.hidden_size = hidden_size
        self.cmd_emb = nn.Embedding(num_commands, hidden_size // 2)
        self.xy_proj = nn.Linear(action_xy_dim, hidden_size // 2)
        self.action_proj = nn.Sequential(
            nn.Linear(hidden_size, hidden_size), nn.SiLU(), nn.Linear(hidden_size, hidden_size)
        )
        self.predictor = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size * 2), nn.SiLU(),
            nn.Linear(hidden_size * 2, hidden_size), nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.pred_norm = nn.LayerNorm(hidden_size)
        self.reward_head = nn.Linear(hidden_size, 1)

    def action_summary(self, cmd_actions: torch.Tensor, target_xy_norm: torch.Tensor) -> torch.Tensor:
        # cmd_actions [B, M], target_xy_norm [B, M, 2]
        ce = self.cmd_emb(cmd_actions.long()).mean(dim=1)
        xy = self.xy_proj(target_xy_norm.float()).mean(dim=1)
        return self.action_proj(torch.cat([ce, xy], dim=-1))

    def predict(self, z_t: torch.Tensor, act_emb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.predictor(torch.cat([z_t, act_emb], dim=-1)) + z_t
        z_next_hat = self.pred_norm(h)
        r_hat = self.reward_head(z_next_hat).squeeze(-1)
        return z_next_hat, r_hat

    def loss(self, z_next_hat: torch.Tensor, z_target: torch.Tensor, r_hat: torch.Tensor, r_target: torch.Tensor,
             variance_weight: float = 0.05, sample_mask: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        tgt = z_target.detach()
        pred_ln = F.layer_norm(z_next_hat, (self.hidden_size,))
        tgt_ln = F.layer_norm(tgt, (self.hidden_size,))
        w = torch.ones(z_next_hat.shape[0], device=z_next_hat.device) if sample_mask is None else sample_mask.float()
        wsum = w.sum().clamp_min(1e-6)
        latent_mse = ((pred_ln - tgt_ln).pow(2).mean(dim=-1) * w).sum() / wsum
        var_floor = F.relu(0.5 - z_next_hat.std(dim=0)).mean()
        reward_mse = ((r_hat - r_target.float()).pow(2) * w).sum() / wsum
        total = latent_mse + variance_weight * var_floor + 0.1 * reward_mse
        return {"jepa_total": total, "jepa_latent_mse": latent_mse.detach(), "jepa_var_floor": var_floor.detach(),
                "jepa_reward_mse": reward_mse.detach()}


class EMATargetEncoder(nn.Module):
    """Momentum copy of RouteCPolicy encoder for stable JEPA targets (training-only)."""

    def __init__(self, model: nn.Module, tau: float = 0.996):
        super().__init__()
        self.tau = float(tau)
        self.encoder = copy.deepcopy(model)
        for p in self.encoder.parameters():
            p.requires_grad_(False)
        self.encoder.eval()

    @torch.no_grad()
    def update(self, online_model: nn.Module) -> None:
        tau = self.tau
        src = dict(online_model.state_dict())
        for k, p in self.encoder.state_dict().items():
            if k in src:
                if p.dtype.is_floating_point:
                    p.mul_(tau).add_(src[k], alpha=1.0 - tau)
                else:
                    p.copy_(src[k])

    @torch.no_grad()
    def encode(self, unit_feats: torch.Tensor, slot_feats: torch.Tensor, obj_feats: torch.Tensor,
               state: torch.Tensor) -> torch.Tensor:
        self.encoder.eval()
        z, _, _ = self.encoder.encode_latent(unit_feats, slot_feats, obj_feats, state)
        return z
