from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# Components follow MiniMind's design (RMSNorm, GQA with QK-Norm, SwiGLU MLP),
# stripped of vocabulary / causal-LM assumptions for structured decision making.


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        xf = x.float()
        norm = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (self.weight * norm).to(dtype)


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    b, heads, slen, head_dim = x.shape
    if n_rep == 1:
        return x
    return x[:, :, :, None, :].expand(b, heads, slen, n_rep, head_dim).reshape(b, heads * n_rep, slen, head_dim)


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


def default_intermediate(dim: int) -> int:
    return max(64, math.ceil(dim * 8 / 3 / 64) * 64)


class MHA(nn.Module):
    """Multi-head / grouped-query attention with QK-norm; non-causal by construction."""

    def __init__(self, dim: int, num_heads: int, num_kv_heads: int):
        super().__init__()
        assert num_heads % num_kv_heads == 0
        self.dim = dim
        self.nh = num_heads
        self.nkv = num_kv_heads
        self.hd = dim // num_heads
        self.n_rep = num_heads // num_kv_heads
        self.q_proj = nn.Linear(dim, self.nh * self.hd, bias=False)
        self.k_proj = nn.Linear(dim, self.nkv * self.hd, bias=False)
        self.v_proj = nn.Linear(dim, self.nkv * self.hd, bias=False)
        self.o_proj = nn.Linear(self.nh * self.hd, dim, bias=False)
        self.q_norm = RMSNorm(self.hd)
        self.k_norm = RMSNorm(self.hd)

    def forward(self, x: torch.Tensor, kv: torch.Tensor | None = None) -> torch.Tensor:
        source = x if kv is None else kv
        b, qlen, _ = x.shape
        klen = source.shape[1]
        q = self.q_norm(self.q_proj(x).view(b, qlen, self.nh, self.hd)).transpose(1, 2)
        k = self.k_norm(self.k_proj(source).view(b, klen, self.nkv, self.hd)).transpose(1, 2)
        v = self.v_proj(source).view(b, klen, self.nkv, self.hd).transpose(1, 2)
        k = repeat_kv(k, self.n_rep)
        v = repeat_kv(v, self.n_rep)
        scores = (q @ k.transpose(-1, -2)) * (1.0 / math.sqrt(self.hd))
        attn = F.softmax(scores, dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(b, qlen, self.nh * self.hd)
        return self.o_proj(out)


class SelfAttnLayer(nn.Module):
    def __init__(self, dim: int, num_heads: int, num_kv_heads: int, intermediate_size: int):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = MHA(dim, num_heads, num_kv_heads)
        self.norm2 = RMSNorm(dim)
        self.mlp = SwiGLU(dim, intermediate_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class CrossAttnLayer(nn.Module):
    def __init__(self, dim: int, num_heads: int, num_kv_heads: int, intermediate_size: int):
        super().__init__()
        self.q_norm = RMSNorm(dim)
        self.kv_norm = RMSNorm(dim)
        self.attn = MHA(dim, num_heads, num_kv_heads)
        self.norm2 = RMSNorm(dim)
        self.mlp = SwiGLU(dim, intermediate_size)

    def forward(self, x: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.q_norm(x), self.kv_norm(kv))
        return x + self.mlp(self.norm2(x))


class DeltaNetMemory(nn.Module):
    """Gated DeltaNet recurrent cell over a flat state vector [B, S] for ONNX-friendly I/O."""

    def __init__(self, dim: int, num_heads: int = 2, key_dim: int = 32, value_dim: int = 32):
        super().__init__()
        self.dim = dim
        self.nh = num_heads
        self.dk = key_dim
        self.dv = value_dim
        self.state_dim = num_heads * value_dim * key_dim
        self.q_proj = nn.Linear(dim, num_heads * key_dim, bias=False)
        self.k_proj = nn.Linear(dim, num_heads * key_dim, bias=False)
        self.v_proj = nn.Linear(dim, num_heads * value_dim, bias=False)
        self.alpha_proj = nn.Linear(dim, num_heads, bias=False)
        self.beta_proj = nn.Linear(dim, num_heads, bias=False)
        self.out_norm = RMSNorm(value_dim)
        self.o_proj = nn.Linear(num_heads * value_dim, dim, bias=False)

    def forward(self, x: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b = x.shape[0]
        s = state.view(b, self.nh, self.dv, self.dk)
        q = F.normalize(self.q_proj(x).view(b, self.nh, self.dk), p=2, dim=-1)
        k = F.normalize(self.k_proj(x).view(b, self.nh, self.dk), p=2, dim=-1)
        v = self.v_proj(x).view(b, self.nh, self.dv)
        alpha = torch.sigmoid(self.alpha_proj(x)).view(b, self.nh, 1, 1)
        beta = torch.sigmoid(self.beta_proj(x)).view(b, self.nh, 1, 1)
        v_pred = (s @ k.unsqueeze(-1)).squeeze(-1)
        delta = (v - v_pred).unsqueeze(-1)
        s_new = alpha * s + beta * (delta @ k.unsqueeze(-2))
        out = (s_new @ q.unsqueeze(-1)).squeeze(-1)
        out = self.o_proj(self.out_norm(out).reshape(b, self.nh * self.dv))
        return out, s_new.reshape(b, self.state_dim)


class GRUMemory(nn.Module):
    """GRU cell over a flat state vector [B, dim] (ONNX-friendly unrolled ops)."""

    def __init__(self, dim: int):
        super().__init__()
        self.state_dim = dim
        self.w_ir = nn.Linear(dim, 3 * dim, bias=True)
        self.w_hr = nn.Linear(dim, 3 * dim, bias=False)

    def forward(self, x: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        gi = self.w_ir(x)
        gh = self.w_hr(state)
        i_r, i_i, i_n = gi.chunk(3, dim=-1)
        h_r, h_i, h_n = gh.chunk(3, dim=-1)
        r = torch.sigmoid(i_r + h_r)
        z = torch.sigmoid(i_i + h_i)
        n = torch.tanh(i_n + r * h_n)
        h_new = (1 - z) * n + z * state
        return h_new, h_new
