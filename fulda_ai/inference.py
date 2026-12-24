from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from .models import build_model, load_compatible_weights
from .protocol import NUM_COMMANDS, ObsBatch, cmd_pointer_to_c_env, cmd_xy_to_c_env


def sample_categorical(logits: torch.Tensor, temperature: float = 0.0) -> torch.Tensor:
    if temperature <= 1e-6:
        return logits.argmax(dim=-1)
    probs = torch.softmax(logits.float() / temperature, dim=-1)
    return torch.multinomial(probs.reshape(-1, probs.shape[-1]), 1).reshape(logits.shape[:-1])


class TorchPolicyRunner:
    """Batched GPU/CPU runner over multiple parallel environments (carries per-env recurrent state)."""

    def __init__(self, model, device: str | torch.device | None = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = model.to(self.device).eval()
        self.states: dict[int, torch.Tensor] = {}

    @classmethod
    def from_checkpoint(cls, path: str | Path, device: str | torch.device | None = None) -> "TorchPolicyRunner":
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        model = build_model(ckpt["model_config"])
        load_compatible_weights(model, ckpt["model_state"])
        return cls(model, device)

    def reset_states(self, env_indices: Sequence[int]) -> None:
        for i in env_indices:
            self.states.pop(int(i), None)

    @torch.no_grad()
    def act(self, obs_list: Sequence[ObsBatch], sides: Sequence[int], indices: Sequence[int] | None = None,
            temperature: float = 0.1) -> dict[int, np.ndarray]:
        if indices is None:
            indices = list(range(len(obs_list)))
        u = torch.from_numpy(np.stack([obs_list[i].unit_feat for i in indices])).to(self.device)
        s = torch.from_numpy(np.stack([obs_list[i].slots_for_side(sides[i]) for i in indices])).to(self.device)
        o = torch.from_numpy(np.stack([obs_list[i].obj_feat for i in indices])).to(self.device)
        st = torch.stack([
            self.states[int(i)] if int(i) in self.states and self.states[int(i)].shape[0] == 1
            else self.model.initial_state(1, self.device).squeeze(0)
            for i in indices
        ]).to(self.device)
        out = self.model(u, s, o, st)
        st_new = out["state_out"]
        for j, i in enumerate(indices):
            self.states[int(i)] = st_new[j:j + 1]
        cmd = sample_categorical(out["cmd_logits"], temperature).cpu().numpy()
        op = out["obj_logits"].argmax(dim=-1).cpu().numpy()
        result = {}
        for j, i in enumerate(indices):
            result[int(i)] = cmd_pointer_to_c_env(cmd[j], op[j], obs_list[i].obj_feat)
        return result


class OnnxPolicyRunner:
    """ONNXRuntime policy wrapper matching C# OnnxSlotPolicy behavior."""

    def __init__(self, onnx_path: str | Path, providers: list[str] | None = None):
        import onnxruntime as ort

        self.path = str(onnx_path)
        meta_path = Path(str(self.path).replace(".onnx", ".meta.json"))
        self.meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        if providers is None:
            avail = set(ort.get_available_providers())
            providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in avail]
        self.session = ort.InferenceSession(self.path, providers=providers)
        st_shape = self.session.get_inputs()[3].shape
        self.state_dim = int(st_shape[1]) if isinstance(st_shape[1], int) else int(self.meta.get("state_dim", 0))
        self.states: dict[int, np.ndarray] = {}

    def reset_states(self) -> None:
        self.states.clear()

    def act(self, obs: ObsBatch, side: int, env_index: int = 0, temperature: float = 0.0,
            rng: np.random.Generator | None = None) -> np.ndarray:
        sf = np.ascontiguousarray(obs.slots_for_side(side)[None], dtype=np.float32)
        uf = np.ascontiguousarray(obs.unit_feat[None], dtype=np.float32)
        of = np.ascontiguousarray(obs.obj_feat[None], dtype=np.float32)
        st = self.states.get(env_index, np.zeros((1, self.state_dim), dtype=np.float32))
        cmd_l, target_xy, obj_l, val, st_out = self.session.run(
            ["cmd_logits", "target_xy", "obj_logits", "value", "state_out"],
            {"unit_feats": uf, "slot_feats": sf, "obj_feats": of, "state": st},
        )
        self.states[env_index] = st_out[0:1]
        rng = rng or np.random.default_rng(0)
        row = cmd_l[0]
        if temperature <= 1e-6:
            cmd = np.argmax(row, axis=-1)
        else:
            x = row / temperature - row.max(axis=-1, keepdims=True) / temperature
            p = np.exp(x)
            p /= p.sum(axis=-1, keepdims=True)
            chosen = [rng.choice(p.shape[1], p=r) for r in p]
            cmd = np.array(chosen)
        _ = val
        return cmd_pointer_to_c_env(cmd, np.argmax(obj_l[0], axis=-1), obs.obj_feat)


def difficulty_profile(level: str, checkpoint: str | None = None) -> dict[str, Any]:
    """Difficulty presets combining checkpoint + temperature + decision interval (coarse -> fine)."""
    presets = {
        "easy": {"temperature": 1.2, "decision_seconds": 240, "epsilon_random": 0.25},
        "normal": {"temperature": 0.6, "decision_seconds": 120, "epsilon_random": 0.08},
        "hard": {"temperature": 0.1, "decision_seconds": 60, "epsilon_random": 0.0},
    }
    p = dict(presets[level])
    p["checkpoint"] = checkpoint
    p["level"] = level
    _ = NUM_COMMANDS
    return p
