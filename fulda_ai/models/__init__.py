from __future__ import annotations

import copy
from typing import Any

from .policy import OnnxExportWrapper, RouteCPolicy

DEFAULT_PRESETS: dict[str, dict[str, Any]] = {
    "c_tiny": {
        "unit_feat_dim": 28, "slot_feat_dim": 16, "obj_feat_dim": 12,
        "num_commands": 6, "grid_w": 64, "grid_h": 64,
        "hidden_size": 128, "unit_dim": 48, "num_summary_tokens": 12, "routed_k": 384,
        "num_layers": 2, "num_heads": 4, "num_kv_heads": 2,
        "recurrent_type": "delta", "recurrent_heads": 2, "delta_key_dim": 24, "delta_value_dim": 24,
    },
    "c_base": {
        "unit_feat_dim": 28, "slot_feat_dim": 16, "obj_feat_dim": 12,
        "num_commands": 6, "grid_w": 64, "grid_h": 64,
        "hidden_size": 192, "unit_dim": 64, "num_summary_tokens": 16, "routed_k": 512,
        "num_layers": 3, "num_heads": 6, "num_kv_heads": 2,
        "recurrent_type": "delta", "recurrent_heads": 2, "delta_key_dim": 32, "delta_value_dim": 32,
    },
    "c_large": {
        "unit_feat_dim": 28, "slot_feat_dim": 16, "obj_feat_dim": 12,
        "num_commands": 6, "grid_w": 64, "grid_h": 64,
        "hidden_size": 288, "unit_dim": 96, "num_summary_tokens": 24, "routed_k": 768,
        "num_layers": 5, "num_heads": 8, "num_kv_heads": 2,
        "recurrent_type": "delta", "recurrent_heads": 4, "delta_key_dim": 32, "delta_value_dim": 32,
    },
}


def make_config(preset: str = "c_base", **overrides) -> dict[str, Any]:
    cfg = copy.deepcopy(DEFAULT_PRESETS[preset])
    cfg.update(overrides)
    return cfg


def build_model(config: dict[str, Any] | None = None) -> RouteCPolicy:
    return RouteCPolicy(config or make_config("c_base"))


def parameter_report(model: RouteCPolicy) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    # Deployment actor excludes nothing if value included; report breakdown separately.
    value_params = sum(p.numel() for n, p in model.named_parameters() if n.startswith("value_head"))
    trunk_params = total - value_params - sum(
        p.numel() for n, p in model.named_parameters() if n.startswith(("cmd_head", "target_head"))
    )
    head_params = total - trunk_params - value_params
    return {
        "total_with_value": total,
        "deploy_actor_no_value": total - value_params,
        "trunk_and_frontend_params": trunk_params,
        "action_head_params": head_params,
        "value_head_params": value_params,
    }


def load_compatible_weights(model: RouteCPolicy, state_dict: dict, strict: bool = False) -> dict:
    """Hot-start / incremental expansion loader for game co-evolution.

    - Identical shapes: copied verbatim.
    - Linear weight [out, in] with in-dim expanded: old columns copied into [:, :old_in].
    - Linear weight [out, in] / bias with out-dim expanded (new commands): old rows copied into [:old_out].
    - New tensors / incompatible layers (e.g. norms on changed hidden size) are left untouched.
    """
    own = model.state_dict()
    copied, expanded, skipped = [], [], []
    for k, v in state_dict.items():
        if k not in own:
            skipped.append(k)
            continue
        target = own[k]
        if target.shape == v.shape:
            target.copy_(v)
            copied.append(k)
        elif target.ndim == 2 and v.ndim == 2 and (target.shape[0] == v.shape[0] or target.shape[1] == v.shape[1]):
            r, c = min(target.shape[0], v.shape[0]), min(target.shape[1], v.shape[1])
            target[:r, :c].copy_(v[:r, :c])
            expanded.append(k)
        elif target.ndim == 1 and v.ndim == 1 and "norm" not in k.lower() and "rmsnorm" not in k.lower():
            n = min(target.numel(), v.numel())
            target[:n].copy_(v[:n])
            expanded.append(k)
        else:
            skipped.append(k)
    if strict and skipped:
        raise RuntimeError(f"strict 模式下存在 {len(skipped)} 个未加载权重: {skipped[:8]}")
    return {"copied": len(copied), "expanded": expanded, "skipped": skipped}


__all__ = ["RouteCPolicy", "OnnxExportWrapper", "DEFAULT_PRESETS", "make_config", "build_model", "parameter_report", "load_compatible_weights"]
