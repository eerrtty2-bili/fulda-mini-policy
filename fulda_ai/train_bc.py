"""Streaming behavior cloning (script teacher -> Scheme C policy) with optional JEPA auxiliary loss.

Prepared infrastructure. Does NOT run unless explicitly invoked by the user.
Use --dry-run to validate pipeline wiring without performing any gradient update.
"""
from __future__ import annotations
from .protocol import DEFAULT_GRID


import argparse
import json
import hashlib
import math
import queue
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .datasets import stream_teacher_batches
from .env import VecHeadlessEnv, default_env_config, game_git_commit
from .models import build_model, load_compatible_weights, make_config, parameter_report
from .models.jepa import EMATargetEncoder, JEPAHead


def bc_losses(model, out: dict[str, torch.Tensor], teacher: torch.Tensor, slot_feats: torch.Tensor,
              grid_cfg: dict[str, Any] | None = None, keep_weight: float = 0.5, label_smoothing: float = 0.05,
              w_target: float = 0.0, obj_feats: torch.Tensor | None = None, w_obj: float = 1.0) -> dict[str, torch.Tensor]:
    """teacher [B, M, 4]: cmd, tx_norm, ty_norm, scout_flag. Target regression on all alive slots (km-scale Huber)."""
    B, M, _ = teacher.shape
    t_cmd = teacher[..., 0].long().clamp(0, model.num_commands - 1)
    alive = slot_feats[..., 2] > 0.02
    slot_w = torch.where(alive, torch.ones_like(alive, dtype=torch.float32),
                         torch.full_like(alive, 0.1, dtype=torch.float32))
    slot_w = slot_w * torch.where(t_cmd == 0, keep_weight, 1.0)

    per_slot_cmd_ce = F.cross_entropy(
        out["cmd_logits"].reshape(-1, model.num_commands), t_cmd.reshape(-1),
        reduction="none", label_smoothing=label_smoothing,
    ).view(B, M)
    cmd_ce = (per_slot_cmd_ce * slot_w).sum() / slot_w.sum().clamp_min(1e-6)

    # All alive labels carry a meaningful target; normalized-space Huber (beta=0.01 -> 2km) with bounded gradients
    loc_w = slot_w
    tgt_xy = teacher[..., 1:3].float()
    if float(loc_w.sum()) > 0:
        per_slot_err = F.smooth_l1_loss(out["target_xy"].float(), tgt_xy, reduction="none", beta=0.01).sum(dim=-1)
        target_loss = (per_slot_err * loc_w).sum() / loc_w.sum().clamp_min(1e-6)
    else:
        target_loss = out["target_xy"].sum() * 0.0

    obj_ce = out["cmd_logits"].sum() * 0.0
    if obj_feats is not None and "obj_logits" in out and float(loc_w.sum()) > 0:
        O = obj_feats.shape[1]
        lbl_xy = teacher[..., 1:3].unsqueeze(2).float()      # [B, M, 1, 2]
        obj_xy = obj_feats[:, None, :, 0:2].float()          # [B, 1, O, 2]
        dmat = (lbl_xy - obj_xy).norm(dim=-1)                # [B, M, O]
        obj_target = dmat.argmin(dim=-1).reshape(-1)
        pos_mask_o = ((t_cmd == 1) | (t_cmd == 2) | (t_cmd == 5)).reshape(-1)
        per_obj_ce = F.cross_entropy(out["obj_logits"].reshape(-1, O), obj_target, reduction="none")
        if pos_mask_o.any():
            obj_ce = (per_obj_ce[pos_mask_o]).mean()

    total = cmd_ce + w_obj * obj_ce + w_target * target_loss
    return {"loss": total, "cmd_ce": cmd_ce.detach(), "obj_ce": obj_ce.detach(), "target_loss": target_loss.detach()}



class _Prefetcher:
    """Background thread pulling simulator macro-batches so CPU simulation overlaps GPU training."""

    def __init__(self, iterator, maxsize: int = 2):
        self.it = iterator
        self.q: queue.Queue = queue.Queue(maxsize=maxsize)
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        try:
            while not self.stop.is_set():
                item = next(self.it)
                while not self.stop.is_set():
                    try:
                        self.q.put(item, timeout=0.2)
                        break
                    except queue.Full:
                        continue
                if self.stop.is_set():
                    break
        except Exception as exc:
            try:
                self.q.put(exc, timeout=1.0)
            except Exception:
                pass

    def __next__(self):
        item = self.q.get()
        if isinstance(item, Exception):
            raise item
        return item

    def close(self):
        self.stop.set()


@torch.no_grad()
def bc_accuracy_metrics(model, u, s, o, t, grid_cfg: dict | None = None) -> dict[str, float]:
    out = model(u, s, o, model.initial_state(u.shape[0], u.device))
    t_cmd = t[..., 0].long()
    pred = out["cmd_logits"].argmax(dim=-1)
    alive = s[..., 2] > 0.02
    correct = ((pred == t_cmd) & alive).float().sum()
    total_alive = alive.float().sum().clamp_min(1.0)
    pos = ((t_cmd == 1) | (t_cmd == 2) | (t_cmd == 5)) & alive
    pos_correct = ((pred == t_cmd) & pos).float().sum()
    pos_total = pos.float().sum().clamp_min(1.0)
    # Target position error in km (on positional commands)
    pred_km = out["target_xy"] * 200.0
    tgt_km = torch.stack([t[..., 1] * 200.0, t[..., 2] * 200.0], dim=-1)
    err_km = (pred_km - tgt_km).norm(dim=-1)
    mean_err = float((err_km * pos.float()).sum().item() / max(1.0, pos_total.item()))
    counts = torch.bincount(t_cmd[alive].cpu(), minlength=model.num_commands).float()
    majority_frac = float(counts.max().item() / max(1.0, counts.sum().item()))
    return {
        "cmd_acc": round(float(correct.item() / total_alive.item()), 4),
        "majority_cmd_frac": round(majority_frac, 4),
        "pos_cmd_acc": round(float(pos_correct.item() / pos_total.item()), 4),
        "pos_target_err_km": round(mean_err, 3),
        "obj_pick_acc": round(float(((out["obj_logits"].argmax(-1) == (
            (t[..., 1:3].unsqueeze(2).float() - o[:, None, :, 0:2].float()).norm(dim=-1).argmin(dim=-1)
        )) & pos).float().sum().item() / max(1.0, pos_total.item())), 4) if "obj_logits" in out else 0.0,
    }


def run_training(cfg: dict[str, Any], dry_run: bool = False) -> dict[str, Any]:
    device = torch.device(cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    seed = int(cfg.get("seed", 42))
    torch.manual_seed(seed)
    model_cfg = cfg["model"] if "model" in cfg else make_config(cfg.get("preset", "c_base"))
    model = build_model(model_cfg).to(device)
    if cfg.get("init_checkpoint"):
        ckpt = torch.load(cfg["init_checkpoint"], map_location="cpu", weights_only=False)
        report_load = load_compatible_weights(model, ckpt["model_state"], strict=bool(cfg.get("strict_load", False)))
        print("init_checkpoint load:", {k: (len(v) if isinstance(v, list) else v) for k, v in report_load.items()})
    rep = parameter_report(model)
    grid_cfg = dict(DEFAULT_GRID)

    num_envs = int(cfg.get("num_envs", 8))
    venv = VecHeadlessEnv(num_envs)
    try:
        base_env_cfg = default_env_config(**cfg.get("env_overrides", {}))
        base_env_cfg["grid"] = grid_cfg
        scenarios = cfg.get("scenarios", ["mass-corridor"])
        teacher_styles = cfg.get("teacher_styles", [0, 1, 2])
        reset_configs = []
        for i in range(num_envs):
            c = dict(base_env_cfg)
            c["seed"] = seed * 1000 + i
            c["scenarioId"] = scenarios[i % len(scenarios)]
            c["learn_side"] = i % 2
            c["teacherStyles"] = [
                teacher_styles[i % len(teacher_styles)],
                teacher_styles[(i + 1) % len(teacher_styles)],
            ]
            reset_configs.append(c)

        if dry_run:
            obs_list = venv.reset(reset_configs)
            u = torch.from_numpy(np.stack([o.unit_feat for o in obs_list])).to(device)
            s = torch.from_numpy(np.stack([o.slots_for_side(reset_configs[i]["learn_side"]) for i, o in enumerate(obs_list)])).to(device)
            o = torch.from_numpy(np.stack([o.obj_feat for o in obs_list])).to(device)
            t = torch.from_numpy(np.stack([o.teacher_for_side(reset_configs[i]["learn_side"]) for i, o in enumerate(obs_list)])).to(device)
            out = model(u, s, o, model.initial_state(u.shape[0], device))
            losses = bc_losses(model, out, t, s, grid_cfg)
            return {"dry_run": True, "parameter_report": rep, "losses_finite": all(np.isfinite(float(v.detach())) for v in losses.values()),
                    "losses": {k: round(float(v.detach()), 4) for k, v in losses.items()},
                    "output_shapes": {k: list(v.shape) for k, v in out.items()}}

        jepa_weight = float(cfg.get("jepa_weight", 0.1))
        jepa_head = JEPAHead(model.hidden_size, model.num_commands).to(device) if jepa_weight > 0 else None
        target_enc = EMATargetEncoder(model, tau=float(cfg.get("jepa_tau", 0.996))).to(device) if jepa_weight > 0 else None

        head_lr = float(cfg.get("head_lr", 2e-3))
        head_ids = {id(p) for p in model.target_head.parameters()}
        rest_params = [p for p in model.parameters() if id(p) not in head_ids]
        jepa_params = list(jepa_head.parameters()) if jepa_head is not None else []
        opt = torch.optim.AdamW([
            {"params": rest_params, "lr": float(cfg.get("lr", 3e-4))},
            {"params": list(model.target_head.parameters()) + jepa_params, "lr": head_lr},
        ], weight_decay=float(cfg.get("weight_decay", 0.01)))
        max_updates = int(cfg.get("max_updates", 5000))
        warmup = int(cfg.get("warmup_updates", 200))
        base_lr = float(cfg.get("lr", 3e-4))

        def lr_scale(step: int) -> float:
            if step < warmup:
                return (step + 1) / max(1, warmup)
            p = (step - warmup) / max(1, max_updates - warmup)
            return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))

        out_dir = Path(cfg.get("out_dir", str(Path(__file__).resolve().parents[1] / "runs" / "bc")))
        out_dir.mkdir(parents=True, exist_ok=True)
        log_fp = open(out_dir / "metrics.jsonl", "a", encoding="utf-8")

        batch_size = int(cfg.get("minibatch_size", 8))
        mb_passes = int(cfg.get("minibatches_per_batch", 1))
        from .env import EnvStepCmd

        # Shared held-out validation cache (built once on fixed seeds, identical for A/B comparison)
        val_cache = cfg.get("val_cache_path")
        val_pack = None
        if val_cache:
            vp = Path(val_cache)
            if vp.exists():
                z = np.load(vp)
                val_pack = (z["u"], z["s"], z["o"], z["t"])
            else:
                vp.parent.mkdir(parents=True, exist_ok=True)
                vu, vs, vo, vt = [], [], [], []
                v_cfg = []
                for i in range(venv.num_envs):
                    cc = dict(base_env_cfg)
                    cc["seed"] = 777000 + i
                    cc["scenarioId"] = scenarios[i % len(scenarios)]
                    cc["learn_side"] = i % 2
                    cc["teacherStyles"] = [teacher_styles[i % len(teacher_styles)], teacher_styles[(i + 1) % len(teacher_styles)]]
                    v_cfg.append(cc)
                v_obs = venv.reset(v_cfg)
                for _r in range(36):
                    if _r in (1, 6, 15, 25, 35):
                        for i, ob in enumerate(v_obs):
                            sd = v_cfg[i]["learn_side"]
                            vu.append(ob.unit_feat.astype(np.float16))
                            vs.append(ob.slots_for_side(sd).copy())
                            vo.append(ob.obj_feat.copy())
                            vt.append(ob.teacher_for_side(sd).copy())
                    cmds = []
                    for i, ob in enumerate(v_obs):
                        tc = ob.teacher_for_side(v_cfg[i]["learn_side"]).copy()
                        tc[:, 3] = np.where(tc[:, 0] == 5, 1, 0)
                        cmds.append(EnvStepCmd(external={v_cfg[i]["learn_side"]: tc}, steps=int(base_env_cfg["decisionSeconds"])))
                    v_obs = [res.obs for res in venv.step(cmds)]
                val_pack = (np.stack(vu), np.stack(vs), np.stack(vo), np.stack(vt))
                np.savez(vp, u=val_pack[0], s=val_pack[1], o=val_pack[2], t=val_pack[3])

        # Fresh training stream after optional validation construction (no validation samples in train)
        rules_file = Path(__file__).resolve().parents[1] / "runtime" / "数据" / "规则" / "central-europe.json"
        rules_hash_py = hashlib.sha256(rules_file.read_bytes()).hexdigest()[:16] if rules_file.exists() else "unknown"
        raw_stream = stream_teacher_batches(venv, reset_configs, steps_per_decision=int(base_env_cfg["decisionSeconds"]),
                                            rules_hashes=[rules_hash_py] * num_envs)
        prefetcher = _Prefetcher(raw_stream, maxsize=2)
        val_log_fp = open(out_dir / "val_metrics.jsonl", "a", encoding="utf-8")

        def run_val(step_num: int) -> dict:
            if val_pack is None:
                return {}
            model.eval()
            u_all_v, s_all_v, o_all_v, t_all_v = val_pack
            accs = []
            with torch.no_grad():
                for start in range(0, u_all_v.shape[0], batch_size):
                    u = torch.from_numpy(u_all_v[start:start + batch_size].astype(np.float32)).to(device)
                    s = torch.from_numpy(np.ascontiguousarray(s_all_v[start:start + batch_size])).to(device)
                    o = torch.from_numpy(np.ascontiguousarray(o_all_v[start:start + batch_size])).to(device)
                    t = torch.from_numpy(np.ascontiguousarray(t_all_v[start:start + batch_size])).to(device)
                    accs.append(bc_accuracy_metrics(model, u, s, o, t, grid_cfg))
            model.train()
            avg = {k: round(sum(a[k] for a in accs) / len(accs), 4) for k in accs[0]}
            rec = {"step": step_num, "wall_s": round(time.time() - t_start, 2), **avg}
            val_log_fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
            val_log_fp.flush()
            return rec

        global_step = 0
        t_start = time.time()
        prev_gpu = None
        initial_val = run_val(0)

        try:
            while global_step < max_updates:
                u_all, s_all, o_all, t_all, r_prev, valid_next, meta = next(prefetcher)
                e_size = u_all.shape[0]
                u_g = torch.from_numpy(u_all).to(device, non_blocking=True)
                s_g = torch.from_numpy(s_all).to(device, non_blocking=True)
                o_g = torch.from_numpy(o_all).to(device, non_blocking=True)
                t_g = torch.from_numpy(t_all).to(device, non_blocking=True)
                jepa_cache = None
                if jepa_head is not None and prev_gpu is not None and jepa_weight > 0:
                    with torch.no_grad():
                        z_tgt = target_enc.encode(u_g, s_g, o_g, model.initial_state(e_size, device))
                    jepa_cache = (prev_gpu, torch.from_numpy(r_prev).to(device), torch.from_numpy(valid_next).to(device), z_tgt)

                perm = np.random.permutation(e_size)
                for _ in range(mb_passes):
                    for start in range(0, e_size, batch_size):
                        if global_step >= max_updates:
                            break
                        idx_np = perm[start:start + batch_size]
                        idx_t = torch.from_numpy(idx_np).to(device)
                        u = u_g[idx_t]; s = s_g[idx_t]; o = o_g[idx_t]; t = t_g[idx_t]
                        st = model.initial_state(len(idx_np), device)
                        lr_now = base_lr * lr_scale(global_step)
                        for gi, g in enumerate(opt.param_groups):
                            g["lr"] = lr_now * (head_lr / base_lr) if gi == 1 else lr_now
                        opt.zero_grad(set_to_none=True)

                        extra_metrics = {}
                        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                            out = model(u, s, o, st)
                            losses = bc_losses(
                                model, out, t, s, grid_cfg,
                                keep_weight=float(cfg.get("keep_weight", 0.7)),
                                label_smoothing=float(cfg.get("label_smoothing", 0.03)),
                                w_target=float(cfg.get("w_target", 0.0)),
                                obj_feats=o,
                                w_obj=float(cfg.get("w_obj", 1.0)),
                            )
                            loss = losses["loss"]

                        if jepa_cache is not None and jepa_head is not None:
                            (pu_g, ps_g, po_g, pt_g), pr, mask, z_tgt = jepa_cache
                            pu_b = pu_g[idx_t]; ps_b = ps_g[idx_t]; po_b = po_g[idx_t]; pt_b = pt_g[idx_t]
                            z_t = model.encode_latent(pu_b, ps_b, po_b, model.initial_state(len(idx_np), device))[0]
                            a_emb = jepa_head.action_summary(pt_b[..., 0], pt_b[..., 1:3])
                            zp, rh = jepa_head.predict(z_t, a_emb)
                            j_out = jepa_head.loss(zp.float(), z_tgt[idx_t], rh.float(), pr[idx_t], sample_mask=mask[idx_t])
                            loss = loss + jepa_weight * j_out["jepa_total"]
                            extra_metrics = {k: round(float(v.detach()), 5) for k, v in j_out.items() if k != "jepa_total"}

                        loss.backward()
                        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.get("grad_clip", 1.0)))
                        opt.step()
                        if target_enc is not None:
                            target_enc.update(model)
                        global_step += 1

                        if global_step % int(cfg.get("log_every", 10)) == 0 or global_step == 1:
                            rec = {
                                "step": global_step, "wall_s": round(time.time() - t_start, 2),
                                **{k: round(float(v.detach()), 5) for k, v in losses.items() if k != "loss"},
                                "loss": round(float(losses["loss"].detach()), 5),
                                **extra_metrics,
                                "lr": round(lr_now, 6), "grad_norm": round(float(gn), 4),
                                "params_deploy_actor": rep["deploy_actor_no_value"],
                                "params_total": rep["total_with_value"],
                                "rules_hash": meta["rules_hash"], "game_commit": game_git_commit(),
                                "jepa_weight": jepa_weight,
                            }
                            log_fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            log_fp.flush()

                        if global_step % int(cfg.get("save_every", 500)) == 0:
                            save_checkpoint(out_dir / f"ckpt_{global_step:07d}.pt", model, model_cfg, opt, global_step, cfg)
                            run_val(global_step)

                prev_gpu = (u_g, s_g, o_g, t_g)

            final_val = run_val(global_step)
            save_checkpoint(out_dir / "ckpt_last.pt", model, model_cfg, opt, global_step, cfg)
        finally:
            prefetcher.close()
            log_fp.close()
            val_log_fp.close()
        return {"done": True, "global_step": global_step, "parameter_report": rep,
                "wall_s": round(time.time() - t_start, 2), "initial_val": initial_val, "final_val": final_val}
        save_checkpoint(out_dir / "ckpt_last.pt", model, model_cfg, opt, global_step, cfg)
        log_fp.close()
        return {"done": True, "global_step": global_step, "parameter_report": rep}
    finally:
        venv.close()


def save_checkpoint(path: Path, model, model_cfg: dict[str, Any], opt, global_step: int, train_cfg: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_config": model_cfg,
        "model_state": model.state_dict(),
        "optimizer_state": opt.state_dict() if opt is not None else None,
        "global_step": global_step,
        "train_config": train_cfg,
        "schema_version": "1.0.0",
    }, path)


def main() -> None:
    ap = argparse.ArgumentParser(description="Scheme C streaming BC trainer (not auto-run)")
    ap.add_argument("--config", type=str, default=None, help="YAML config path")
    ap.add_argument("--preset", type=str, default="c_base")
    ap.add_argument("--max-updates", type=int, default=None)
    ap.add_argument("--jepa-weight", type=float, default=None)
    ap.add_argument("--out-dir", type=str, default=None)
    ap.add_argument("--dry-run", action="store_true", help="Validate wiring without optimizer step")
    ap.add_argument("--val-cache", type=str, default=None)
    args = ap.parse_args()

    cfg: dict[str, Any] = {}
    if args.config:
        import yaml
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
    cfg.setdefault("preset", args.preset)
    if args.max_updates is not None:
        cfg["max_updates"] = args.max_updates
    if args.jepa_weight is not None:
        cfg["jepa_weight"] = args.jepa_weight
    if args.out_dir is not None:
        cfg["out_dir"] = args.out_dir
    if args.val_cache is not None:
        cfg["val_cache_path"] = args.val_cache
    if "model" not in cfg:
        cfg["model"] = make_config(cfg.get("preset", "c_base"))

    result = run_training(cfg, dry_run=args.dry_run)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()