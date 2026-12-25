"""v2.1 budgeted-command model training, evaluation and ONNX export.

Teacher emits exact K x 8 command records which C# executes verbatim; BC supervises the model
to output the same K slot records. Strict budget <= K enforced both in decoding and C#.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .env import EnvStepCmd, VecHeadlessEnv, default_env_config, game_git_commit
from .models.budget_policy import BUDGET_OUTPUT_NAMES, BudgetCommandModel, BudgetOnnxWrapper, decode_budget_outputs, parameter_report_budget
from .train_bc import _Prefetcher

DEFAULT_MODEL_CFG: dict[str, Any] = {
    "unit_feat_dim": 40, "slot_feat_dim": 36, "obj_feat_dim": 16, "cand_count": 256,
    "command_budget": 24, "hidden_size": 192, "unit_dim": 64, "num_summary_tokens": 16,
    "routed_k": 512, "num_layers": 3, "num_heads": 6, "num_kv_heads": 2,
    "recurrent_type": "delta", "recurrent_heads": 2, "delta_key_dim": 32, "delta_value_dim": 32,
}


def make_budget_config(**overrides) -> dict[str, Any]:
    cfg = dict(DEFAULT_MODEL_CFG)
    cfg.update(overrides)
    return cfg


def budget_bc_losses(out: dict[str, torch.Tensor], t_recs: torch.Tensor, obj_feats: torch.Tensor,
                     half_norm: tuple[float, float], scope_radii: Sequence[float]) -> dict[str, torch.Tensor]:
    """t_recs [B,K,8]: (apply, src_x_km, src_y_km, radius_km, duty, order, dst_x_km, dst_y_km)."""
    B, K, _ = t_recs.shape
    C = obj_feats.shape[1]
    act = (t_recs[..., 0] > 0.5).float()
    bce = F.binary_cross_entropy_with_logits(out["apply_logits"], t_recs[..., 0].clamp(0, 1), reduction="mean")

    wsum = act.sum().clamp_min(1.0)
    src_xy = t_recs[..., 1:3] / 200.0
    dst_xy = t_recs[..., 6:8] / 200.0
    cand = obj_feats[:, :, 0:2].float()  # [B, C, 2]

    src_idx = (src_xy.unsqueeze(2) - cand.unsqueeze(1)).norm(dim=-1).argmin(dim=-1)
    dst_idx = (dst_xy.unsqueeze(2) - cand.unsqueeze(1)).norm(dim=-1).argmin(dim=-1)
    scope_r = torch.tensor(scope_radii, device=t_recs.device, dtype=torch.float32)
    scope_idx = (t_recs[..., 3:4] - scope_r[None, None, :]).abs().argmin(dim=-1)
    duty_idx = t_recs[..., 4].long().clamp(0, 5)
    order_idx = t_recs[..., 5].long().clamp(0, 4)

    def masked_ce(logits, target):
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1), reduction="none").reshape(B, K)
        return (ce * act).sum() / wsum

    def masked_spatial_kl(logits, target_xy_norm, sigma_km: float):
        d2 = ((target_xy_norm.unsqueeze(2) - cand.unsqueeze(1)) * 200.0).pow(2).sum(-1)
        soft = F.softmax(-d2 / (2.0 * sigma_km * sigma_km), dim=-1)
        kl = (F.kl_div(F.log_softmax(logits.float(), dim=-1), soft, reduction="none").sum(-1) * act).sum() / wsum
        return kl

    src_ce = masked_spatial_kl(out["src_logits"], src_xy, sigma_km=2.5)
    dst_ce = masked_spatial_kl(out["dst_logits"], dst_xy, sigma_km=1.5)
    scope_ce = masked_ce(out["scope_logits"], scope_idx)
    duty_ce = masked_ce(out["duty_logits"], duty_idx)
    order_ce = masked_ce(out["order_logits"], order_idx)

    # Offset targets relative to chosen candidate center
    src_cand = torch.gather(cand, 1, src_idx.unsqueeze(-1).expand(-1, -1, 2))
    dst_cand = torch.gather(cand, 1, dst_idx.unsqueeze(-1).expand(-1, -1, 2))
    hn = torch.tensor(half_norm, device=t_recs.device, dtype=torch.float32)
    src_off_t = ((src_xy - src_cand) / hn[None, None, :]).clamp(-1, 1)
    dst_off_t = ((dst_xy - dst_cand) / hn[None, None, :]).clamp(-1, 1)
    off_mse = (((out["src_off"] - src_off_t).pow(2).sum(-1) + (out["dst_off"] - dst_off_t).pow(2).sum(-1)) * act).sum() / wsum

    total = bce + src_ce + dst_ce + 0.5 * (scope_ce + duty_ce + order_ce) + 0.3 * off_mse
    return {"loss": total, "bce_apply": bce.detach(), "src_ce": src_ce.detach(), "dst_ce": dst_ce.detach(),
            "order_ce": order_ce.detach(), "duty_ce": duty_ce.detach()}


@torch.no_grad()
def budget_val_metrics(model, u, s, o, t, half_norm, scope_radii) -> dict[str, float]:
    out = model(u, s, o, model.initial_state(u.shape[0], u.device))
    act = t[..., 0] > 0.5
    pred_apply = (torch.sigmoid(out["apply_logits"]) >= 0.5).float()
    apply_acc = (pred_apply == t[..., 0]).float().mean().item()
    cand = o[:, :, 0:2]
    src_xy_norm = t[..., 1:3] / 200.0
    dst_xy_norm = t[..., 6:8] / 200.0
    src_idx = (src_xy_norm.unsqueeze(2) - cand.unsqueeze(1)).norm(dim=-1).argmin(-1)
    dst_idx = (dst_xy_norm.unsqueeze(2) - cand.unsqueeze(1)).norm(dim=-1).argmin(-1)
    n_act = act.float().sum().clamp_min(1.0)
    src_acc = (((out["src_logits"].argmax(-1) == src_idx).float() * act).sum() / n_act).item()
    dst_acc = (((out["dst_logits"].argmax(-1) == dst_idx).float() * act).sum() / n_act).item()
    order_idx = t[..., 5].long().clamp(0, 4)
    order_acc = (((out["order_logits"].argmax(-1) == order_idx).float() * act).sum() / n_act).item()
    pred_src_xy = cand[torch.arange(cand.shape[0], device=cand.device)[:, None], out["src_logits"].argmax(-1)]
    pred_dst_xy = cand[torch.arange(cand.shape[0], device=cand.device)[:, None], out["dst_logits"].argmax(-1)]
    src_err_km = ((pred_src_xy - src_xy_norm).norm(dim=-1) * 200.0 * act).sum().item() / n_act.item()
    dst_err_km = ((pred_dst_xy - dst_xy_norm).norm(dim=-1) * 200.0 * act).sum().item() / n_act.item()
    return {"apply_acc": round(apply_acc, 4), "active_label_frac": round(float(act.float().mean().item()), 4),
            "src_cell_acc": round(src_acc, 4), "dst_cell_acc": round(dst_acc, 4), "order_acc": round(order_acc, 4),
            "src_err_km": round(src_err_km, 3), "dst_err_km": round(dst_err_km, 3)}


class BudgetPolicyRunner:
    """Batched runner producing K x 8 command records per environment, carrying recurrent state."""

    def __init__(self, model, device: str | torch.device | None = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = model.to(self.device).eval()
        self.states: dict[int, torch.Tensor] = {}

    def reset_states(self, indices: Sequence[int] | None = None) -> None:
        if indices is None:
            self.states.clear()
        else:
            for i in indices:
                self.states.pop(int(i), None)

    @torch.no_grad()
    def act(self, obs_list, sides: Sequence[int], indices: Sequence[int], threshold: float = 0.5) -> dict[int, np.ndarray]:
        if not indices:
            return {}
        u = torch.from_numpy(np.stack([obs_list[i].unit_feat for i in indices])).to(self.device)
        s = torch.from_numpy(np.stack([obs_list[i].slots_for_side(sides[i]) for i in indices])).to(self.device)
        o = torch.from_numpy(np.stack([obs_list[i].obj_feat for i in indices])).to(self.device)
        st = torch.stack([
            self.states[int(i)] if int(i) in self.states else self.model.initial_state(1, self.device).squeeze(0)
            for i in indices
        ]).to(self.device)
        out = self.model(u, s, o, st)
        st_new = out["state_out"]
        for j, i in enumerate(indices):
            self.states[int(i)] = st_new[j:j + 1]
        recs = []
        for j, i in enumerate(indices):
            oj = {k: out[k][j:j+1].float().cpu().numpy() for k in BUDGET_OUTPUT_NAMES[:-1]}
            r = decode_budget_outputs(oj, obs_list[i].obj_feat, tuple(obs_list[i].meta["candHalfNorm"]),
                                      obs_list[i].meta["scopeRadiiKm"], threshold=threshold)
            recs.append(r)
        return {i: r for i, r in zip(indices, recs)}


def evaluate_budget_model(
    model, opponents: Sequence[int] = (0,), games_per_opponent: int = 8, num_envs: int = 8,
    max_seconds: int = 172800, decision_seconds: int = 120, win_hold_seconds: int = 21600,
    loss_share_win: float = 0.30, seed_base: int = 60000, threshold: float = 0.5, device=None,
    cmd_budget: int = 24, venv=None, formation_mode: str = "scenario",
    env_cmd_budget: int | None = None,
) -> dict[str, Any]:
    """Long-horizon evaluation on symmetric frontline (or scattered map start without sites)."""
    runner = BudgetPolicyRunner(model, device)
    own_venv = venv is None
    if own_venv:
        venv = VecHeadlessEnv(num_envs)
    else:
        num_envs = venv.num_envs
    per_opp: dict[str, Any] = {}
    try:
        for opp in opponents:
            games = []
            rounds = math.ceil(games_per_opponent / num_envs)
            for r in range(rounds):
                model_sides = [i % 2 for i in range(num_envs)]
                cfgs = []
                for i in range(num_envs):
                    ms = model_sides[i]
                    cfg = default_env_config(
                        seed=seed_base + opp * 10000 + r * 100 + i, cmdBudget=env_cmd_budget or cmd_budget,
                        decisionSeconds=decision_seconds, maxSeconds=max_seconds,
                        winHoldSeconds=win_hold_seconds, lossShareWin=loss_share_win,
                        teacherStyles=[opp, opp], formationMode=formation_mode,
                    )
                    cfg["teacherStyle0"] = opp if 0 == 1 - ms else 0
                    cfg["teacherStyle1"] = opp if 1 == 1 - ms else 0
                    cfgs.append(cfg)
                obs = venv.reset(cfgs)
                runner.reset_states()
                # Track running stats per game
                ord_sum = np.zeros(num_envs)
                ord_cnt = np.zeros(num_envs)
                max_ord = np.zeros(num_envs)
                finished: dict[int, dict[str, Any]] = {}
                while len(finished) < num_envs:
                    active = [i for i in range(num_envs) if i not in finished]
                    acts = runner.act(obs, model_sides, active, threshold=threshold)
                    cmds = {i: EnvStepCmd(external={model_sides[i]: acts[i]}, teacher=(1 - model_sides[i],),
                                          steps=decision_seconds, threshold=threshold) for i in active}
                    res_map, step_errs = venv.step_subset_safe(cmds)
                    for i, err_s in step_errs.items():
                        ms = model_sides[i]
                        l_n, l_w = (0, 0)
                        finished[i] = {
                            "opp": f"script:{opp}", "model_side": ms, "result": "draw", "winner": -1,
                            "ticks": 0, "game_hours": 0.0, "own_losses": 0, "opp_losses": 0, "own_loss_share": 0.5,
                            "favHoldHours": [0.0, 0.0], "favCtrl": [0, 0], "finish_reason": "worker_error",
                            "worker_error": err_s,
                            "mean_orders_per_decision": 0.0,
                            "max_orders_in_one_moment": int(max_ord[i]), "budget_K": cmd_budget,
                        }
                    for i in list(active):
                        if i in step_errs:
                            continue
                        res = res_map[i]
                        oe = res.info.get("ordersExecuted", [0, 0])
                        exec_m = oe[model_sides[i]] if oe is not None else 0
                        ord_sum[i] += exec_m; ord_cnt[i] += 1; max_ord[i] = max(max_ord[i], exec_m)
                        if res.done:
                            ms = model_sides[i]
                            w = res.winner
                            l_n, l_w = (res.info.get("cumLosses") or [0, 0])[:2]
                            tot_l = max(1, l_n + l_w)
                            own_l = l_n if ms == 0 else l_w
                            opp_l = l_w if ms == 0 else l_n
                            own_share = own_l / tot_l
                            if w == ms: res_s = "win"
                            elif w == (1 - ms): res_s = "loss"
                            else: res_s = "draw"
                            fh = res.info.get("favHoldHours") or [0.0, 0.0]
                            if w >= 0 and max(fh) >= win_hold_seconds / 3600.0 - 0.01:
                                reason = "fav_terrain_6h"
                            elif res.info["ticks"] >= max_seconds - decision_seconds:
                                reason = "time_cap_exchange_ratio"
                            elif w >= 0 and min(a for a in (res.info.get("alivePersonnel") or [100000, 100000])) <= 20000:
                                reason = "annihilation"
                            else:
                                reason = "loss_ratio_suppression" if w >= 0 else "draw"
                            finished[i] = {
                                "opp": f"script:{opp}", "model_side": ms, "result": res_s, "winner": w,
                                "ticks": res.info["ticks"], "game_hours": round(res.info["ticks"] / 3600.0, 2),
                                "own_losses": own_l, "opp_losses": opp_l, "own_loss_share": round(own_share, 4),
                                "favHoldHours": fh, "favCtrl": res.info.get("favCtrl"),
                                "finish_reason": reason,
                                "mean_orders_per_decision": round(ord_sum[i] / max(1, ord_cnt[i]), 2),
                                "max_orders_in_one_moment": int(max_ord[i]), "budget_K": cmd_budget,
                            }
                        else:
                            obs[i] = res.obs
                games.extend(finished.values())
            valid = [g for g in games if g["finish_reason"] != "worker_error"]
            n_err = len(games) - len(valid)
            wins = sum(1 for g in valid if g["result"] == "win")
            losses = sum(1 for g in valid if g["result"] == "loss")
            draws = sum(1 for g in valid if g["result"] == "draw")
            n = len(valid)
            reasons: dict[str, int] = {}
            for g in valid:
                reasons[g["finish_reason"]] = reasons.get(g["finish_reason"], 0) + 1
            per_opp[f"script:{opp}"] = {
                "games": n, "wins": wins, "draws": draws, "losses": losses, "worker_errors": n_err,
                "win_rate": round(wins / max(1, n), 4),
                "score_rate": round((wins + 0.5 * draws) / max(1, n), 4),
                "mean_game_hours": round(sum(g["game_hours"] for g in valid) / max(1, n), 2),
                "mean_own_loss_share": round(sum(g["own_loss_share"] for g in valid) / max(1, n), 4),
                "max_orders_seen": max((g["max_orders_in_one_moment"] for g in games), default=0),
                "budget_K": cmd_budget, "finish_reasons": reasons, "game_details": games,
            }
        tot_g = sum(v["games"] for v in per_opp.values())
        tot_w = sum(v["wins"] for v in per_opp.values())
        return {
            "per_opponent": per_opp,
            "overall": {
                "games": tot_g, "wins": tot_w,
                "mean_win_rate": round(sum(v["win_rate"] * v["games"] for v in per_opp.values()) / max(1, tot_g), 4),
                "mean_game_hours": round(sum(v["mean_game_hours"] * v["games"] for v in per_opp.values()) / max(1, tot_g), 2),
            },
        }
    finally:
        if own_venv:
            venv.close()


def save_budget_ckpt(path: Path | str, model, model_cfg: dict[str, Any], step: int, train_cfg: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_config": model_cfg, "model_state": model.state_dict(), "global_step": step,
                "train_config": train_cfg, "schema_version": "2.1.0"}, path)


def run_budget_bc(cfg: dict[str, Any], smoke: bool = False) -> dict[str, Any]:
    device = torch.device(cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    seed = int(cfg.get("seed", 42))
    torch.manual_seed(seed)
    model_cfg = cfg.get("model") or make_budget_config(command_budget=int(cfg.get("cmd_budget", 24)))
    model = build_budget_with_optional_init(model_cfg, cfg.get("init_checkpoint"), device)
    rep = parameter_report_budget(model)

    num_envs = int(cfg.get("num_envs", 12))
    batch_size = int(cfg.get("minibatch_size", 12))
    max_updates = 6 if smoke else int(cfg.get("max_updates", 600))
    k_budget = int(model_cfg["command_budget"])

    venv = VecHeadlessEnv(num_envs)
    out_dir = Path(cfg.get("out_dir", "runs/budget_bc"))
    out_dir.mkdir(parents=True, exist_ok=True)
    log_fp = open(out_dir / "metrics.jsonl", "w", encoding="utf-8")
    val_fp = open(out_dir / "val_metrics.jsonl", "w", encoding="utf-8")

    half_norm = (0.02, 0.025)
    scope_radii = [0.0, 0.4, 1.5, 4.0]

    try:
        # Fixed held-out validation cache (spanning multiple game hours)
        vp = Path(cfg.get("val_cache", str(out_dir / "val_cache.npz")))
        if vp.exists():
            z = np.load(vp)
            val_pack = (z["u"], z["s"], z["o"], z["t"], tuple(z["half"]), list(z["radii"]))
        else:
            vu, vs, vo, vt = [], [], [], []
            hn, sr = None, None
            with VecHeadlessEnv(8) as vv:
                cfgs = []
                for i in range(8):
                    c = default_env_config(seed=910000 + i, cmdBudget=k_budget, decisionSeconds=120,
                                           maxSeconds=int(cfg.get("env_max_seconds", 172800)),
                                           winHoldSeconds=int(cfg.get("env_win_hold", 21600)))
                    c["teacherStyles"] = [0, 0]
                    cfgs.append(c)
                obs = vv.reset(cfgs)
                ds_val = int(cfg.get("decision_seconds", 300))
                for step_idx in range(49):
                    if step_idx in (0, 2, 6, 18, 48):
                        for i, ob in enumerate(obs):
                            sd = i % 2
                            vu.append(ob.unit_feat.astype(np.float16))
                            vs.append(ob.slots_for_side(sd).copy())
                            vo.append(ob.obj_feat.copy())
                            vt.append(ob.teacher_for_side(sd).copy())
                            hn = tuple(ob.meta["candHalfNorm"]); sr = list(ob.meta["scopeRadiiKm"])
                    cmds = {i: EnvStepCmd(teacher=(i % 2,), steps=ds_val) for i in range(8)}
                    rmap = vv.step_subset(cmds)
                    obs = [rmap[i].obs for i in range(8)]
            val_pack = (np.stack(vu), np.stack(vs), np.stack(vo), np.stack(vt), hn, sr)
            np.savez(vp, u=val_pack[0], s=val_pack[1], o=val_pack[2], t=val_pack[3],
                     half=np.array(val_pack[4]), radii=np.array(val_pack[5]))
        half_norm, scope_radii = val_pack[4], val_pack[5]

        def run_val(step_num: int) -> dict:
            model.eval()
            u_all, s_all, o_all, t_all = val_pack[:4]
            ms = []
            with torch.no_grad():
                for st in range(0, u_all.shape[0], batch_size):
                    u = torch.from_numpy(u_all[st:st+batch_size].astype(np.float32)).to(device)
                    s = torch.from_numpy(s_all[st:st+batch_size]).to(device)
                    o = torch.from_numpy(o_all[st:st+batch_size]).to(device)
                    t = torch.from_numpy(t_all[st:st+batch_size]).to(device)
                    ms.append(budget_val_metrics(model, u, s, o, t, half_norm, scope_radii))
            model.train()
            avg = {k: round(sum(m[k] for m in ms) / len(ms), 4) for k in ms[0]}
            rec = {"step": step_num, "wall_s": round(time.time() - t_start, 1), **avg}
            val_fp.write(json.dumps(rec) + "\n"); val_fp.flush()
            return rec

        t_start = time.time()
        raw_stream = _teacher_record_stream(venv, num_envs, k_budget, int(cfg.get("decision_seconds", 120)),
                                            int(cfg.get("env_max_seconds", 172800)), int(cfg.get("env_win_hold", 21600)),
                                            seed * 1000)
        stream = raw_stream
        opt = torch.optim.AdamW(model.parameters(), lr=float(cfg.get("lr", 5e-4)), weight_decay=0.01)
        base_lr = float(cfg.get("lr", 5e-4))
        warmup = int(cfg.get("warmup", 20))
        global_step = 0
        initial_val = run_val(0)
        best_val_score = -1.0
        best_ckpt = str(out_dir / "best.pt")

        while global_step < max_updates:
            u_all, s_all, o_all, t_all = next(stream)
            e_size = u_all.shape[0]
            u_g = torch.from_numpy(u_all).to(device); s_g = torch.from_numpy(s_all).to(device)
            o_g = torch.from_numpy(o_all).to(device); t_g = torch.from_numpy(t_all).to(device)
            model.train()
            perm = np.random.permutation(e_size)
            for st in range(0, e_size, batch_size):
                if global_step >= max_updates:
                    break
                idx_np = perm[st:st + batch_size]
                if len(idx_np) < 2:
                    idx_np = perm[:batch_size]
                idx_t = torch.from_numpy(idx_np).to(device)
                u, s, o, t = u_g[idx_t], s_g[idx_t], o_g[idx_t], t_g[idx_t]
                lr_now = base_lr * ((global_step + 1) / warmup if global_step < warmup else
                                    (0.15 + 0.85 * 0.5 * (1 + math.cos(math.pi * global_step / max(1, max_updates)))))
                for g in opt.param_groups:
                    g["lr"] = lr_now
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    out = model(u, s, o, model.initial_state(len(idx_np), device))
                    losses = budget_bc_losses(out, t, o, half_norm, scope_radii)
                losses["loss"].float().backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                global_step += 1

                if global_step % int(cfg.get("log_every", 10)) == 0 or global_step == 1:
                    log_fp.write(json.dumps({
                        "step": global_step, "wall_s": round(time.time() - t_start, 1),
                        "loss": round(float(losses["loss"].detach()), 4),
                        "bce": round(float(losses["bce_apply"]), 4),
                        "src_ce": round(float(losses["src_ce"]), 4),
                        "dst_ce": round(float(losses["dst_ce"]), 4),
                        "order_ce": round(float(losses["order_ce"]), 4),
                    }) + "\n"); log_fp.flush()
                if global_step % int(cfg.get("eval_every", 100)) == 0 or global_step == max_updates:
                    vr = run_val(global_step)
                    score = vr["order_acc"] + vr["apply_acc"] - 0.05 * (vr["src_err_km"] + vr["dst_err_km"])
                    if score > best_val_score:
                        best_val_score = score
                        save_budget_ckpt(Path(best_ckpt), model, model_cfg, global_step, cfg)
                    save_budget_ckpt(out_dir / f"ckpt_{global_step:05d}.pt", model, model_cfg, global_step, cfg)

        final_val = run_val(global_step)
        last_path = out_dir / "ckpt_last.pt"
        save_budget_ckpt(last_path, model, model_cfg, global_step, cfg)
        # Choose best val checkpoint if exists
        chosen_ckpt = best_ckpt if Path(best_ckpt).exists() else str(last_path)
        return {"done": True, "updates": global_step, "wall_s": round(time.time() - t_start, 1),
                "parameter_report": rep, "initial_val": initial_val, "final_val": final_val,
                "chosen_ckpt": chosen_ckpt, "out_dir": str(out_dir)}
    finally:
        log_fp.close(); val_fp.close()
        venv.close()


def _teacher_record_stream(venv, num_envs: int, k_budget: int, decision_seconds: int, max_seconds: int, win_hold: int, seed_base: int):
    """Yields (u, s, o, t_recs) aligned at identical states; steps environment with exact teacher records on learn side."""
    sides = [i % 2 for i in range(num_envs)]
    cfgs = []
    for i in range(num_envs):
        c = default_env_config(seed=seed_base + i, cmdBudget=k_budget, decisionSeconds=decision_seconds,
                               maxSeconds=max_seconds, winHoldSeconds=win_hold, teacherStyles=[0, 0])
        cfgs.append(c)
    obs = venv.reset(cfgs)
    ep = 0
    while True:
        u = np.stack([o.unit_feat for o in obs])
        s = np.stack([o.slots_for_side(sides[i]) for i, o in enumerate(obs)])
        o = np.stack([o.obj_feat for o in obs])
        t = np.stack([o.teacher_for_side(sides[i]) for i, o in enumerate(obs)])
        yield u, s, o, t
        cmds = []
        for i in range(num_envs):
            ls = sides[i]
            recs = t[i].copy()
            cmds.append(EnvStepCmd(external={ls: recs}, steps=decision_seconds))
        results = venv.step(cmds)
        obs = []
        for i, r in enumerate(results):
            if r.done:
                ep += 1
                cfg = default_env_config(seed=seed_base + ep * 997 + i, cmdBudget=k_budget, decisionSeconds=decision_seconds,
                                         maxSeconds=max_seconds, winHoldSeconds=win_hold, teacherStyles=[0, 0])
                venv.envs[i].reset(cfg)
                obs.append(venv.envs[i].observe())
            else:
                obs.append(r.obs)


def build_budget_with_optional_init(model_cfg, init_ckpt, device) -> BudgetCommandModel:
    from .models import load_compatible_weights
    m = BudgetCommandModel(model_cfg)
    if init_ckpt:
        ck = torch.load(init_ckpt, map_location="cpu", weights_only=False)
        load_compatible_weights(m, ck["model_state"])
    return m.to(device)


def export_budget_onnx(ckpt_path: str | Path, onnx_out: str | Path, int8: bool = True) -> dict[str, Any]:
    import onnx
    import onnxruntime as ort

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = BudgetCommandModel(ck["model_config"])
    model.load_state_dict(ck["model_state"])
    model.eval()
    wrapper = BudgetOnnxWrapper(model)
    onnx_out = Path(onnx_out)
    onnx_out.parent.mkdir(parents=True, exist_ok=True)
    K = model.command_budget
    dummy = (
        torch.zeros(1, 200000, model.unit_feat_dim),
        torch.zeros(1, 64, model.ctx_feat_dim),
        torch.zeros(1, model.cand_count, model.cand_feat_dim),
        model.initial_state(1),
    )
    dyn = {
        "unit_feats": {0: "batch", 1: "num_entities"},
        "slot_feats": {0: "batch", 1: "num_ctx"},
        "obj_feats": {0: "batch", 1: "num_cands"},
        "state": {0: "batch"},
    }
    torch.onnx.export(wrapper, dummy, str(onnx_out), input_names=["unit_feats", "slot_feats", "obj_feats", "state"],
                      output_names=BUDGET_OUTPUT_NAMES, dynamic_axes=dyn, opset_version=18, dynamo=False)
    onnx.checker.check_model(onnx.load(str(onnx_out)))

    sess = ort.InferenceSession(str(onnx_out), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(3)
    feed = {
        "unit_feats": rng.random((1, 200000, model.unit_feat_dim), dtype=np.float32),
        "slot_feats": rng.standard_normal((1, 64, model.ctx_feat_dim)).astype(np.float32),
        "obj_feats": rng.standard_normal((1, model.cand_count, model.cand_feat_dim)).astype(np.float32),
        "state": np.zeros((1, model.state_dim), dtype=np.float32),
    }
    with torch.no_grad():
        ref = model(torch.from_numpy(feed["unit_feats"]), torch.from_numpy(feed["slot_feats"]),
                    torch.from_numpy(feed["obj_feats"]), torch.from_numpy(feed["state"]))
    t0 = time.time()
    outs = sess.run(BUDGET_OUTPUT_NAMES, feed)
    lat = time.time() - t0
    max_err = max(float(np.max(np.abs(ref[k].numpy() - o))) for k, o in zip(BUDGET_OUTPUT_NAMES, outs))
    report = {"onnx_size_mb": round(onnx_out.stat().st_size / 1024**2, 3), "max_abs_err": max_err,
              "onnx_cpu_full_200k_latency_s": round(lat, 4)}

    if int8:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        int8_path = Path(str(onnx_out).replace(".onnx", ".int8.onnx"))
        with tempfile.TemporaryDirectory(prefix="fulda_q_") as tmp:
            tfp = Path(tmp) / "m.onnx"
            tip = Path(tmp) / "q.onnx"
            shutil.copy2(str(onnx_out), str(tfp))
            quantize_dynamic(str(tfp), str(tip), weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul"])
            shutil.copy2(str(tip), str(int8_path))
        report["int8_size_mb"] = round(int8_path.stat().st_size / 1024**2, 3)
        report["int8_path"] = str(int8_path)

    meta = {
        "schema_version": "2.1.0", "source_ckpt": str(ckpt_path), "model_config": ck["model_config"],
        "command_budget": K, "state_dim": model.state_dim, "parameter_report": parameter_report_budget(model),
        "cand_half_norm": [0.02, 0.025], "scope_radii_km": [0.0, 0.4, 1.5, 4.0],
        "export_report": report,
    }
    Path(str(onnx_out).replace(".onnx", ".meta.json")).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta
