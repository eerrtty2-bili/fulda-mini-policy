"""Domain-randomized self-play PPO for budget commander (models fight each other + pool + multi-style scripts).

Supports symmetric model-vs-model lanes where BOTH sides' transitions train the same shared policy,
formation randomization (scenario / wide / scrambled), wide random per-episode seeds, and order_type=5 (Attack).
"""
from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .budget_ppo import (HALF_NORM, SCOPE_RADII, BudgetJEPAHead, EMATargetModel, budget_logp_slots,
                         compute_lane_reward, jepa_aux_loss, sample_budget_actions)
from .budget_train import BudgetPolicyRunner, evaluate_budget_model, export_budget_onnx, save_budget_ckpt
from .env import EnvStepCmd, HeadlessProcess, VecHeadlessEnv, default_env_config
from .models.budget_policy import BudgetCommandModel, parameter_report_budget


def load_budget_model_flex(ckpt_path: str | Path, num_orders: int = 6, command_budget: int | None = None,
                           device: torch.device | str = "cuda") -> BudgetCommandModel:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mcfg = dict(ck["model_config"])
    mcfg["num_orders"] = num_orders
    if command_budget is not None:
        mcfg["command_budget"] = int(command_budget)
    model = BudgetCommandModel(mcfg)
    old_sd = ck["model_state"]
    new_sd = model.state_dict()
    for k, v in new_sd.items():
        if k == "cmd_queries" and old_sd[k].shape != v.shape:
            cq = v.clone()
            old_cq = old_sd[k]
            n_old = min(old_cq.shape[1], cq.shape[1])
            cq[0, :n_old] = old_cq[0, :n_old]
            for i in range(n_old, cq.shape[1]):
                src_row = old_cq[0, (i - n_old) % old_cq.shape[1]]
                cq[0, i] = src_row + 0.02 * torch.randn_like(src_row)
            new_sd[k] = cq
        elif k == "order_head.weight" and old_sd[k].shape != v.shape:
            w = v.clone()
            n_old = old_sd[k].shape[0]
            w[:n_old] = old_sd[k]
            for extra in range(n_old, w.shape[0]):
                # initialize new Attack class near Move class (order 0) with slight offset
                w[extra] = old_sd["order_head.weight"][0].clone() + 0.01 * torch.randn_like(w[extra])
            new_sd[k] = w
        elif k == "order_head.bias" and old_sd[k].shape != v.shape:
            b = v.clone()
            n_old = old_sd[k].shape[0]
            b[:n_old] = old_sd[k]
            for extra in range(n_old, b.shape[0]):
                b[extra] = old_sd["order_head.bias"][0].clone()
            new_sd[k] = b
        else:
            new_sd[k] = old_sd[k]
    model.load_state_dict(new_sd, strict=True)
    return model.to(device)


def save_flex_ckpt(path: Path | str, model: BudgetCommandModel, train_cfg: dict, step: int) -> None:
    save_budget_ckpt(Path(path), model, model.config, step, train_cfg)


def _reward_with_ctrl(res, side: int, prev_losses: list[int], prev_fh: list[float], prev_ctrl: list[int]) -> float:
    r = compute_lane_reward(res, side, prev_losses, prev_fh)
    fc = res.info.get("favCtrl") or prev_ctrl
    dc = (fc[side] - prev_ctrl[side]) - (fc[1 - side] - prev_ctrl[1 - side])
    return float(r + 0.15 * dc)


def run_self_play_ppo(cfg: dict[str, Any]) -> dict[str, Any]:
    t_start = time.time()
    device = torch.device(cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    seed = int(cfg.get("seed", 2026))
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = random.Random(seed + 999)

    init_ckpt = Path(cfg["init_checkpoint"])
    model = load_budget_model_flex(init_ckpt, num_orders=int(cfg.get("num_orders", 6)),
                                  command_budget=cfg.get("command_budget"), device=device)
    model_cfg = dict(model.config)
    model.train()

    K = model.command_budget
    env_cmd_budget = int(cfg.get("env_cmd_budget", 5000))
    state_dim = model.state_dim
    hidden_size = model.hidden_size
    jepa = BudgetJEPAHead(hidden_size, order_dim=int(cfg.get("num_orders", 6))).to(device)
    ema = EMATargetModel(model, tau=0.995).to(device)

    num_envs = int(cfg.get("num_envs", 8))
    n_self = int(cfg.get("n_self_lanes", 4))   # each learns BOTH sides -> 2 columns
    n_pool = int(cfg.get("n_pool_lanes", 2))   # model vs historical model ONNX snapshot in C#
    n_script = num_envs - n_self - n_pool      # model vs random-style script teacher
    M = n_self * 2 + n_pool + n_script
    T = int(cfg.get("rollout_steps", 16))
    N = T * M
    decision_seconds = int(cfg.get("decision_seconds", 600))
    episode_max_seconds = int(cfg.get("episode_max_seconds", 28800))  # 8h game time cap

    lr_start = float(cfg.get("lr", 6e-5))
    lr_end = float(cfg.get("lr_end", 1.5e-5))
    cat_temp = float(cfg.get("cat_temp", 25.0))
    target_kl = float(cfg.get("target_kl", 0.06))
    opt_steps_per_iter = int(cfg.get("opt_steps_per_iter", 2))
    mb_size = int(cfg.get("ppo_minibatch_size", 24))
    clip_eps = 0.2
    gamma, lam = 0.99, 0.95
    value_coef, ent_coef, jepa_weight = 0.2, 0.001, 0.05

    max_iters = int(cfg.get("iterations", 24))
    max_wall_s = float(cfg.get("max_wall_seconds", 3600))
    save_every = int(cfg.get("save_every_iters", 4))
    eval_every = int(cfg.get("eval_every_iters", 4))

    formation_mix = cfg.get("formation_mix", [["scenario", 0.2], ["wide", 0.3], ["scrambled", 0.5]])
    fm_names = [x[0] for x in formation_mix]
    fm_weights = [float(x[1]) for x in formation_mix]

    out_dir = Path(cfg.get("out_dir", "runs/self_play_ppo")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    pool_dir = (out_dir / "pool_onnx").resolve()
    pool_dir.mkdir(exist_ok=True)
    stderr_dir = out_dir / "stderr"

    log_fp = open(out_dir / "sp_metrics.jsonl", "w", encoding="utf-8")
    eval_fp = open(out_dir / "sp_evals.jsonl", "w", encoding="utf-8")

    opt = torch.optim.AdamW([
        {"params": model.parameters(), "lr": lr_start},
        {"params": jepa.parameters(), "lr": lr_start * 2.0},
    ], weight_decay=0.01)

    u_arr = np.empty((N, 200000, model.unit_feat_dim), dtype=np.float32)
    s_arr = np.empty((N, 64, model.ctx_feat_dim), dtype=np.float32)
    o_arr = np.empty((N, model.cand_count, model.cand_feat_dim), dtype=np.float32)
    st_arr = np.empty((N, state_dim), dtype=np.float32)
    act_keys = ("apply", "src", "dst", "scope", "duty", "order")
    act_arr = {k: np.empty((N, K), dtype=np.float32 if k == "apply" else np.int64) for k in act_keys}
    logp_old_arr = np.empty((N, K), dtype=np.float32)
    rew_arr = np.empty(N, dtype=np.float32)
    done_arr = np.empty(N, dtype=np.float32)
    val_arr = np.empty(N, dtype=np.float32)
    z_tgt_arr = np.empty((N, hidden_size), dtype=np.float32)

    venv = VecHeadlessEnv(num_envs, log_dir=str(stderr_dir))

    # Fixed column mapping col -> (lane, side)
    col_lane: list[int] = []
    col_side: list[int] = []
    lane_cols: list[list[int]] = [[] for _ in range(num_envs)]
    opp_kind: list[str] = []
    lane_index = 0
    for kind, cnt, span_cols in (("self", n_self, 2), ("pool", n_pool, 1), ("script", n_script, 1)):
        for _ in range(cnt):
            i = lane_index
            lane_index += 1
            opp_kind.append(kind)
            if kind == "self":
                for side in (0, 1):
                    col_lane.append(i); col_side.append(side); lane_cols[i].append(len(col_lane) - 1)
            else:
                ms = (i % 2)
                col_lane.append(i); col_side.append(ms); lane_cols[i].append(len(col_lane) - 1)
    lane_ms = [col_side[lane_cols[i][0]] for i in range(num_envs)]  # ext side (for self unused)

    # Per-lane episode config state
    cur_fm: list[str] = ["scenario"] * num_envs
    cur_style: list[int] = [0] * num_envs
    prev_losses = [[0, 0] for _ in range(num_envs)]
    prev_fh = [[0.0, 0.0] for _ in range(num_envs)]
    prev_ctrl = [[0, 0] for _ in range(num_envs)]
    loaded_pool_path: dict[int, str] = {}

    # Seed pool with existing models + initial snapshot of warm-started model
    root_dir = Path(__file__).resolve().parents[1]
    pool_paths: list[str] = []
    for p in (root_dir / "models_v2/fulda_policy_v2_medium.onnx", root_dir / "models_v2/fulda_policy_v2_hard.onnx"):
        if p.exists():
            pool_paths.append(str(p.resolve()))
    snap0 = (pool_dir / "snap_init.onnx").resolve()
    export_budget_onnx(init_ckpt, snap0, int8=False)  # warm-start init ckpt for C# pool snapshot (5-order compatible)
    pool_paths.append(str(snap0))

    def lane_cfg(i: int) -> dict[str, Any]:
        c = default_env_config(
            seed=rng.randint(1, 1_000_000_000), cmdBudget=env_cmd_budget, decisionSeconds=decision_seconds,
            maxSeconds=episode_max_seconds, winHoldSeconds=21600, lossShareWin=0.30, minTotalLossForRatio=12000,
            teacherStyles=[cur_style[i], cur_style[i]], formationMode=cur_fm[i],
            reward={"casualty": 0.0, "terrain": 10.0, "hold": 0.0, "terminal": 0.0},
        )
        return c

    def reset_lane_episode(i: int, do_reset: bool = True):
        nonlocal obs_list
        cur_fm[i] = rng.choices(fm_names, weights=fm_weights, k=1)[0]
        cur_style[i] = rng.choice([0, 0, 1, 1, 2]) if opp_kind[i] == "script" else rng.choice([0, 1])
        loaded_pool_path.pop(i, None)
        if do_reset:
            cfg_i = lane_cfg(i)
            venv.envs[i].reset(cfg_i)
            new_obs = venv.envs[i].observe()
            obs_list[i] = new_obs
        prev_losses[i] = [0, 0]; prev_fh[i] = [0.0, 0.0]; prev_ctrl[i] = [0, 0]
        if opp_kind[i] == "pool":
            path = rng.choice(pool_paths)
            side_opp = 1 - lane_ms[i]
            venv.envs[i].load_onnx(path, side=side_opp)
            loaded_pool_path[i] = path
        for c in lane_cols[i]:
            st_buf_gpu[c] = 0

    # Placeholder obs_list and GPU per-column recurrent states
    obs_list = venv.reset([lane_cfg(i) for i in range(num_envs)])
    st_buf_gpu = torch.zeros((M, state_dim), device=device)
    for i in range(num_envs):
        reset_lane_episode(i, do_reset=False)

    def stack_u_s_o():
        u_cols = [obs_list[l].unit_feat for l in col_lane]
        s_cols = [obs_list[l].slots_for_side(col_side[c]) for c, l in enumerate(col_lane)]
        o_cols = [obs_list[l].obj_feat for l in col_lane]
        u = torch.from_numpy(np.stack(u_cols)).to(device)
        s = torch.from_numpy(np.stack(s_cols)).to(device)
        o = torch.from_numpy(np.stack(o_cols)).to(device)
        return u, s, o

    candidate_ckpts = [str(init_ckpt)]
    best_ckpt = str(out_dir / "best_sp.pt")
    last_ckpt = str(out_dir / "ckpt_sp_last.pt")
    save_flex_ckpt(best_ckpt, model, cfg, 0)
    best_score = -1e9
    history: list[dict[str, Any]] = []

    try:
        for it in range(1, max_iters + 1):
            if time.time() - t_start > max_wall_s:
                break
            frac_lr = (it - 1) / max(1, max_iters - 1)
            lr_now = lr_end + 0.5 * (lr_start - lr_end) * (1 + math.cos(math.pi * frac_lr))
            for gi, g in enumerate(opt.param_groups):
                g["lr"] = lr_now if gi == 0 else lr_now * 2.0

            model.train()
            ep_end_cnt = 0
            active_counts: list[float] = []
            t_roll0 = time.time()

            for t in range(T):
                u, s, o = stack_u_s_o()
                st_in = st_buf_gpu.clone()
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    out = model(u, s, o, st_in)
                    act, _, recs = sample_budget_actions(out, o[:, :, 0:2], deterministic=False, cat_temp=cat_temp)
                    logp_slots, _ = budget_logp_slots(out, act, cat_temp=cat_temp)
                    vals = out["value"].float().squeeze(-1)
                    st_next = out["state_out"].detach()
                    act_count_sum = float(act["apply"].sum().item())
                    active_counts.extend([float(recs[j, :, 0].sum()) for j in range(recs.shape[0])])

                slot = t * M
                u_arr[slot:slot + M] = u.cpu().numpy()
                s_arr[slot:slot + M] = s.cpu().numpy()
                o_arr[slot:slot + M] = o.cpu().numpy()
                st_arr[slot:slot + M] = st_in.cpu().numpy()
                for k in act_keys:
                    act_arr[k][slot:slot + M] = act[k].cpu().numpy()
                logp_old_arr[slot:slot + M] = logp_slots.cpu().numpy()
                val_arr[slot:slot + M] = vals.cpu().numpy()

                cmds = {}
                for i in range(num_envs):
                    ext = {col_side[c]: recs[c] for c in lane_cols[i]}
                    if opp_kind[i] == "self":
                        cmds[i] = EnvStepCmd(external=ext, teacher=(), onnx=(), steps=decision_seconds)
                    elif opp_kind[i] == "pool":
                        cmds[i] = EnvStepCmd(external=ext, teacher=(), onnx=(1 - lane_ms[i],),
                                             steps=decision_seconds, threshold=0.5)
                    else:
                        cmds[i] = EnvStepCmd(external=ext, teacher=(1 - lane_ms[i],), onnx=(),
                                             steps=decision_seconds)

                rmap, step_errs = venv.step_subset_safe(cmds)
                if step_errs:
                    with open(out_dir / "sp_failed_lanes.jsonl", "a", encoding="utf-8") as efp:
                        for i, err_s in step_errs.items():
                            efp.write(json.dumps({"it": it, "t": t, "lane": i, "err": err_s, "fm": cur_fm[i]}) + "\n")

                # Compute rewards/dones for ALL columns of a lane BEFORE updating its prev_* baselines
                res_obs_after = {}
                for i in range(num_envs):
                    if i in rmap:
                        res = rmap[i]
                        res_obs_after[i] = res.obs
                        fc = res.info.get("favCtrl") or prev_ctrl[i]
                        for c in lane_cols[i]:
                            side = col_side[c]
                            r_val = _reward_with_ctrl(res, side, prev_losses[i], prev_fh[i], prev_ctrl[i])
                            rew_arr[slot + c] = r_val
                            done_arr[slot + c] = 1.0 if res.done else 0.0
                        l0, l1 = res.info.get("cumLosses") or prev_losses[i]
                        prev_losses[i] = [l0, l1]
                        prev_fh[i] = list(res.info.get("favHoldHours") or prev_fh[i])
                        prev_ctrl[i] = list(fc)

                # Build JEPA next-obs row tensors directly per column (using pre-reset res.obs where valid)
                un_list, sn_list, on_list = [], [], []
                for c in range(M):
                    i = col_lane[c]
                    if i in res_obs_after and not bool(done_arr[slot + c]):
                        ob_next = res_obs_after[i]
                    elif i in res_obs_after:
                        # terminal step: target masked out anyway, use current obs placeholder
                        ob_next = obs_list[i]
                    else:
                        ob_next = obs_list[i]
                    un_list.append(ob_next.unit_feat)
                    sn_list.append(ob_next.slots_for_side(col_side[c]))
                    on_list.append(ob_next.obj_feat)
                un = torch.from_numpy(np.stack(un_list)).to(device)
                sn = torch.from_numpy(np.stack(sn_list)).to(device)
                on = torch.from_numpy(np.stack(on_list)).to(device)
                with torch.no_grad():
                    z_tgt = ema.encode_z(un, sn, on, st_next)
                z_tgt_arr[slot:slot + M] = z_tgt.cpu().numpy()

                # Advance recurrent states per column & reset finished lanes
                st_buf_gpu = st_next.clone()
                for i in range(num_envs):
                    if i in step_errs:
                        ep_end_cnt += 1
                        for c in lane_cols[i]:
                            done_arr[slot + c] = 1.0
                            rew_arr[slot + c] = 0.0
                        reset_lane_episode(i, do_reset=True)
                        continue
                    res = rmap[i]
                    if res.done:
                        ep_end_cnt += 1
                        reset_lane_episode(i, do_reset=True)
                    else:
                        obs_list[i] = res.obs

            # Bootstrap last value
            ub, sb, ob = stack_u_s_o()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                last_val = model(ub, sb, ob, st_buf_gpu)["value"].float().squeeze(-1).cpu().numpy()

            # GAE along time axis for each fixed (lane, side) column
            val_t = val_arr.reshape(T, M)
            rew_t = rew_arr.reshape(T, M)
            done_t = done_arr.reshape(T, M)
            adv_t = np.zeros((T, M), dtype=np.float32)
            last_gae = np.zeros(M, dtype=np.float32)
            for t in reversed(range(T)):
                nonterm = 1.0 - done_t[t]
                next_v = last_val if t == T - 1 else val_t[t + 1]
                delta = rew_t[t] + gamma * next_v * nonterm - val_t[t]
                last_gae = delta + gamma * lam * nonterm * last_gae
                adv_t[t] = last_gae
            ret_arr = (adv_t + val_t).reshape(-1)

            adv_all = torch.from_numpy(adv_t.reshape(-1)).to(device)
            adv_all = (adv_all - adv_all.mean()) / (adv_all.std() + 1e-8)
            ret_all = torch.from_numpy(ret_arr).to(device)
            logp_old_t = torch.from_numpy(logp_old_arr).to(device)
            rew_t_all = torch.from_numpy(rew_arr).to(device)
            done_t_all = torch.from_numpy(done_arr).to(device)
            st_t_all = torch.from_numpy(st_arr).to(device)

            probe_n = min(48, N)
            u_pr = torch.from_numpy(u_arr[:probe_n]).to(device)
            s_pr = torch.from_numpy(s_arr[:probe_n]).to(device)
            o_pr = torch.from_numpy(o_arr[:probe_n]).to(device)
            st_pr = st_t_all[:probe_n]
            act_pr = {k: torch.from_numpy(act_arr[k][:probe_n]).to(device) for k in act_keys}

            pg_losses, v_losses, ent_losses, kls, jepa_losses = [], [], [], [], []
            for opt_i in range(opt_steps_per_iter):
                model.train()
                opt.zero_grad(set_to_none=True)
                perm = torch.randperm(N, device=device)
                n_mb = math.ceil(N / mb_size)
                for st_i in range(0, N, mb_size):
                    idx = perm[st_i:st_i + mb_size].cpu().numpy()
                    idx_t = perm[st_i:st_i + mb_size]
                    mb_w = len(idx) / float(N)
                    u_mb = torch.from_numpy(u_arr[idx]).to(device)
                    s_mb = torch.from_numpy(s_arr[idx]).to(device)
                    o_mb = torch.from_numpy(o_arr[idx]).to(device)
                    st_mb = st_t_all[idx_t]
                    act_mb = {k: torch.from_numpy(act_arr[k][idx]).to(device) for k in act_keys}

                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        out_mb = model(u_mb, s_mb, o_mb, st_mb)
                    lp_slots_new, ent_slots = budget_logp_slots(out_mb, act_mb, cat_temp=cat_temp)
                    logratio_k = lp_slots_new - logp_old_t[idx_t]
                    ratio_k = logratio_k.exp()
                    adv_mb = adv_all[idx_t].unsqueeze(-1)
                    surr1 = ratio_k * adv_mb
                    surr2 = ratio_k.clamp(1 - clip_eps, 1 + clip_eps) * adv_mb
                    pg_loss = -torch.min(surr1, surr2).mean()
                    v_pred = model.value_head(out_mb["z"].float().detach()).squeeze(-1)
                    v_loss = F.smooth_l1_loss(v_pred, ret_all[idx_t])
                    ent = ent_slots.mean(dim=-1)

                    act_sum = jepa.action_summary(act_mb, o_mb[:, :, 0:2]).float()
                    z_hat, r_hat = jepa(out_mb["z"].float().detach(), act_sum)
                    z_tgt_mb = torch.from_numpy(z_tgt_arr[idx]).to(device)
                    jm = jepa_aux_loss(z_hat, z_tgt_mb, r_hat, rew_t_all[idx_t], 1.0 - done_t_all[idx_t])

                    loss_mb = pg_loss + value_coef * v_loss - ent_coef * ent.mean() + jepa_weight * jm["jepa"]
                    (loss_mb * mb_w).backward()
                    pg_losses.append(float(pg_loss.detach()) * mb_w)
                    v_losses.append(float(v_loss.detach()) * mb_w)
                    ent_losses.append(float(ent.mean().detach()) * K * mb_w)
                    jepa_losses.append(float(jm["jepa_mse"]) * mb_w)

                torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(jepa.parameters()), 1.0)
                opt.step()
                ema.update(model)

                model.eval()
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    p_out = model(u_pr, s_pr, o_pr, st_pr)
                lp_pr, _ = budget_logp_slots(p_out, act_pr, cat_temp=cat_temp)
                lr_pr = lp_pr - logp_old_t[:probe_n]
                kl_real = float((((lr_pr.exp() - 1.0) - lr_pr).mean()).detach())
                kls.append(kl_real)
                if kl_real > target_kl:
                    break

            rec = {
                "iter": it, "wall_s": round(time.time() - t_start, 1), "rollout_plus_update_s": round(time.time() - t_roll0, 1),
                "lr": lr_now, "kls": [round(x, 5) for x in kls], "kl": round(kls[-1], 5),
                "pg_loss": round(float(sum(pg_losses)), 4), "v_loss": round(float(sum(v_losses) / max(1, len(kls) * math.ceil(N / mb_size))), 3),
                "jepa_mse": round(float(sum(jepa_losses) / max(1, len(kls) * math.ceil(N / mb_size))), 5),
                "mean_step_reward": round(float(np.mean(rew_arr)), 3), "episodes_ended": ep_end_cnt,
                "mean_active_orders_per_decision": round(float(np.mean(active_counts)) if active_counts else 0.0, 2),
                "max_active_orders_proposed": int(max(active_counts)) if active_counts else 0,
                "env_cmd_cap": env_cmd_budget,
            }

            if it % save_every == 0 or it == max_iters:
                ck_p = out_dir / f"ckpt_sp_{it:03d}.pt"
                save_flex_ckpt(ck_p, model, cfg, it * T)
                candidate_ckpts.append(str(ck_p))
                # Export pool snapshot for self-play pool (keep last 4 dynamic snapshots + seed models)
                pool_onnx = (pool_dir / f"sp_snap_{it:03d}.onnx").resolve()
                export_budget_onnx(str(ck_p), pool_onnx, int8=False)
                pool_paths = pool_paths[:3] + [p for p in pool_paths[3:] if True] + [str(pool_onnx)]
                pool_paths = pool_paths[:2] + pool_paths[-4:]

            if it % eval_every == 0 or it == max_iters:
                try:
                    model.eval()
                    ev = evaluate_budget_model(
                        model, opponents=(1,), games_per_opponent=num_envs, num_envs=num_envs,
                        max_seconds=21600, decision_seconds=600, win_hold_seconds=21600,
                        loss_share_win=0.30, seed_base=61000, threshold=0.5, cmd_budget=K,
                        device=device, venv=venv, formation_mode="wide", env_cmd_budget=env_cmd_budget,
                    )
                    # evaluate_budget_model default formationMode is scenario in default_env_config; note that
                    s1 = ev["per_opponent"]["script:1"]
                    sc = round(s1["score_rate"] - 0.5 * s1["mean_own_loss_share"], 5)
                    rec["periodic_eval_vs_script1_scenario"] = {
                        "wins": s1["wins"], "losses": s1["losses"], "win_rate": s1["win_rate"],
                        "own_loss_share": s1["mean_own_loss_share"], "mean_hours": s1["mean_game_hours"],
                        "worker_errors": s1.get("worker_errors"), "finish_reasons": s1["finish_reasons"],
                    }
                    if sc > best_score:
                        best_score = sc
                        save_flex_ckpt(best_ckpt, model, cfg, it * T)
                except Exception as e:
                    rec["periodic_eval_error"] = repr(e)
                finally:
                    # Rebuild training lanes cleanly after shared venv evaluation
                    st_buf_gpu.zero_()
                    obs_list = [None] * num_envs
                    for i in range(num_envs):
                        reset_lane_episode(i, do_reset=True)
                    model.train()

            save_flex_ckpt(last_ckpt, model, cfg, it * T)
            history.append(rec)
            log_fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
            log_fp.flush()
            print("SP_PPO_ITER " + json.dumps(rec, ensure_ascii=False), flush=True)

        save_flex_ckpt(out_dir / "ckpt_sp_final.pt", model, cfg, len(history) * T)
        candidate_ckpts.append(str(out_dir / "ckpt_sp_final.pt"))
        return {
            "done": True, "iterations_done": len(history), "wall_s": round(time.time() - t_start, 1),
            "parameter_report": parameter_report_budget(model),
            "best_ckpt": best_ckpt, "last_ckpt": last_ckpt, "final_ckpt": str(out_dir / "ckpt_sp_final.pt"),
            "candidate_ckpts": sorted(set(candidate_ckpts)), "best_score": best_score,
            "model_config": model_cfg, "history": history,
        }
    finally:
        log_fp.close()
        eval_fp.close()
        venv.close()
