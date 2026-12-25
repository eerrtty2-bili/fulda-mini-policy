"""PPO fine-tuning for v2.1 BudgetCommandModel with self-play pool + training-only JEPA auxiliary loss.

Deployment actor is untouched in parameter count: JEPA head is a separate module, never exported to ONNX.
"""
from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Bernoulli, Categorical

from .budget_train import evaluate_budget_model, export_budget_onnx, make_budget_config, save_budget_ckpt
from .env import EnvStepCmd, VecHeadlessEnv, default_env_config
from .models.budget_policy import BudgetCommandModel, parameter_report_budget

HALF_NORM = (0.02, 0.025)
SCOPE_RADII = [0.0, 3.0, 10.0, 30.0]


class BudgetJEPAHead(nn.Module):
    """Latent next-state + reward predictor (training-only JEPA auxiliary objective)."""

    def __init__(self, hidden_size: int = 192, order_dim: int = 5):
        super().__init__()
        self.hidden_size = hidden_size
        self.order_dim = order_dim
        self.action_proj = nn.Sequential(nn.Linear(order_dim + 2, hidden_size), nn.SiLU(), nn.Linear(hidden_size, hidden_size))
        self.predictor = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size * 2), nn.SiLU(),
            nn.Linear(hidden_size * 2, hidden_size), nn.SiLU(), nn.Linear(hidden_size, hidden_size),
        )
        self.pred_norm = nn.LayerNorm(hidden_size)
        self.reward_head = nn.Linear(hidden_size, 1)

    def action_summary(self, act: dict[str, torch.Tensor], cand_xy_norm: torch.Tensor) -> torch.Tensor:
        # Mean active-slot summary of [order onehot(order_dim), dst_x_norm, dst_y_norm] weighted by apply
        a = act["apply"]
        wsum = a.sum(dim=1, keepdim=True).clamp_min(1.0)
        oh = F.one_hot(act["order"].long(), self.order_dim).float()
        cxy = cand_xy_norm.gather(1, act["dst"].long().unsqueeze(-1).expand(-1, -1, 2))  # [B,K,2] normalized coords
        vec = torch.cat([oh, cxy], dim=-1) * a.unsqueeze(-1)
        return vec.sum(dim=1) / wsum  # [B, order_dim+2]

    def forward(self, z_t: torch.Tensor, act_sum: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        a_emb = self.action_proj(act_sum)
        h = self.predictor(torch.cat([z_t, a_emb], dim=-1)) + z_t
        z_hat = self.pred_norm(h)
        r_hat = self.reward_head(z_hat).squeeze(-1)
        return z_hat, r_hat


def jepa_aux_loss(z_hat: torch.Tensor, z_tgt: torch.Tensor, r_hat: torch.Tensor, r_tgt: torch.Tensor,
                  valid_mask: torch.Tensor) -> dict[str, torch.Tensor]:
    w = valid_mask.float()
    wsum = w.sum().clamp_min(1.0)
    pred_ln = F.layer_norm(z_hat.float(), (z_hat.shape[-1],))
    tgt_ln = F.layer_norm(z_tgt.detach().float(), (z_tgt.shape[-1],))
    mse = ((pred_ln - tgt_ln).pow(2).mean(dim=-1) * w).sum() / wsum
    var_floor = F.relu(0.5 - z_hat.float().std(dim=0)).mean()
    rmse = (((r_hat.float() - r_tgt.float()) ** 2) * w).sum() / wsum
    total = mse + 0.05 * var_floor + 0.1 * rmse
    return {"jepa": total, "jepa_mse": mse.detach(), "jepa_rmse": rmse.detach()}


def budget_logp_slots(out: dict[str, torch.Tensor], act: dict[str, torch.Tensor],
                      cat_temp: float = 25.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-slot joint log-prob [B,K] and entropy [B,K] of slot decision (apply + content given apply)."""
    a = act["apply"]
    da = Bernoulli(logits=out["apply_logits"].float())
    lp = da.log_prob(a)
    ent = da.entropy()
    lp_c = torch.zeros_like(lp)
    ent_c = torch.zeros_like(ent)
    for key, name in (("src", "src_logits"), ("dst", "dst_logits"),
                      ("scope", "scope_logits"), ("duty", "duty_logits"), ("order", "order_logits")):
        d = Categorical(logits=out[name].float() / cat_temp)
        lp_c = lp_c + d.log_prob(act[key].long())
        ent_c = ent_c + d.entropy()
    lp_slot = lp + a * lp_c
    ent_slot = ent + a.detach() * ent_c
    return lp_slot, ent_slot


def budget_logp_entropy(out: dict[str, torch.Tensor], act: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    lp_slot, ent_slot = budget_logp_slots(out, act)
    return lp_slot.sum(dim=-1), ent_slot.sum(dim=-1)


@torch.no_grad()
def sample_budget_actions(out: dict[str, torch.Tensor], cand_xy_norm: torch.Tensor,
                          half_norm: tuple[float, float] = HALF_NORM,
                          scope_radii: list[float] = SCOPE_RADII,
                          deterministic: bool = False, threshold: float = 0.5,
                          cat_temp: float = 25.0,
                          ) -> tuple[dict[str, torch.Tensor], torch.Tensor, np.ndarray]:
    ap = out["apply_logits"].float()
    logits_map = {k: out[k].float() for k in ("src_logits", "dst_logits", "scope_logits", "duty_logits", "order_logits")}
    if deterministic:
        a = (torch.sigmoid(ap) >= threshold).float()
        chosen = {k: v.argmax(dim=-1) for k, v in logits_map.items()}
    else:
        a = Bernoulli(logits=ap).sample()
        chosen = {k: Categorical(logits=v / cat_temp).sample() for k, v in logits_map.items()}
    act = {"apply": a, "src": chosen["src_logits"], "dst": chosen["dst_logits"], "scope": chosen["scope_logits"],
           "duty": chosen["duty_logits"], "order": chosen["order_logits"]}
    logp, _ = budget_logp_entropy(out, act)

    B, K = a.shape
    cxy = cand_xy_norm[:, :, 0:2].float()  # [B,C,2] normalized
    hw_km, hh_km = half_norm[0] * 200.0, half_norm[1] * 200.0
    src_xy = cxy.gather(1, act["src"].unsqueeze(-1).expand(-1, -1, 2)) * 200.0
    dst_xy = cxy.gather(1, act["dst"].unsqueeze(-1).expand(-1, -1, 2)) * 200.0
    so = out["src_off"].float()
    doff = out["dst_off"].float()
    sr = torch.tensor(scope_radii, device=a.device, dtype=torch.float32)
    recs = torch.zeros((B, K, 8), device=a.device, dtype=torch.float32)
    recs[..., 0] = a
    recs[..., 1] = src_xy[..., 0] + so[..., 0] * hw_km
    recs[..., 2] = src_xy[..., 1] + so[..., 1] * hh_km
    recs[..., 3] = sr[act["scope"].long()]
    recs[..., 4] = act["duty"].float()
    recs[..., 5] = act["order"].float()
    recs[..., 6] = dst_xy[..., 0] + doff[..., 0] * hw_km
    recs[..., 7] = dst_xy[..., 1] + doff[..., 1] * hh_km
    return act, logp, recs.cpu().numpy()


def compute_lane_reward(res, ms: int, prev_losses: list[int], prev_fh: list[float]) -> float:
    l0, l1 = res.info.get("cumLosses") or prev_losses
    own_l, opp_l = (l0, l1) if ms == 0 else (l1, l0)
    dl_own = max(0, own_l - prev_losses[ms])
    dl_opp = max(0, opp_l - prev_losses[1 - ms])
    fh = res.info.get("favHoldHours") or prev_fh
    dh_hold = max(0.0, fh[ms] - prev_fh[ms])
    r_terr = res.rewards[ms]  # env reward configured with casualty=0, terminal=0, terrain-only weight
    r = 4.0 * (dl_opp - dl_own) / 100.0 + 5.0 * dh_hold + 0.5 * r_terr
    if res.done:
        if res.winner == ms:
            r += 20.0
        elif res.winner == (1 - ms):
            r -= 20.0
    return float(r)


class EMATargetModel(nn.Module):
    def __init__(self, model: nn.Module, tau: float = 0.995):
        super().__init__()
        self.tau = tau
        self.net = copy.deepcopy(model)
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.net.eval()

    @torch.no_grad()
    def update(self, online: nn.Module) -> None:
        src = online.state_dict()
        for k, p in self.net.state_dict().items():
            if k in src and p.dtype.is_floating_point:
                p.mul_(self.tau).add_(src[k].to(p.dtype), alpha=1.0 - self.tau)

    @torch.no_grad()
    def encode_z(self, u, s, o, state) -> torch.Tensor:
        self.net.eval()
        return self.net(u, s, o, state)["z"].float()


def run_budget_ppo(cfg: dict[str, Any]) -> dict[str, Any]:
    t_start = time.time()
    device = torch.device(cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    seed = int(cfg.get("seed", 123))
    torch.manual_seed(seed)
    np.random.seed(seed)

    init_ckpt = Path(cfg["init_checkpoint"])
    ck = torch.load(init_ckpt, map_location="cpu", weights_only=False)
    model_cfg = ck["model_config"]
    model = BudgetCommandModel(model_cfg)
    model.load_state_dict(ck["model_state"])
    model.to(device)
    model.train()

    K = int(model_cfg["command_budget"])
    state_dim = model.state_dim
    hidden_size = model.hidden_size
    jepa = BudgetJEPAHead(hidden_size).to(device)
    ema = EMATargetModel(model, tau=float(cfg.get("jepa_tau", 0.995))).to(device)

    num_envs = int(cfg.get("num_envs", 12))
    T = int(cfg.get("rollout_steps", 20))
    N = T * num_envs
    max_iters = int(cfg.get("iterations", 36))
    max_wall_s = float(cfg.get("max_wall_seconds", 3600))
    lr_start = float(cfg.get("lr", 8e-5))
    lr_end = float(cfg.get("lr_end", 2e-5))
    clip_eps = float(cfg.get("clip_eps", 0.2))
    gamma = float(cfg.get("gamma", 0.99))
    lam = float(cfg.get("gae_lambda", 0.95))
    value_coef = float(cfg.get("value_coef", 0.2))
    ent_coef = float(cfg.get("entropy_coef", 0.002))
    jepa_weight = float(cfg.get("jepa_weight", 0.05))
    cat_temp = float(cfg.get("cat_temp", 25.0))
    ppo_epochs = int(cfg.get("ppo_epochs", 2))
    mb_size = int(cfg.get("ppo_minibatch_size", 30))
    target_kl = float(cfg.get("target_kl", 0.015))
    decision_seconds = int(cfg.get("decision_seconds", 300))
    episode_max_seconds = int(cfg.get("episode_max_seconds", 21600))  # 6h training episode cap
    min_total_loss = float(cfg.get("min_total_loss", 12000))

    out_dir = Path(cfg.get("out_dir", "runs/budget_ppo")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    pool_onnx_dir = out_dir / "pool_onnx"
    pool_onnx_dir.mkdir(exist_ok=True)
    log_fp = open(out_dir / "ppo_metrics.jsonl", "w", encoding="utf-8")
    eval_fp = open(out_dir / "ppo_evals.jsonl", "w", encoding="utf-8")

    opt = torch.optim.AdamW([
        {"params": model.parameters(), "lr": lr_start},
        {"params": jepa.parameters(), "lr": lr_start * 2.0},
    ], weight_decay=0.01)

    # Preallocate observation storage (float32 exact so rollout and PPO update forwards match identically)
    u_arr = np.empty((N, 200000, model.unit_feat_dim), dtype=np.float32)
    s_arr = np.empty((N, 64, model.ctx_feat_dim), dtype=np.float32)
    o_arr = np.empty((N, model.cand_count, model.cand_feat_dim), dtype=np.float32)
    st_arr = np.zeros((N, state_dim), dtype=np.float32)
    act_keys = ("apply", "src", "dst", "scope", "duty", "order")
    act_arr = {k: np.empty((N, K), dtype=np.float32 if k == "apply" else np.int64) for k in act_keys}
    logp_old_arr = np.empty((N, K), dtype=np.float32)
    rew_arr = np.empty(N, dtype=np.float32)
    done_arr = np.empty(N, dtype=np.float32)
    val_arr = np.empty(N, dtype=np.float32)
    z_tgt_arr = np.empty((N, hidden_size), dtype=np.float32)

    venv = VecHeadlessEnv(num_envs, log_dir=str(out_dir / "stderr"))
    cand_xy_norm = None
    pool_paths: list[str] = []
    candidate_ckpts: list[str] = [str(init_ckpt)]

    # Per-lane persistent state across rollouts
    opp_kind = ["teacher" if i % 3 != 2 else "pool" for i in range(num_envs)]
    model_side = [i % 2 for i in range(num_envs)]
    prev_losses = [[0, 0] for _ in range(num_envs)]
    prev_fh = [[0.0, 0.0] for _ in range(num_envs)]
    loaded_pool_for_side: dict[int, str] = {}

    def make_lane_cfg(i: int, ep_idx: int) -> dict[str, Any]:
        return default_env_config(
            seed=int(cfg.get("seed_base", 500000)) + it_global * 1000 + i * 17 + ep_idx * 7919,
            cmdBudget=K, decisionSeconds=decision_seconds, maxSeconds=episode_max_seconds,
            winHoldSeconds=21600, lossShareWin=0.30, minTotalLossForRatio=min_total_loss,
            teacherStyles=[0, 0], reward={"casualty": 0.0, "terrain": 10.0, "hold": 0.0, "terminal": 0.0},
        )

    ep_counter = list(range(num_envs))
    it_global = 0
    obs = venv.reset([make_lane_cfg(i, ep_counter[i]) for i in range(num_envs)])
    states = model.initial_state(num_envs, device)

    def setup_lane_pool_opponent(i: int) -> None:
        if opp_kind[i] != "pool" or not pool_paths:
            return
        path = pool_paths[i % len(pool_paths)]
        side_opp = 1 - model_side[i]
        key = i * 10 + side_opp
        if loaded_pool_for_side.get(key) != path:
            venv.envs[i].load_onnx(path, side=side_opp)
            loaded_pool_for_side[key] = path

    # Initial pool snapshot from BC init model
    try:
        init_pool_onnx = (pool_onnx_dir / "snap_init.onnx").resolve()
        if not init_pool_onnx.exists():
            export_budget_onnx(str(init_ckpt.resolve()), init_pool_onnx, int8=False)
        pool_paths = [str(init_pool_onnx)]
        for i in range(num_envs):
            setup_lane_pool_opponent(i)
    except Exception:
        venv.close()
        raise

    def stack_obs(obs_list: list) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        u = torch.from_numpy(np.stack([o.unit_feat for o in obs_list])).to(device)
        s = torch.from_numpy(np.stack([obs_list[i].slots_for_side(model_side[i]) for i in range(len(obs_list))])).to(device)
        o = torch.from_numpy(np.stack([o.obj_feat for o in obs_list])).to(device)
        return u, s, o

    best_score = -1e9
    best_ckpt = str(out_dir / "best_ppo.pt")
    save_budget_ckpt(best_ckpt, model, model_cfg, 0, cfg)
    last_ckpt = str(out_dir / "ckpt_last.pt")
    eval_every = int(cfg.get("eval_every_iters", 6))
    save_every = int(cfg.get("save_every_iters", 6))
    history: list[dict[str, Any]] = []
    ep_rewards_running: list[float] = []

    try:
        for it in range(1, max_iters + 1):
            it_global = it
            if time.time() - t_start > max_wall_s:
                break
            # Persistent lanes keep their side until episode termination flips it
            frac_lr = (it - 1) / max(1, max_iters - 1)
            lr_now = lr_end + 0.5 * (lr_start - lr_end) * (1 + math.cos(math.pi * frac_lr))
            for gi, g in enumerate(opt.param_groups):
                g["lr"] = lr_now if gi == 0 else lr_now * 2.0

            model.train()
            ep_end_rewards: list[float] = []
            t_roll0 = time.time()
            ep_len_track = np.zeros(num_envs, dtype=np.float32)
            for t in range(T):
                u, s, o = stack_obs(obs)
                st_in = states
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    out = model(u, s, o, st_in)
                    cand_n = o[:, :, 0:2]
                    act, logp_joint, recs = sample_budget_actions(out, cand_n, deterministic=False, cat_temp=cat_temp)
                    logp_slots, _ = budget_logp_slots(out, act, cat_temp=cat_temp)
                    vals = out["value"].float().squeeze(-1)
                    z_cur = out["z"].float()
                    st_next = out["state_out"].detach()
                    states = st_next

                slot = (t * num_envs)
                u_arr[slot:slot + num_envs] = u.cpu().numpy()
                s_arr[slot:slot + num_envs] = s.cpu().numpy()
                o_arr[slot:slot + num_envs] = o.cpu().numpy()
                st_arr[slot:slot + num_envs] = st_in.detach().cpu().numpy()
                for k in act_keys:
                    act_arr[k][slot:slot + num_envs] = act[k].cpu().numpy()
                logp_old_arr[slot:slot + num_envs] = logp_slots.cpu().numpy()
                val_arr[slot:slot + num_envs] = vals.cpu().numpy()

                cmds = {}
                for i in range(num_envs):
                    ms = model_side[i]
                    opp_s = 1 - ms
                    cmds[i] = EnvStepCmd(
                        external={ms: recs[i]},
                        teacher=(opp_s,) if opp_kind[i] == "teacher" else (),
                        onnx=(opp_s,) if (opp_kind[i] == "pool" and pool_paths) else (),
                        steps=decision_seconds, threshold=0.5,
                    )
                rmap, step_errs = venv.step_subset_safe(cmds)
                if step_errs:
                    err_fp = open(out_dir / "failed_steps.jsonl", "a", encoding="utf-8")
                    for i, err_s in step_errs.items():
                        ms = model_side[i]
                        err_fp.write(json.dumps({"it": it, "t": t, "lane": i, "err": err_s,
                                                 "model_side": ms, "opp_kind": opp_kind[i],
                                                 "ticks_est": ep_counter[i] * 100000,
                                                 "recs": np.round(np.asarray(cmds[i].external[ms]), 3).tolist()},
                                                ensure_ascii=False) + "\n")
                    err_fp.close()

                next_obs_raw = [rmap[i].obs if i in rmap else obs[i] for i in range(num_envs)]

                # JEPA next-latent target with frozen EMA encoder before any auto-reset
                un = torch.from_numpy(np.stack([ob.unit_feat for ob in next_obs_raw])).to(device)
                sn = torch.from_numpy(np.stack([next_obs_raw[i].slots_for_side(model_side[i]) for i in range(num_envs)])).to(device)
                on = torch.from_numpy(np.stack([ob.obj_feat for ob in next_obs_raw])).to(device)
                with torch.no_grad():
                    z_tgt = ema.encode_z(un, sn, on, st_next)
                z_tgt_arr[slot:slot + num_envs] = z_tgt.cpu().numpy()

                for i in range(num_envs):
                    if i in step_errs:
                        rew_arr[t * num_envs + i] = 0.0
                        done_arr[t * num_envs + i] = 1.0
                        model_side[i] = 1 - model_side[i]
                        ep_counter[i] += 1
                        prev_losses[i] = [0, 0]
                        prev_fh[i] = [0.0, 0.0]
                        cfg_i = make_lane_cfg(i, ep_counter[i])
                        venv.envs[i].reset(cfg_i)
                        obs[i] = venv.envs[i].observe()
                        states[i] = 0
                        for k_key in list(loaded_pool_for_side):
                            if k_key // 10 == i:
                                loaded_pool_for_side.pop(k_key, None)
                        setup_lane_pool_opponent(i)
                        continue
                    res = rmap[i]
                    r = compute_lane_reward(res, model_side[i], prev_losses[i], prev_fh[i])
                    done = 1.0 if res.done else 0.0
                    rew_arr[t * num_envs + i] = r
                    done_arr[t * num_envs + i] = done
                    ep_rewards_running.append(r)
                    ep_len_track[i] += 1
                    l0, l1 = res.info.get("cumLosses") or prev_losses[i]
                    prev_losses[i] = [l0, l1]
                    prev_fh[i] = list(res.info.get("favHoldHours") or prev_fh[i])
                    if res.done:
                        ep_end_rewards.append(float(r))
                        model_side[i] = 1 - model_side[i]
                        ep_counter[i] += 1
                        prev_losses[i] = [0, 0]
                        prev_fh[i] = [0.0, 0.0]
                        cfg_i = make_lane_cfg(i, ep_counter[i])
                        venv.envs[i].reset(cfg_i)
                        obs[i] = venv.envs[i].observe()
                        states[i] = 0
                        # Refresh pool opponent choice for new episode
                        setup_lane_pool_opponent(i)
                    else:
                        obs[i] = res.obs

            # Bootstrap value for continuing episodes
            ub, sb, ob = stack_obs(obs)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                last_val = model(ub, sb, ob, states)["value"].float().squeeze(-1).cpu().numpy()

            # GAE
            adv = np.zeros(N, dtype=np.float32)
            last_gae = np.zeros(num_envs, dtype=np.float32)
            for t in reversed(range(T)):
                sl = slice(t * num_envs, (t + 1) * num_envs)
                v_t = val_arr[sl]
                nonterm = 1.0 - done_arr[sl]
                next_v = last_val if t == T - 1 else val_arr[(t + 1) * num_envs:(t + 2) * num_envs]
                delta = rew_arr[sl] + gamma * next_v * nonterm - v_t
                last_gae = delta + gamma * lam * nonterm * last_gae
                adv[sl] = last_gae
            ret_arr = adv + val_arr
            adv_t_all = torch.from_numpy(adv).to(device)
            adv_t_all = (adv_t_all - adv_t_all.mean()) / (adv_t_all.std() + 1e-8)
            ret_t_all = torch.from_numpy(ret_arr).to(device)
            logp_old_slots_t = torch.from_numpy(logp_old_arr).to(device)
            rew_t_all = torch.from_numpy(rew_arr).to(device)
            done_t_all = torch.from_numpy(done_arr).to(device)
            st_t_all = torch.from_numpy(st_arr).to(device)

            pg_losses, v_losses, ent_losses, kls, jepa_losses = [], [], [], [], []
            opt_steps_per_iter = int(cfg.get("opt_steps_per_iter", 2))
            # Fixed probe batch to measure REALIZED policy KL after each accumulated full-batch optimizer step
            probe_n = min(60, N)
            u_pr = torch.from_numpy(u_arr[:probe_n]).to(device)
            s_pr = torch.from_numpy(s_arr[:probe_n]).to(device)
            o_pr = torch.from_numpy(o_arr[:probe_n]).to(device)
            st_pr = st_t_all[:probe_n]
            act_pr = {k: torch.from_numpy(act_arr[k][:probe_n]).to(device) for k in act_keys}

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
                    logratio_k = lp_slots_new - logp_old_slots_t[idx_t]
                    ratio_k = logratio_k.exp()
                    adv_mb = adv_t_all[idx_t].unsqueeze(-1)
                    surr1 = ratio_k * adv_mb
                    surr2 = ratio_k.clamp(1 - clip_eps, 1 + clip_eps) * adv_mb
                    pg_loss = -torch.min(surr1, surr2).mean()
                    v_pred = model.value_head(out_mb["z"].float().detach()).squeeze(-1)
                    v_loss = F.smooth_l1_loss(v_pred, ret_t_all[idx_t])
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
                lr_pr = lp_pr - logp_old_slots_t[:probe_n]
                kl_real = float((((lr_pr.exp() - 1.0) - lr_pr).mean()).detach())
                kls.append(kl_real)
                if kl_real > target_kl:
                    break

            rec = {
                "iter": it, "wall_s": round(time.time() - t_start, 1), "rollout_wall_s": round(time.time() - t_roll0, 1),
                "lr": lr_now, "pg_loss": round(float(sum(pg_losses)), 4), "v_loss": round(float(sum(v_losses)), 4),
                "entropy": round(float(sum(ent_losses) / max(1, len(kls) * math.ceil(N / mb_size))), 3), "approx_kl": round(float(kls[-1]), 5),
                "jepa_mse": round(float(sum(jepa_losses) / max(1, len(kls) * math.ceil(N / mb_size))), 4),
                "kls_list": [round(float(x), 4) for x in kls],
                "mean_step_reward": round(float(np.mean(rew_arr)), 4),
                "episodes_ended": len(ep_end_rewards), "done_frac": round(float(np.mean(done_arr)), 4),
                "model_side_now": model_side,
            }

            # Refresh self-play pool and save periodic checkpoint
            if it % save_every == 0 or it == max_iters:
                ck_path = out_dir / f"ckpt_iter_{it:03d}.pt"
                save_budget_ckpt(ck_path, model, model_cfg, it * T, cfg)
                candidate_ckpts.append(str(ck_path))
                pool_onnx = pool_onnx_dir / f"snap_{it:03d}.onnx"
                export_budget_onnx(str(ck_path), pool_onnx, int8=False)
                pool_paths.append(str(pool_onnx))
                pool_paths = pool_paths[-4:]
                loaded_pool_for_side.clear()  # allow reload for lanes on next episode reset
                for i in range(num_envs):
                    setup_lane_pool_opponent(i)

            # Periodic fast closed-loop evaluation vs teacher on the EXISTING venv (avoids doubling C# process count)
            if it % eval_every == 0 or it == max_iters:
                try:
                    model.eval()
                    ev = evaluate_budget_model(
                        model, opponents=(0,), games_per_opponent=num_envs, num_envs=num_envs,
                        max_seconds=int(cfg.get("eval_max_seconds", 14400)), decision_seconds=300, win_hold_seconds=21600,
                        loss_share_win=0.30, seed_base=61000, threshold=0.5, cmd_budget=K, device=device,
                        venv=venv,
                    )
                    s0 = ev["per_opponent"]["script:0"]
                    sc = round(s0["score_rate"] - 0.5 * s0["mean_own_loss_share"], 5)
                    rec["periodic_eval"] = {k: s0[k] for k in ("games", "wins", "losses", "worker_errors", "win_rate", "score_rate", "mean_game_hours", "mean_own_loss_share", "max_orders_seen", "finish_reasons") if k in s0}
                    if sc > best_score:
                        best_score = sc
                        save_budget_ckpt(best_ckpt, model, model_cfg, it * T, cfg)
                        candidate_ckpts.append(str(out_dir / f"best_at_iter_{it:03d}.pt"))
                        save_budget_ckpt(candidate_ckpts[-1], model, model_cfg, it * T, cfg)
                    eval_fp.write(json.dumps({"iter": it, "score": sc, "best_score": round(best_score, 5), **rec["periodic_eval"]}, ensure_ascii=False) + "\n")
                    eval_fp.flush()
                except Exception as e:
                    rec["periodic_eval_error"] = repr(e)
                finally:
                    # Rebuild fresh persistent training lanes after evaluation reuse of venv
                    obs = venv.reset([make_lane_cfg(i, ep_counter[i] + 1000 * it) for i in range(num_envs)])
                    states = model.initial_state(num_envs, device)
                    prev_losses = [[0, 0] for _ in range(num_envs)]
                    prev_fh = [[0.0, 0.0] for _ in range(num_envs)]
                    loaded_pool_for_side.clear()
                    for i in range(num_envs):
                        setup_lane_pool_opponent(i)
                    model.train()

            save_budget_ckpt(last_ckpt, model, model_cfg, it * T, cfg)
            history.append(rec)
            log_fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
            log_fp.flush()
            print("PPO_ITER " + json.dumps(rec, ensure_ascii=False), flush=True)

        model.eval()
        final_model_path = str(out_dir / "final_model.pt")
        save_budget_ckpt(final_model_path, model, model_cfg, len(history) * T, cfg)
        candidate_ckpts.append(final_model_path)

        return {
            "done": True, "iterations_done": len(history), "wall_s": round(time.time() - t_start, 1),
            "parameter_report": parameter_report_budget(model),
            "best_ckpt": best_ckpt, "last_ckpt": last_ckpt, "final_model": final_model_path,
            "candidate_ckpts": sorted(set(candidate_ckpts)), "best_score": best_score,
            "history": history,
        }
    finally:
        log_fp.close()
        eval_fp.close()
        venv.close()
