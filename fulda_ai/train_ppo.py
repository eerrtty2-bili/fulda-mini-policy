"""Self-play / opponent-pool PPO for Scheme C policy (cmd categorical + target_xy Gaussian).

Prepared infrastructure. Does NOT run unless explicitly invoked.
Use --dry-run to verify PPO math and loss shapes on a small synthetic rollout buffer.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .env import EnvStepCmd, VecHeadlessEnv, default_env_config, game_git_commit
from .inference import sample_categorical
from .models import build_model, load_compatible_weights, make_config, parameter_report
from .protocol import DEFAULT_GRID, cmd_xy_to_c_env
from .train_bc import save_checkpoint


def xy_policy_distribution(xy_mean: torch.Tensor, log_std: torch.Tensor | float) -> torch.distributions.Normal:
    if isinstance(log_std, torch.Tensor):
        std = log_std.clamp(-5.0, -0.5).exp()
    else:
        std = torch.full_like(xy_mean, float(log_std)).exp()
    return torch.distributions.Normal(xy_mean, std)


class RolloutBuffer:
    def __init__(self, T: int, E: int, M: int, n: int, o: int, fu: int, fs: int, fo: int, state_dim: int,
                 device: torch.device):
        self.T, self.E, self.M = T, E, M
        self.device = device
        self.unit = torch.zeros((T, E, n, fu), dtype=torch.float32)
        self.slot = torch.zeros((T, E, M, fs), dtype=torch.float32)
        self.obj = torch.zeros((T, E, o, fo), dtype=torch.float32)
        self.state = torch.zeros((T, E, state_dim), dtype=torch.float32)
        self.cmd = torch.zeros((T, E, M), dtype=torch.int64)
        self.xy = torch.zeros((T, E, M, 2), dtype=torch.float32)
        self.logp = torch.zeros((T, E), dtype=torch.float32)
        self.value = torch.zeros((T, E), dtype=torch.float32)
        self.reward = torch.zeros((T, E), dtype=torch.float32)
        self.done = torch.zeros((T, E), dtype=torch.float32)

    def compute_gae(self, last_value: torch.Tensor, gamma: float, lam: float) -> tuple[torch.Tensor, torch.Tensor]:
        advantages = torch.zeros_like(self.reward)
        lastgae = torch.zeros(self.E)
        for t in reversed(range(self.T)):
            nonterminal = 1.0 - self.done[t]
            nextv = last_value if t == self.T - 1 else self.value[t + 1]
            delta = self.reward[t] + gamma * nextv * nonterminal - self.value[t]
            lastgae = delta + gamma * lam * nonterminal * lastgae
            advantages[t] = lastgae
        returns = advantages + self.value
        a_flat = advantages.reshape(-1)
        return (a_flat - a_flat.mean()) / a_flat.std().clamp_min(1e-6), returns.reshape(-1)

    def ppo_minibatch_loss(self, model, log_std_param: torch.nn.Parameter, batch_idx: torch.Tensor,
                           adv_flat: torch.Tensor, ret_flat: torch.Tensor, clip_eps: float,
                           entropy_coef: float, value_coef: float, xy_std_init: float) -> dict[str, torch.Tensor]:
        t_idx, e_idx = batch_idx // self.E, batch_idx % self.E
        dev = next(model.parameters()).device
        out = model(self.unit[t_idx, e_idx].to(dev), self.slot[t_idx, e_idx].to(dev),
                    self.obj[t_idx, e_idx].to(dev), self.state[t_idx, e_idx].to(dev))
        cmd_act = self.cmd[t_idx, e_idx].to(dev)
        xy_act = self.xy[t_idx, e_idx].to(dev)
        cd = torch.distributions.Categorical(logits=out["cmd_logits"])
        nd = xy_policy_distribution(out["target_xy"], log_std_param)
        is_pos = ((cmd_act == 1) | (cmd_act == 2) | (cmd_act == 5)).float()
        logp = (cd.log_prob(cmd_act).sum(1) / self.M) + (nd.log_prob(xy_act).sum(-1) * is_pos).sum(1) / self.M
        old_logp = self.logp.reshape(-1)[batch_idx].to(dev)
        adv = adv_flat[batch_idx].to(dev)
        ret = ret_flat[batch_idx].to(dev)
        ratio = torch.exp(logp - old_logp)
        policy_loss = -torch.min(ratio * adv, torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * adv).mean()
        value_loss = (out["value"].squeeze(-1) - ret).pow(2).mean()
        ent = cd.entropy().mean() + 0.1 * (nd.entropy().sum(-1) * is_pos).sum(1).div(self.M).mean()
        total = policy_loss + value_coef * value_loss - entropy_coef * ent
        return {
            "loss": total, "policy_loss": policy_loss.detach(), "value_loss": value_loss.detach(),
            "entropy": ent.detach(), "approx_kl": (old_logp - logp).mean().detach(),
        }


def run_ppo(cfg: dict[str, Any], dry_run: bool = False) -> dict[str, Any]:
    device = torch.device(cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(int(cfg.get("seed", 7)))
    model_cfg = cfg.get("model") or make_config(cfg.get("preset", "c_base"))
    model = build_model(model_cfg).to(device)
    if cfg.get("init_checkpoint"):
        ckpt = torch.load(cfg["init_checkpoint"], map_location="cpu", weights_only=False)
        load_compatible_weights(model, ckpt["model_state"])
    rep = parameter_report(model)
    T, E, M = int(cfg.get("rollout_steps", 32)), int(cfg.get("num_envs", 8)), 200

    if dry_run:
        log_std_param = torch.nn.Parameter(torch.full((1,), float(np.log(0.015)), device=device))
        buf = RolloutBuffer(4, 4, 200, 2048, 3, model_cfg["unit_feat_dim"], model_cfg["slot_feat_dim"],
                            model_cfg["obj_feat_dim"], model.state_dim, torch.device("cpu"))
        model.eval()
        with torch.no_grad():
            for t in range(4):
                u = torch.randn(4, 2048, model_cfg["unit_feat_dim"], device=device)
                s = torch.randn(4, 200, model_cfg["slot_feat_dim"], device=device)
                o = torch.randn(4, 3, model_cfg["obj_feat_dim"], device=device)
                st = model.initial_state(4, device)
                out = model(u, s, o, st)
                cd = torch.distributions.Categorical(logits=out["cmd_logits"])
                nd = xy_policy_distribution(out["target_xy"], log_std_param)
                ca, ya = cd.sample(), nd.sample()
                is_pos = ((ca == 1) | (ca == 2) | (ca == 5)).float()
                lp = cd.log_prob(ca).sum(1) / 200 + (nd.log_prob(ya).sum(-1) * is_pos).sum(1) / 200
                buf.unit[t], buf.slot[t], buf.obj[t] = u.cpu(), s.cpu(), o.cpu()
                buf.cmd[t], buf.xy[t], buf.logp[t] = ca.cpu(), ya.cpu(), lp.cpu()
                buf.value[t] = out["value"].cpu().squeeze(-1)
                buf.reward[t] = torch.randn(4) * 0.1
        adv, ret = buf.compute_gae(torch.zeros(4), 0.99, 0.95)
        losses = buf.ppo_minibatch_loss(model, log_std_param, torch.arange(8), adv, ret, 0.2, 0.01, 0.5, 0.015)
        return {"dry_run": True, "parameter_report": rep,
                "ppo_loss_values": {k: round(float(v.detach()), 5) for k, v in losses.items()}}

    # Full environment rollout loop (user-triggered only)
    xy_std_init = float(cfg.get("xy_std", 0.015))
    log_std_param = torch.nn.Parameter(torch.full((1,), float(np.log(xy_std_init)), device=device))
    venv = VecHeadlessEnv(E)
    out_dir = Path(cfg.get("out_dir", str(Path(__file__).resolve().parents[1] / "runs" / "ppo")))
    out_dir.mkdir(parents=True, exist_ok=True)
    log_fp = open(out_dir / "metrics.jsonl", "a", encoding="utf-8")
    opt = torch.optim.AdamW(list(model.parameters()) + [log_std_param], lr=float(cfg.get("lr", 2e-4)), weight_decay=0.01)
    opponent_pool_dir = Path(cfg.get("opponent_pool_dir", out_dir / "pool"))
    opponent_pool_dir.mkdir(parents=True, exist_ok=True)
    opp_types = cfg.get("opponent_types", ["script:0", "script:1", "script:2", "builtin", "self_past"])
    gamma, lam, clip_eps = float(cfg.get("gamma", 0.995)), float(cfg.get("gae_lambda", 0.95)), float(cfg.get("clip_eps", 0.2))
    epochs, minibatch_steps = int(cfg.get("ppo_epochs", 3)), int(cfg.get("ppo_minibatch_steps", 4))
    max_updates, total_updates, global_step = int(cfg.get("max_updates", 1000)), 0, 0
    t_start = time.time()

    try:
        while total_updates < max_updates:
            opp_choices = [opp_types[i % len(opp_types)] for i in range(E)]
            learn_sides = [i % 2 for i in range(E)]
            reset_cfgs = []
            for i in range(E):
                opp, ls = opp_choices[i], learn_sides[i]
                opp_side = 1 - ls
                ts, bs = [0, 0], [False, False]
                if opp.startswith("script:"):
                    ts[opp_side] = int(opp.split(":")[1])
                elif opp == "builtin":
                    bs[opp_side] = True
                ci = default_env_config(
                    scenarioId=cfg.get("scenario_id", "mass-corridor"),
                    seed=int(torch.randint(0, 10_000_000, (1,)).item()),
                    decisionSeconds=int(cfg.get("decision_seconds", 60)),
                    maxSeconds=int(cfg.get("max_seconds", 3600)),
                    teacherStyles=ts, builtinSides=bs,
                )
                ci.update(cfg.get("env_overrides", {}))
                ci["teacherStyles"] = ts
                ci["builtinSides"] = bs
                ci["reward"] = cfg.get("reward_weights", ci["reward"])
                reset_cfgs.append(ci)
            obs_list = venv.reset(reset_cfgs)
            rollout_states = model.initial_state(E, device)
            past_runners: dict[str, Any] = {}
            buf = RolloutBuffer(T, E, M, obs_list[0].unit_feat.shape[0], obs_list[0].obj_feat.shape[0],
                                model_cfg["unit_feat_dim"], model_cfg["slot_feat_dim"], model_cfg["obj_feat_dim"],
                                model.state_dim, torch.device("cpu"))
            model.eval()
            for t in range(T):
                u_t = torch.from_numpy(np.stack([obs_list[i].unit_feat for i in range(E)])).to(device)
                s_t = torch.from_numpy(np.stack([obs_list[i].slots_for_side(learn_sides[i]) for i in range(E)])).to(device)
                o_t = torch.from_numpy(np.stack([obs_list[i].obj_feat for i in range(E)])).to(device)
                st_t = rollout_states
                with torch.no_grad():
                    out = model(u_t, s_t, o_t, st_t)
                    cd = torch.distributions.Categorical(logits=out["cmd_logits"])
                    nd = xy_policy_distribution(out["target_xy"], log_std_param)
                    ca, ya = cd.sample(), nd.sample()
                    is_pos = ((ca == 1) | (ca == 2) | (ca == 5)).float()
                    logp = cd.log_prob(ca).sum(1) / M + (nd.log_prob(ya).sum(-1) * is_pos).sum(1) / M
                    val = out["value"].squeeze(1)
                    rollout_states = out["state_out"].detach()

                step_cmds: list[EnvStepCmd] = []
                for i in range(E):
                    opp, ls = opp_choices[i], learn_sides[i]
                    opp_side = 1 - ls
                    ext = {ls: cmd_xy_to_c_env(ca[i].cpu().numpy(), ya[i].clamp(0, 1).cpu().numpy())}
                    teacher_sides = []
                    if opp.startswith("script:"):
                        teacher_sides.append(opp_side)
                    elif opp == "builtin":
                        pass
                    elif opp.startswith("ckpt:") or opp == "self_past":
                        path = opp[5:] if opp.startswith("ckpt:") else ""
                        if not path:
                            cks = sorted(opponent_pool_dir.glob("ckpt_*.pt"))
                            path = str(cks[i % len(cks)]) if cks else ""
                        if path and Path(path).exists():
                            from .models import build_model as _bm
                            if path not in past_runners:
                                ck = torch.load(path, map_location="cpu", weights_only=False)
                                pm = _bm(ck["model_config"]); pm.load_state_dict(ck["model_state"]); pm.to(device).eval()
                                for p in pm.parameters():
                                    p.requires_grad_(False)
                                past_runners[path] = pm
                            pm = past_runners[path]
                            with torch.no_grad():
                                po = pm(torch.from_numpy(obs_list[i].unit_feat[None]).to(device),
                                        torch.from_numpy(obs_list[i].slots_for_side(opp_side)[None]).to(device),
                                        torch.from_numpy(obs_list[i].obj_feat[None]).to(device), pm.initial_state(1, device))
                                oc = sample_categorical(po["cmd_logits"], 0.6)[0].cpu().numpy()
                                oxy = po["target_xy"][0].cpu().numpy()
                            ext[opp_side] = cmd_xy_to_c_env(oc, oxy)
                        else:
                            teacher_sides.append(opp_side)
                    step_cmds.append(EnvStepCmd(external=ext, teacher=tuple(teacher_sides),
                                                steps=int(cfg.get("decision_seconds", 60))))
                results = venv.step(step_cmds)
                for i in range(E):
                    buf.reward[t, i] = results[i].rewards[learn_sides[i]] / float(cfg.get("reward_scale", 10.0))
                    buf.done[t, i] = float(results[i].done)
                    if results[i].done:
                        rollout_states[i].zero_()
                buf.unit[t], buf.slot[t], buf.obj[t] = u_t.cpu(), s_t.cpu(), o_t.cpu()
                buf.state[t] = st_t.cpu(); buf.cmd[t] = ca.cpu(); buf.xy[t] = ya.cpu()
                buf.logp[t], buf.value[t] = logp.cpu(), val.cpu()
                global_step += E
                obs_list = []
                for i, res in enumerate(results):
                    if res.done:
                        venv.envs[i].reset(reset_cfgs[i])
                        obs_list.append(venv.envs[i].observe())
                    else:
                        obs_list.append(res.obs)

            with torch.no_grad():
                u_last = torch.from_numpy(np.stack([obs_list[i].unit_feat for i in range(E)])).to(device)
                s_last = torch.from_numpy(np.stack([obs_list[i].slots_for_side(learn_sides[i]) for i in range(E)])).to(device)
                o_last = torch.from_numpy(np.stack([obs_list[i].obj_feat for i in range(E)])).to(device)
                last_v = model(u_last, s_last, o_last, rollout_states)["value"].squeeze(1).cpu()
            adv, ret = buf.compute_gae(last_v, gamma, lam)
            model.train()
            mean_kl = 0.0
            for _ in range(epochs):
                perm = torch.randperm(T * E)
                for start in range(0, T * E, minibatch_steps):
                    idx = perm[start:start + minibatch_steps]
                    losses = buf.ppo_minibatch_loss(model, log_std_param, idx, adv, ret, clip_eps,
                                                    float(cfg.get("entropy_coef", 0.01)), float(cfg.get("value_coef", 0.5)), xy_std_init)
                    if float(losses["approx_kl"]) > float(cfg.get("target_kl", 0.03)) * 2.5:
                        break
                    opt.zero_grad(set_to_none=True)
                    losses["loss"].backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    mean_kl = float(losses["approx_kl"])
            total_updates += 1
            if total_updates % int(cfg.get("save_every", 5)) == 0:
                ckpt_path = out_dir / f"ckpt_{total_updates:06d}.pt"
                save_checkpoint(ckpt_path, model, model_cfg, opt, total_updates, cfg)
                pool_path = opponent_pool_dir / f"ckpt_{int(time.time())}_{total_updates:06d}.pt"
                save_checkpoint(pool_path, model, model_cfg, opt, total_updates, cfg)
                snaps = sorted(opponent_pool_dir.glob("ckpt_*.pt"))
                for old in snaps[:-12]:
                    old.unlink()
            rec = {"update": total_updates, "env_steps": global_step, "wall_s": round(time.time() - t_start, 2),
                   "reward_mean": round(float(buf.reward.sum(0).mean()), 4),
                   "loss": round(float(losses["loss"]), 5), "policy_loss": round(float(losses["policy_loss"]), 5),
                   "value_loss": round(float(losses["value_loss"]), 5), "entropy": round(float(losses["entropy"]), 4),
                   "approx_kl": round(mean_kl, 5), "rules_game_commit": game_git_commit()}
            log_fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
            log_fp.flush()
        save_checkpoint(out_dir / "ckpt_last.pt", model, model_cfg, opt, total_updates, cfg)
        return {"done": True, "updates": total_updates}
    finally:
        log_fp.close()
        venv.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Scheme C self-play PPO trainer (not auto-run)")
    ap.add_argument("--config", type=str, default=None)
    ap.add_argument("--preset", type=str, default="c_base")
    ap.add_argument("--max-updates", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    cfg: dict[str, Any] = {}
    if args.config:
        import yaml
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
    cfg.setdefault("preset", args.preset)
    if args.max_updates is not None:
        cfg["max_updates"] = args.max_updates
    print(json.dumps(run_ppo(cfg, dry_run=args.dry_run), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
