"""DAgger (Dataset Aggregation) trainer to fix closed-loop covariate shift after script BC.

Rolls out with a mixture of model and teacher actions, labels EVERY visited state with the
script teacher's labels for that exact state, and trains on a bounded rolling window.
Evaluates closed-loop against pre-declared usable criteria and stops early once usable.

User-triggered training script. --smoke runs a tiny 4-block plumbing check only.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .closed_loop_eval import evaluate_model_closed_loop
from .env import EnvStepCmd, VecHeadlessEnv, default_env_config, game_git_commit
from .inference import TorchPolicyRunner, sample_categorical
from .models import build_model, load_compatible_weights, parameter_report
from .protocol import cmd_xy_to_c_env
from .train_bc import bc_accuracy_metrics, bc_losses, save_checkpoint

FRONTLINE_ENV = {
    "mode": "free", "symmetricFrontline": True, "objectiveCount": 3,
    "winHoldSeconds": 180, "decisionSeconds": 60, "maxSeconds": 3600,
}


class RollingFrameWindow:
    """Fixed-size ring of recent labeled macro-frames; unit features stored as float16 to halve RAM."""

    def __init__(self, max_frames: int):
        self.max_frames = max_frames
        self.u: list[np.ndarray] = []
        self.s: list[np.ndarray] = []
        self.o: list[np.ndarray] = []
        self.t: list[np.ndarray] = []
        self.head = 0

    def append(self, u16: np.ndarray, s: np.ndarray, o: np.ndarray, t: np.ndarray) -> None:
        for i in range(u16.shape[0]):
            u = np.array(u16[i], dtype=np.float16, copy=True)
            si = np.array(s[i], dtype=np.float32, copy=True)
            oi = np.array(o[i], dtype=np.float32, copy=True)
            ti = np.array(t[i], dtype=np.float32, copy=True)
            if len(self.u) < self.max_frames:
                self.u.append(u); self.s.append(si); self.o.append(oi); self.t.append(ti)
            else:
                idx = self.head % self.max_frames
                self.u[idx] = u; self.s[idx] = si; self.o[idx] = oi; self.t[idx] = ti
            self.head += 1

    def __len__(self) -> int:
        return len(self.u)

    def sample_batch(self, bs: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        idx = rng.choice(len(self.u), size=bs, replace=len(self.u) < bs)
        u = np.stack([self.u[int(i)] for i in idx]).astype(np.float32)
        s = np.stack([self.s[int(i)] for i in idx])
        o = np.stack([self.o[int(i)] for i in idx])
        t = np.stack([self.t[int(i)] for i in idx])
        return u, s, o, t


def run_dagger(cfg: dict[str, Any], smoke: bool = False) -> dict[str, Any]:
    device = torch.device(cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    seed = int(cfg.get("seed", 2026))
    torch.manual_seed(seed)
    np_rng = np.random.default_rng(seed)

    init_ckpt = cfg.get("init_checkpoint")
    if init_ckpt:
        ck = torch.load(init_ckpt, map_location="cpu", weights_only=False)
        model_cfg = ck["model_config"]
        model = build_model(model_cfg).to(device)
        report_load = load_compatible_weights(model, ck["model_state"])
    else:
        model_cfg = cfg.get("model") or build_model({}).config
        model = build_model(model_cfg).to(device)
        report_load = {"copied": 0, "expanded": [], "skipped": []}

    rep = parameter_report(model)
    num_envs = int(cfg.get("num_envs", 12))
    batch_size = int(cfg.get("minibatch_size", 12))
    grad_per_block = int(cfg.get("grad_per_block", 3))
    max_blocks = 4 if smoke else int(cfg.get("max_blocks", 400))
    max_frames = int(cfg.get("window_frames", 240))
    window = RollingFrameWindow(max_frames)

    out_dir = Path(cfg.get("out_dir", str(Path(__file__).resolve().parents[1] / "runs" / "dagger_v1")))
    out_dir.mkdir(parents=True, exist_ok=True)
    log_fp = open(out_dir / "metrics.jsonl", "w", encoding="utf-8")

    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg.get("lr", 2.5e-4)), weight_decay=0.01)
    base_lr = float(cfg.get("lr", 2.5e-4))

    venv = VecHeadlessEnv(num_envs)
    t_start = time.time()
    best_score = -1e9
    best_ckpt = None
    best_usable = False
    best_info: dict[str, Any] = {}
    global_step = 0
    block = 0

    def reset_episode_configs(phase_seed_offset: int) -> tuple[list[dict[str, Any]], list[int]]:
        cfgs, sides = [], []
        for i in range(num_envs):
            learn_side = i % 2
            sides.append(learn_side)
            # Opponent on other side uses mixed script styles; this side's labels computed by its teacherStyle[learn_side]
            ts = [0, 0]
            ts[learn_side] = i % 3  # fixed labeler style per env across training (styles 0/1/2 balanced across pool)
            ts[1 - learn_side] = (i // 2) % 3
            c = default_env_config(
                seed=seed * 100 + phase_seed_offset + i,
                decisionSeconds=60, maxSeconds=3600, teacherStyles=ts,
            )
            c.update(FRONTLINE_ENV)
            c["seed"] = seed * 100 + phase_seed_offset + i
            cfgs.append(c)
        return cfgs, sides

    try:
        obs_list = venv.reset(reset_episode_configs(0)[0])
        learn_sides = [c_i % 2 for c_i in range(num_envs)]

        def evaluate_candidate(step_num: int, closed_seed_base: int = 61000) -> dict[str, Any]:
            from scripts.run_bc_ab import judge_usable

            model.eval()
            # Validation on shared cache if available
            val_res: dict[str, Any] = {}
            vp = Path(cfg.get("val_cache", str(Path(__file__).resolve().parents[1] / "runs" / "ab_frontline_geo" / "val_shared.npz")))
            if vp.exists():
                z = np.load(vp)
                u_a, s_a, o_a, t_a = z["u"], z["s"], z["o"], z["t"]
                accs = []
                with torch.no_grad():
                    for st0 in range(0, u_a.shape[0], 12):
                        accs.append(bc_accuracy_metrics(
                            model, torch.from_numpy(u_a[st0:st0+12].astype(np.float32)).to(device),
                            torch.from_numpy(s_a[st0:st0+12]).to(device),
                            torch.from_numpy(o_a[st0:st0+12]).to(device),
                            torch.from_numpy(t_a[st0:st0+12]).to(device),
                        ))
                val_res = {k: round(sum(a[k] for a in accs) / len(accs), 4) for k in accs[0]}
            closed = evaluate_model_closed_loop(
                model, opponents=("script:0", "script:1"), games_per_opponent=8, num_envs=8,
                max_seconds=2700, decision_seconds=60, seed_base=closed_seed_base, temperature=0.05,
                device=device,
            )
            # New-parameter model has obj_rel_proj: judge via shared criteria (val_target <=6 km etc.)
            u_res = judge_usable(val_res, closed)
            score = 0.5 * closed["per_opponent"].get("script:0", {}).get("score_rate", 0.0) + \
                0.5 * closed["per_opponent"].get("script:1", {}).get("score_rate", 0.0) + \
                (0.05 if u_res["usable"] else 0.0) + 0.2 * val_res.get("cmd_acc", 0.0)
            return {"val": val_res, "closed": closed, "usable": u_res, "score": score}

        while block < max_blocks:
            beta = float(cfg.get("beta_start", 0.45)) - (float(cfg.get("beta_start", 0.45)) - float(cfg.get("beta_end", 0.1))) * min(1.0, block / max(1, max_blocks * 0.6))
            # Collect one macro batch of model-visited states with mixture roll-in; labels from current obs teacher
            u16 = np.stack([o.unit_feat.astype(np.float16) for o in obs_list])
            s_arr = np.stack([obs_list[i].slots_for_side(learn_sides[i]) for i in range(num_envs)])
            o_arr = np.stack([obs_list[i].obj_feat for i in range(num_envs)])
            t_arr = np.stack([obs_list[i].teacher_for_side(learn_sides[i]) for i in range(num_envs)])
            window.append(u16, s_arr, o_arr, t_arr)

            # Model forward on current observations to choose its action for roll-in mixture
            model.eval()
            with torch.no_grad():
                ub = torch.from_numpy(np.stack([obs_list[i].unit_feat for i in range(num_envs)])).to(device)
                sb = torch.from_numpy(s_arr).to(device)
                ob = torch.from_numpy(o_arr).to(device)
                out_m = model(ub, sb, ob, model.initial_state(num_envs, device))
                m_cmd = sample_categorical(out_m["cmd_logits"], float(cfg.get("rollout_temp", 0.15))).cpu().numpy()
                m_xy = out_m["target_xy"].cpu().numpy()

            step_cmds: list[EnvStepCmd] = []
            for i in range(num_envs):
                ls = learn_sides[i]
                # Per-slot Bernoulli mixture: teacher executes with prob beta, model otherwise
                use_t = np_rng.random(m_cmd[i].shape) < beta
                exec_cmd = np.where(use_t, t_arr[i, :, 0].astype(np.int64), m_cmd[i])
                exec_xy = np.where(use_t[:, None], t_arr[i, :, 1:3], m_xy[i])
                act = cmd_xy_to_c_env(exec_cmd, exec_xy)
                # Opponent driven by its script teacher on opposite side via C# teacher flag
                # teacherStyles on worker side for opponent was set in reset; keep consistent for rollout.
                step_cmds.append(EnvStepCmd(external={ls: act}, teacher=(1 - ls,), steps=60))

            res_list = venv.step(step_cmds)
            obs_next = []
            for i, res in enumerate(res_list):
                if res.done:
                    cfg_new = default_env_config(seed=seed * 100 + 500000 + block * 17 + i)
                    cfg_new.update(FRONTLINE_ENV)
                    # preserve teacher style pairing for this env
                    cfg_new["teacherStyles"] = cfg_opp_style_for_idx(cfg, block, i)
                    venv.envs[i].reset(cfg_new)
                    obs_next.append(venv.envs[i].observe())
                else:
                    obs_next.append(res.obs)
            obs_list = obs_next

            # Supervised updates on rolling window of DAgger-labeled visited states
            model.train()
            lr_now = base_lr * (0.5 + 0.5 * max(0.0, math.cos(math.pi * block / max(1, max_blocks))))
            for g in opt.param_groups:
                g["lr"] = lr_now
            step_loss_acc, target_loss_acc, cmd_ce_acc = 0.0, 0.0, 0.0
            n_upd = grad_per_block if len(window) >= batch_size else 0
            for _ in range(n_upd):
                bu, bs, bo, bt = window.sample_batch(batch_size, np_rng)
                u_t = torch.from_numpy(bu).to(device, non_blocking=True)
                s_t = torch.from_numpy(bs).to(device, non_blocking=True)
                o_t = torch.from_numpy(bo).to(device, non_blocking=True)
                t_t = torch.from_numpy(bt).to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    out = model(u_t, s_t, o_t, model.initial_state(len(bu), device))
                    losses = bc_losses(model, out, t_t, s_t, None, keep_weight=float(cfg.get("keep_weight", 1.0)),
                                       label_smoothing=0.03, w_target=float(cfg.get("w_target", 0.2)))
                losses["loss"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                global_step += 1
                step_loss_acc += float(losses["loss"].detach())
                cmd_ce_acc += float(losses["cmd_ce"])
                target_loss_acc += float(losses["target_loss"])

            block += 1
            log_fp.write(json.dumps({
                "block": block, "updates": global_step, "wall_s": round(time.time() - t_start, 1),
                "beta": round(beta, 3), "loss": round(step_loss_acc / max(1, n_upd), 5),
                "cmd_ce": round(cmd_ce_acc / max(1, n_upd), 5), "target_loss": round(target_loss_acc / max(1, n_upd), 5),
            }) + "\n")
            log_fp.flush()

            if block % int(cfg.get("eval_every_blocks", 20)) == 0 or block == max_blocks:
                ev = evaluate_candidate(global_step)
                ev_rec = {"block": block, "step": global_step, "wall_s": round(time.time() - t_start, 1),
                          "val": ev["val"], "closed_overall": ev["closed"]["overall"],
                          "closed_per_opp": {k: {"score_rate": v["score_rate"], "wins": v["wins"], "draws": v["draws"], "losses": v["losses"]}
                                             for k, v in ev["closed"]["per_opponent"].items()},
                          "usable": ev["usable"], "score": ev["score"]}
                print("DAGGER_EVAL " + json.dumps(ev_rec, ensure_ascii=False), flush=True)
                (out_dir / "status.json").write_text(json.dumps({
                    "block": block, "updates": global_step, "wall_s": round(time.time() - t_start, 1),
                    "latest_eval": ev_rec, "best_ckpt_so_far": best_ckpt, "best_score_so_far": best_score,
                    "best_usable_so_far": best_usable,
                }, ensure_ascii=False, indent=2), encoding="utf-8")
                if ev["score"] > best_score:
                    best_score = ev["score"]
                    best_ckpt = str(out_dir / "best.pt")
                    best_usable = ev["usable"]["usable"]
                    best_info = ev_rec
                    save_checkpoint(Path(best_ckpt), model, model_cfg, opt, global_step, cfg)
                save_checkpoint(out_dir / "ckpt_last.pt", model, model_cfg, opt, global_step, cfg)
                if ev["usable"]["usable"]:
                    best_ckpt = str(out_dir / "best.pt")
                    break

        save_checkpoint(out_dir / "ckpt_last.pt", model, model_cfg, opt, global_step, cfg)
        return {"done": True, "blocks": block, "updates": global_step, "wall_s": round(time.time() - t_start, 1),
                "best_ckpt": best_ckpt, "best_usable_on_selection": best_usable, "best_info": best_info,
                "parameter_report": rep}
    finally:
        log_fp.close()
        venv.close()


def cfg_opp_style_for_idx(cfg: dict[str, Any], block: int, i: int) -> list[int]:
    learn_side = i % 2
    ts = [0, 0]
    ts[learn_side] = i % 3
    ts[1 - learn_side] = (i // 2) % 3
    return ts


def main() -> None:
    ap = argparse.ArgumentParser(description="DAgger trainer for closed-loop covariate shift")
    ap.add_argument("--init-checkpoint", default=None)
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parents[1] / "runs" / "dagger_v1"))
    ap.add_argument("--max-blocks", type=int, default=400)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    cfg = {"init_checkpoint": args.init_checkpoint, "out_dir": args.out_dir, "max_blocks": args.max_blocks, "lr": args.lr}
    res = run_dagger(cfg, smoke=args.smoke)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
