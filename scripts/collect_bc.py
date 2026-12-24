"""Optional offline demonstration collection to compressed shards (bounded disk usage).

Default behavior when user invokes it: collect N decision samples per parallel worker and write
zstd-compressed float16 shards, evicting oldest shards above --max-gb. Does not train.

Example (user-triggered only):
  python scripts/collect_bc.py --num-envs 4 --steps-per-env 16 --out data/bc_demo --max-gb 5
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fulda_ai.datasets import ShardWriter  # noqa: E402
from fulda_ai.env import EnvStepCmd, VecHeadlessEnv, default_env_config, game_git_commit  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-envs", type=int, default=4)
    ap.add_argument("--steps-per-env", type=int, default=16)
    ap.add_argument("--out", type=str, default=str(ROOT / "data" / "bc_demo"))
    ap.add_argument("--max-gb", type=float, default=10.0)
    ap.add_argument("--decision-seconds", type=int, default=60)
    args = ap.parse_args()

    writer = ShardWriter(args.out, max_records_per_shard=8, max_total_gb=args.max_gb)
    rules_hash = "unknown"
    with VecHeadlessEnv(args.num_envs) as venv:
        cfgs = [default_env_config(seed=100 + i, decisionSeconds=args.decision_seconds,
                                   maxSeconds=args.decision_seconds * (args.steps_per_env + 5),
                                   teacherStyles=[i % 3, (i + 1) % 3]) for i in range(args.num_envs)]
        # Get authoritative rules_hash from worker reset response via direct env handle
        for i, e in enumerate(venv.envs):
            h, _ = e.reset(cfgs[i])
            rules_hash = h.get("rulesHash", "unknown")
            break
        obs_list = venv.reset(cfgs)
        sides = [i % 2 for i in range(args.num_envs)]
        done_steps = 0
        while done_steps < args.steps_per_env:
            for i, obs in enumerate(obs_list):
                writer.append(obs, side=sides[i], rules_hash=rules_hash,
                              extra_meta={"side": sides[i], "ticks": obs.meta["ticks"], "game_commit": game_git_commit()})
            done_steps += 1
            cmds = []
            for i, obs in enumerate(obs_list):
                side = sides[i]
                t = obs.teacher_for_side(side).copy()
                t[:, 3] = (t[:, 0] == 5).astype("float32")
                cmds.append(EnvStepCmd(external={side: t}, steps=args.decision_seconds))
            obs_list = [r.obs for r in venv.step(cmds)]
    writer.close()
    print(f"shards written to {args.out} (budget {args.max_gb} GB enforced)")


if __name__ == "__main__":
    main()
