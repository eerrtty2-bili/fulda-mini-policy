from __future__ import annotations
from .protocol import ObsBatch, SCHEMA_VERSION

import json
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import zstandard as zstd

from .env import EnvStepCmd, VecHeadlessEnv, game_git_commit


def trajectory_metadata(rules_hash: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    meta = {
        "schema_version": SCHEMA_VERSION,
        "rules_hash": rules_hash,
        "game_commit": game_git_commit(),
        "created_unix": int(time.time()),
    }
    if extra:
        meta.update(extra)
    return meta


class ShardWriter:
    """Compressed offline demonstration shards for small cached datasets.

    Note: each full-stream observation is ~22.4 MB raw; prefer streaming BC (stream_teacher_batches)
    for large-scale training so disk usage stays bounded.
    """

    def __init__(self, out_dir: str | Path, max_records_per_shard: int = 16, max_total_gb: float = 10.0):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.max_records = max_records_per_shard
        self.max_total_bytes = int(max_total_gb * (1024 ** 3))
        self._buf: list[tuple[dict[str, Any], np.ndarray, np.ndarray]] = []

    def append(self, obs: ObsBatch, side: int, rules_hash: str, extra_meta: dict[str, Any] | None = None) -> None:
        self._buf.append(({"rules_hash": rules_hash, **(extra_meta or {})},
                          obs.unit_feat.copy(), obs.slots_for_side(side).copy()))
        if len(self._buf) >= self.max_records:
            self.flush()

    def flush(self) -> Path | None:
        if not self._buf:
            return None
        idx = int(time.time() * 1000) % 1000000000
        path = self.out_dir / f"shard_{idx:09d}_{len(list(self.out_dir.glob('*.zst'))):05d}.zst"
        meta = trajectory_metadata(
            self._buf[0][0]["rules_hash"],
            extra={"count": len(self._buf), "samples": [b[0] for b in self._buf]},
        )
        jb = json.dumps(meta, ensure_ascii=False).encode("utf-8")
        cctx = zstd.ZstdCompressor(level=1)
        with open(path, "wb") as f:
            # Per record: [4B meta len][4B raw float16 byte len][meta][zstd-compressed float16 records]
            rec_bytes = b"".join(
                b[1].astype(np.float16).tobytes() + b[2].astype(np.float16).tobytes() for b in self._buf
            )
            rec_len = len(rec_bytes)
            comp = cctx.compress(rec_bytes)
            f.write(len(jb).to_bytes(4, "little") + rec_len.to_bytes(4, "little") + jb + comp)
        self._buf.clear()
        self._enforce_budget()
        return path

    def _enforce_budget(self) -> None:
        shards = sorted(self.out_dir.glob("*.zst"), key=lambda p: p.stat().st_mtime)
        total = sum(p.stat().st_size for p in shards)
        while shards and total > self.max_total_bytes:
            oldest = shards.pop(0)
            total -= oldest.stat().st_size
            oldest.unlink()

    def close(self) -> None:
        self.flush()


def stream_teacher_batches(
    venv: VecHeadlessEnv,
    reset_configs: list[dict[str, Any]],
    steps_per_decision: int = 60,
    rules_hashes: list[str] | None = None,
) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]]:
    """Yields stacked per-decision arrays:
      unit [E,N,Fu], slot [E,M,Fs] (for that env's learn side), obj [E,O,Fo],
      teacher [E,M,4], prev_reward [E] (reward earned transitioning INTO this state).
    Caller splits into minibatches for gradient steps (streaming BC, no TB-scale disk files).
    """
    obs_list = venv.reset(reset_configs)
    hashes = rules_hashes or ["unknown"] * venv.num_envs
    sides = [int(c.get("learn_side", i % 2)) for i, c in enumerate(reset_configs)]
    ep_cfg = [dict(c) for c in reset_configs]
    prev_reward = np.zeros(len(reset_configs), dtype=np.float32)
    valid_arr = np.zeros(len(reset_configs), dtype=bool)
    ep_idx = 0
    while True:
        u_all = np.stack([o.unit_feat for o in obs_list])
        s_all = np.stack([o.slots_for_side(sides[i]) for i, o in enumerate(obs_list)])
        o_all = np.stack([o.obj_feat for o in obs_list])
        t_all = np.stack([o.teacher_for_side(sides[i]) for i, o in enumerate(obs_list)])
        yield u_all, s_all, o_all, t_all, prev_reward.copy(), valid_arr.copy(), {
            "schema_version": SCHEMA_VERSION,
            "rules_hash": hashes[0] if hashes else "unknown",
            "sides": list(sides),
        }
        cmds: list[EnvStepCmd] = []
        for i in range(venv.num_envs):
            side = sides[i]
            t_c = t_all[i].copy()
            t_c[:, 3] = np.where(t_c[:, 0] == 5, 1, 0)
            cmds.append(EnvStepCmd(external={side: t_c}, steps=steps_per_decision))
        results = venv.step(cmds)
        obs_list = []
        next_r = np.zeros(len(reset_configs), dtype=np.float32)
        valid_arr = np.ones(len(reset_configs), dtype=bool)
        for i, res in enumerate(results):
            if res.done:
                valid_arr[i] = False
                ep_idx += 1
                cfg = dict(ep_cfg[i], seed=int(ep_cfg[i].get("seed", 0)) + 100003 * ep_idx + 17)
                venv.envs[i].reset(cfg)
                obs_list.append(venv.envs[i].observe())
                next_r[i] = 0.0  # do not cross episode boundary in JEPA transition pairing
            else:
                obs_list.append(res.obs)
                next_r[i] = res.rewards[sides[i]]
        prev_reward = next_r