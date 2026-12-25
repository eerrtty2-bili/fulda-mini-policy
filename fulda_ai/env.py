from __future__ import annotations
from .protocol import DEFAULT_EXE, DEFAULT_GRID, ObsBatch, StepResult, parse_obs, recv_frame, send_frame, teacher_labels_to_c_actions


import os
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np



@dataclass
class EnvStepCmd:
    external: dict[int, np.ndarray] = field(default_factory=dict)  # side -> [K, 8] budget records
    teacher: tuple[int, ...] = ()
    onnx: tuple[int, ...] = ()
    steps: int | None = None
    threshold: float = 0.5


class HeadlessProcess:
    """Single headless C# simulation subprocess over binary stdio framing."""

    def __init__(self, exe_path: str | Path = DEFAULT_EXE, stderr_log: str | Path | None = None,
                 call_timeout: float = 120.0):
        self.exe_path = Path(exe_path)
        if not self.exe_path.exists():
            raise FileNotFoundError(f"找不到无头程序 {self.exe_path}，请先运行 scripts/build_headless.ps1")
        self.call_timeout = float(call_timeout)
        self._stderr_file = open(stderr_log, "wb") if stderr_log else None
        self.proc = subprocess.Popen(
            [str(self.exe_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr_file if self._stderr_file is not None else subprocess.DEVNULL,
            cwd=str(self.exe_path.parent),
            bufsize=4 * 1024 * 1024,
        )
        self._lock = threading.Lock()
        self.hello_info: dict[str, Any] = {}
        self.static_meta: np.ndarray | None = None
        self.cmd_budget = 24
        self.hello()

    def _kill_proc_safe(self) -> None:
        try:
            if self.proc.poll() is None:
                self.proc.kill()
        except Exception:
            pass

    def _call(self, payload: dict[str, Any], binary: bytes = b"") -> tuple[dict[str, Any], bytes]:
        timer = threading.Timer(self.call_timeout, self._kill_proc_safe)
        timer.daemon = True
        try:
            timer.start()
            with self._lock:
                send_frame(self.proc.stdin, payload, binary)
                h, b = recv_frame(self.proc.stdout)
        finally:
            timer.cancel()
        if not h.get("ok", True):
            raise RuntimeError(f"无头端命令 {payload.get('cmd')} 失败: {h.get('error')}\n{h.get('stack', '')[:400]}")
        return h, b

    def hello(self) -> dict[str, Any]:
        h, b = self._call({"cmd": "hello"})
        self.hello_info = h
        self.cmd_budget = int(h.get("cmdBudget", 24))
        self.static_meta = np.frombuffer(b, dtype="<i4").reshape(h["nEntities"], 3).copy()
        return h

    def reset(self, config: dict[str, Any] | None = None) -> tuple[dict[str, Any], np.ndarray]:
        h, b = self._call({"cmd": "reset", "config": config or {}}, b"")
        meta = np.frombuffer(b, dtype="<i4").reshape(h["nEntities"], 3).copy()
        self.static_meta = meta
        self.cmd_budget = int(h.get("cmdBudget", self.cmd_budget))
        return h, meta

    def observe(self) -> ObsBatch:
        h, b = self._call({"cmd": "observe"})
        return parse_obs(h, b)

    def step(self, cmd: EnvStepCmd) -> StepResult:
        sides = sorted(cmd.external.keys())
        blob = bytearray()
        ext_ks: list[int] = []
        rw = int(self.hello_info.get("teacherFeatDim", 8))
        for s in sides:
            arr = np.ascontiguousarray(cmd.external[s], dtype="<f4").reshape(-1)
            if arr.size % rw != 0:
                raise ValueError(f"side {s} 预算指令元素数 {arr.size} 不是宽度 {rw} 的整数倍")
            rows = arr.size // rw
            ext_ks.append(rows)
            blob.extend(arr.tobytes())
        payload: dict[str, Any] = {
            "cmd": "step",
            "externalSides": sides,
            "teacherSides": list(cmd.teacher),
            "onnxSides": list(cmd.onnx),
            "threshold": float(cmd.threshold),
            "externalK": int(ext_ks[0] if ext_ks else 0),
            "externalKs": ext_ks,
        }
        if cmd.steps is not None:
            payload["steps"] = int(cmd.steps)
        h, b = self._call(payload, bytes(blob))
        obs = parse_obs(h, b)
        r = h.get("reward", [0.0, 0.0])
        return StepResult(
            obs=obs,
            rewards=(float(r[0]), float(r[1])),
            done=bool(h.get("done", False)),
            winner=int(h.get("winner", -1)),
            info={
                "ticks": h.get("ticks"),
                "objectiveScore": h.get("objectiveScore"),
                "alivePersonnel": h.get("alivePersonnel"),
                "cumLosses": h.get("cumLosses"),
                "favHoldHours": h.get("favHoldHours"),
                "favCtrl": h.get("favCtrl"),
                "formationMode": obs.meta.get("formationMode"),
                "ordersExecuted": h.get("ordersExecuted"),
            },
        )

    def step_teacher_labels(self, actions_by_side: dict[int, np.ndarray], steps: int | None = None) -> StepResult:
        ext = {s: teacher_labels_to_c_actions(a) for s, a in actions_by_side.items()}
        return self.step(EnvStepCmd(external=ext, steps=steps))

    def load_onnx(self, path: str | Path, side: int) -> dict[str, Any]:
        h, _ = self._call({"cmd": "load_onnx", "path": str(path), "side": int(side)})
        return h

    def close(self) -> None:
        self._kill_proc_safe()
        try:
            self.proc.wait(timeout=5)
        except Exception:
            pass
        for stream in (self.proc.stdin, self.proc.stdout):
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass
        if self._stderr_file is not None and not self._stderr_file.closed:
            self._stderr_file.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class VecHeadlessEnv:
    """Parallel pool of headless processes; pipe IO for all workers runs concurrently on threads."""

    def __init__(self, num_envs: int, exe_path: str | Path = DEFAULT_EXE, log_dir: str | Path | None = None,
                 max_workers: int | None = None):
        self.num_envs = int(num_envs)
        self.exe_path = exe_path
        self.log_dir = Path(log_dir) if log_dir is not None else None
        self.envs: list[HeadlessProcess] = []
        if log_dir is not None:
            Path(log_dir).mkdir(parents=True, exist_ok=True)
        try:
            for i in range(self.num_envs):
                log_file = Path(log_dir) / f"headless_{i}.log" if log_dir is not None else None
                self.envs.append(HeadlessProcess(exe_path, stderr_log=log_file))
        except Exception:
            self.close()
            raise
        self.pool = ThreadPoolExecutor(max_workers=max_workers or num_envs)
        self.meta = self.envs[0].hello_info

    def reset(self, configs: list[dict[str, Any]] | dict[str, Any]) -> list[ObsBatch]:
        if isinstance(configs, dict):
            configs = [dict(configs, seed=configs.get("seed", 0) + i) for i in range(self.num_envs)]
        if len(configs) != self.num_envs:
            raise ValueError(f"configs 数量 {len(configs)} 与 num_envs {self.num_envs} 不一致")
        def _r(i_cfg):
            h, _ = self.envs[i_cfg[0]].reset(i_cfg[1])
            obs = self.envs[i_cfg[0]].observe()
            return obs
        return list(self.pool.map(_r, list(enumerate(configs))))

    def step(self, cmds: list[EnvStepCmd]) -> list[StepResult]:
        if len(cmds) != self.num_envs:
            raise ValueError("EnvStepCmd 数量与并行环境数不一致")
        return list(self.pool.map(lambda ic: self.envs[ic[0]].step(ic[1]), enumerate(cmds)))

    def step_subset(self, cmds_by_env: dict[int, EnvStepCmd]) -> dict[int, StepResult]:
        pairs = sorted(cmds_by_env.items())
        pairs_out = list(self.pool.map(lambda kv: (kv[0], self.envs[kv[0]].step(kv[1])), pairs))
        return dict(pairs_out)

    def _restart_lane(self, i: int) -> None:
        try:
            self.envs[i].close()
        except Exception:
            pass
        log_file = (self.log_dir / f"headless_{i}.log") if self.log_dir is not None else None
        self.envs[i] = HeadlessProcess(self.exe_path, stderr_log=log_file)

    def step_subset_safe(self, cmds_by_env: dict[int, EnvStepCmd]) -> tuple[dict[int, StepResult], dict[int, str]]:
        """Step each lane independently via futures; restart failed lanes and return their errors separately.

        No single hung/crashed worker can block the pool beyond that process's call_timeout watchdog.
        """
        futs = {i: self.pool.submit(self.envs[i].step, cmd) for i, cmd in cmds_by_env.items()}
        res_map: dict[int, StepResult] = {}
        errs: dict[int, str] = {}
        for i, fut in futs.items():
            try:
                res_map[i] = fut.result()
            except Exception as e:
                errs[i] = repr(e)
                self._restart_lane(i)
        return res_map, errs

    def load_onnx_all(self, path: str | Path, side: int) -> None:
        list(self.pool.map(lambda e: e.load_onnx(path, side), self.envs))

    def close(self) -> None:
        if hasattr(self, "pool"):
            self.pool.shutdown(wait=False, cancel_futures=True)
        for e in getattr(self, "envs", []):
            e.close()
        self.envs = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def default_env_config(**overrides) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "mode": "scenario",
        "scenarioId": "mass-corridor",
        "seed": 0,
        "cmdBudget": 5000,
        "decisionSeconds": 120,
        "maxSeconds": 172800,      # 48h game time
        "winHoldSeconds": 21600,   # 6h favorable terrain control
        "lossShareWin": 0.30,      # 7:3 loss-share suppression (0.20 = 8:2)
        "annihilationFrac": 0.20,
        "minTotalLossForRatio": 12000,
        "teacherStyles": [0, 0],
        "formationMode": "scenario",
        "builtinSides": [False, False],
        "reward": {"casualty": 1.0, "terrain": 0.2, "hold": 0.1, "terminal": 10.0},
        "grid": dict(DEFAULT_GRID),
    }
    cfg.update(overrides)
    return cfg


def game_git_commit() -> str:
    try:
        from .protocol import GAME_REPO
        out = subprocess.run(
            ["git", "-C", str(GAME_REPO), "rev-parse", "--short", "HEAD"],
            capture_output=True, timeout=5,
        )
        return out.stdout.decode("ascii", errors="ignore").strip() or "unknown"
    except Exception:
        return "unknown"