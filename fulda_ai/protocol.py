from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA_VERSION = "1.0.0"

# Single source of truth for action-grid bounds (km in game map coordinates).
DEFAULT_GRID: dict = {"xMin": 40.0, "xMax": 195.0, "yMin": 15.0, "yMax": 190.0, "w": 64, "h": 64}
NUM_COMMANDS = 6
COMMAND_NAMES = ("Keep", "Move", "Rally", "Defend", "Stop", "ScoutMove")

CMD_KEEP = 0
CMD_MOVE = 1
CMD_RALLY = 2
CMD_DEFEND = 3
CMD_STOP = 4
CMD_SCOUT = 5

UNIT_FEAT_DIM = 28
SLOT_FEAT_DIM = 16
OBJ_FEAT_DIM = 12
TEACHER_FEAT_DIM = 4

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXE = PROJECT_ROOT / "runtime" / "程序" / "FuldaHeadless.exe"
GAME_REPO = PROJECT_ROOT.parent / "fulda-demo-handoff" / "fulda-demo"

_HEADER_STRUCT = struct.Struct("<II")


def send_frame(pipe, header: dict[str, Any], binary: bytes = b"") -> None:
    import json

    jb = json.dumps(header, ensure_ascii=False).encode("utf-8")
    pipe.write(_HEADER_STRUCT.pack(len(jb), len(binary)) + jb + binary)
    pipe.flush()


def recv_exact(pipe, n: int) -> bytes:
    if n == 0:
        return b""
    chunks: list[bytes] = []
    remaining = n
    while remaining > 0:
        chunk = pipe.read(remaining)
        if not chunk:
            raise EOFError("无头进程管道已关闭")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks) if len(chunks) > 1 else chunks[0]


def recv_frame(pipe) -> tuple[dict[str, Any], bytes]:
    import json

    jlen, blen = _HEADER_STRUCT.unpack(recv_exact(pipe, 8))
    header = json.loads(recv_exact(pipe, jlen).decode("utf-8"))
    binary = recv_exact(pipe, blen) if blen else b""
    return header, binary


@dataclass
class ObsBatch:
    meta: dict[str, Any]
    unit_feat: np.ndarray          # [N, 28] float32, all 200k entities in fixed Id order
    slot_feat: np.ndarray          # [2*M, 16] float32, side0 slots then side1 slots
    obj_feat: np.ndarray           # [O, 12] float32
    teacher: np.ndarray            # [2*M, 4] float32 (cmd, tx_norm, ty_norm, scout_flag)

    @property
    def m_per_side(self) -> int:
        return int(self.meta["slotsPerSide"])

    def slots_for_side(self, side: int) -> np.ndarray:
        m = self.m_per_side
        return self.slot_feat[side * m : (side + 1) * m]

    def teacher_for_side(self, side: int) -> np.ndarray:
        if "cmdBudget" in self.meta and self.teacher.shape[0] == 2 * int(self.meta["cmdBudget"]):
            k = int(self.meta["cmdBudget"])
            return self.teacher[side * k : (side + 1) * k]
        m = self.m_per_side
        return self.teacher[side * m : (side + 1) * m]


@dataclass
class StepResult:
    obs: ObsBatch
    rewards: tuple[float, float] = (0.0, 0.0)
    done: bool = False
    winner: int = -1
    info: dict[str, Any] = field(default_factory=dict)


def parse_obs(header: dict[str, Any], binary: bytes) -> ObsBatch:
    n, m, o = int(header["nEntities"]), int(header["slotsPerSide"]), int(header["nObjectives"])
    fu, fs, fo, ft = (int(header["unitFeatDim"]), int(header["slotFeatDim"]),
                      int(header["objFeatDim"]), int(header["teacherFeatDim"]))
    f32 = np.dtype("<f4")
    unit = np.frombuffer(binary, dtype=f32, count=n * fu, offset=int(header["unitOffset"]) * 4).reshape(n, fu)
    slots = np.frombuffer(binary, dtype=f32, count=2 * m * fs, offset=int(header["slotOffset"]) * 4).reshape(2 * m, fs)
    objs = np.frombuffer(binary, dtype=f32, count=o * fo, offset=int(header["objOffset"]) * 4).reshape(o, fo)
    tr = int(header.get("teacherRows", 2 * m))
    teacher = np.frombuffer(binary, dtype=f32, count=tr * ft, offset=int(header["teacherOffset"]) * 4).reshape(tr, ft)
    return ObsBatch(header, unit, slots, objs, teacher)


def cmd_xy_to_c_env(cmd: np.ndarray, target_xy: np.ndarray) -> np.ndarray:
    """Convert discrete command and predicted normalized map target (x/200, y/200) to C# [M, 4] rows."""
    cmd = np.asarray(cmd, dtype=np.int64)
    tx = np.asarray(target_xy, dtype=np.float32)[..., 0]
    ty = np.asarray(target_xy, dtype=np.float32)[..., 1]
    out = np.zeros(cmd.shape + (4,), dtype="<f4")
    out[..., 0] = cmd
    out[..., 1] = np.clip(tx, 0.0, 1.0)
    out[..., 2] = np.clip(ty, 0.0, 1.0)
    out[..., 3] = np.where(cmd == CMD_SCOUT, 1, 0)
    return out


def teacher_labels_to_c_actions(teacher_m4: np.ndarray) -> np.ndarray:
    """Convert teacher label rows (cmd, tx_norm, ty_norm, scout_flag) to C# action rows."""
    out = np.array(teacher_m4, dtype="<f4", copy=True)
    out[:, 3] = np.where(out[:, 0] == CMD_SCOUT, 1, 0)
    return out


def cmd_pointer_to_c_env(cmd: np.ndarray, obj_pick: np.ndarray, obj_feat_one: np.ndarray) -> np.ndarray:
    """Map pointer-selected objective index to exact objective (x_norm, y_norm) for C#."""
    cmd = np.asarray(cmd, dtype=np.int64)
    op = np.asarray(obj_pick, dtype=np.int64)
    o_pos = obj_feat_one[:, 0:2]  # [O, 2] normalized x,y
    tx = o_pos[op, 0]
    ty = o_pos[op, 1]
    out = np.zeros(cmd.shape + (4,), dtype="<f4")
    out[..., 0] = cmd
    out[..., 1] = tx
    out[..., 2] = ty
    out[..., 3] = np.where(cmd == CMD_SCOUT, 1, 0)
    return out
