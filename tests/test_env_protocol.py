import io

import numpy as np
import pytest

from fulda_ai.env import EnvStepCmd, HeadlessProcess, VecHeadlessEnv, default_env_config
from fulda_ai.protocol import DEFAULT_GRID, recv_frame, send_frame


def test_frame_roundtrip():
    buf = io.BytesIO()
    send_frame(buf, {"cmd": "test", "中文": "富尔达"}, b"\x01\x02\x03\x04")
    send_frame(buf, {"cmd": "second"}, b"")
    buf.seek(0)
    h1, b1 = recv_frame(buf)
    h2, b2 = recv_frame(buf)
    assert h1 == {"cmd": "test", "中文": "富尔达"} and b1 == b"\x01\x02\x03\x04"
    assert h2["cmd"] == "second" and b2 == b""


def test_headless_env_full_stream_and_actions():
    with HeadlessProcess() as env:
        assert env.hello_info["nEntities"] == 200000
        assert env.hello_info["slotsPerSide"] == 200
        h, static_meta = env.reset(default_env_config(mode="scenario", scenarioId="mass-corridor", seed=11, maxSeconds=600))
        assert h["rulesHash"] and len(h["rulesHash"]) == 16
        assert static_meta.shape == (200000, 3)

        obs = env.observe()
        assert obs.unit_feat.shape == (200000, 28)
        assert obs.slot_feat.shape == (400, 16)
        assert obs.obj_feat.shape == (3, 12)
        assert obs.teacher.shape == (400, 4)
        assert int(obs.unit_feat[:, 3].sum()) > 150000  # alive entities > 150k

        # External move order on side 0 -> Manual flag appears on side 0 units; side 1 teacher moves.
        m = env.hello_info["slotsPerSide"]
        act = np.zeros((m, 4), dtype="<f4")
        act[:, 0] = 1
        act[:, 1] = 0.58
        act[:, 2] = 0.52
        res = env.step(EnvStepCmd(external={0: act}, teacher=(1,), steps=60))
        assert res.obs.meta["ticks"] == 60
        manual_frac_side0 = res.obs.unit_feat[:100000, 8].mean()
        assert manual_frac_side0 > 0.2

        # Strength scale perturbation reflects in strength feature of alive units.
        env.reset(default_env_config(mode="scenario", scenarioId="mass-corridor", seed=11, sideStrengthScale=[0.5, 1.0], maxSeconds=600))
        o2 = env.observe()
        s0_strength = o2.unit_feat[:100000, 2][o2.unit_feat[:100000, 3] > 0].mean()
        s1_strength = o2.unit_feat[100000:, 2][o2.unit_feat[100000:, 3] > 0].mean()
        assert 0.4 < s0_strength < 0.65
        assert s1_strength > 0.9

        # Free-play with custom objective count.
        hf, _ = env.reset(default_env_config(mode="free", objectiveCount=4, seed=5, maxSeconds=600))
        assert hf["nObjectives"] == 4


def test_vec_env_parallel():
    with VecHeadlessEnv(2) as venv:
        cfgs = [default_env_config(seed=i, maxSeconds=300, teacherStyles=[i, 1]) for i in range(2)]
        obs_list = venv.reset(cfgs)
        assert len(obs_list) == 2
        results = venv.step([
            EnvStepCmd(external={0: o.teacher_for_side(0).copy()}, steps=30) for o in obs_list
        ])
        assert all(r.obs.meta["ticks"] == 30 for r in results)
