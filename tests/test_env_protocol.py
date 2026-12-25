import io
import struct

import numpy as np

from fulda_ai.env import EnvStepCmd, HeadlessProcess, VecHeadlessEnv, default_env_config
from fulda_ai.protocol import recv_frame, send_frame


def test_frame_roundtrip():
    buf = io.BytesIO()
    send_frame(buf, {"cmd": "test", "中文": "富尔达"}, b"\x01\x02\x03")
    buf.seek(0)
    h, b = recv_frame(buf)
    assert h["中文"] == "富尔达" and b == b"\x01\x02\x03"


def test_budget_protocol_and_limits():
    with HeadlessProcess() as env:
        assert env.hello_info["schemaVersion"] == "2.1.0"
        assert env.hello_info["unitFeatDim"] == 40
        K = env.hello_info["cmdBudget"]
        h, _ = env.reset(default_env_config(mode="free", cmdBudget=K))
        assert h["maxSeconds"] == 172800 and h["winHoldSeconds"] == 21600

        o = env.observe()
        assert o.unit_feat.shape == (200000, 40)
        assert o.slots_for_side(0).shape == (64, 36)
        assert K == 5000
        assert o.teacher_for_side(0).shape == (min(K, 24), 8)
        assert o.obj_feat.shape == (256, 16)

        # Teacher budget step: executed commands must never exceed hard budget K.
        r = env.step(EnvStepCmd(teacher=(0, 1), steps=120))
        assert r.obs.meta["ticks"] == 120
        oe = r.info["ordersExecuted"]
        assert all(0 <= int(x) <= K for x in oe)
        # Long game must not end in the opening minutes under v2.1 rules.
        assert not r.done

        # External all-Keep/inactive orders produce zero executed orders.
        zero_recs = np.zeros((K, 8), dtype="<f4")
        r2 = env.step(EnvStepCmd(external={0: zero_recs}, teacher=(1,), steps=120))
        assert r2.info["ordersExecuted"][0] == 0


def test_budget_vec_parallel():
    with VecHeadlessEnv(2) as venv:
        cfgs = [default_env_config(seed=i) for i in range(2)]
        obs = venv.reset(cfgs)
        assert len(obs) == 2
        res = venv.step([EnvStepCmd(teacher=(0,), steps=120) for _ in range(2)])
        assert all(r.obs.meta["ticks"] == 120 for r in res)
