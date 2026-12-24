"""Record real headless model-vs-script matches and render a god's-eye tactical replay MP4.

Uses game elevation tiles (height-*.bin.gz) for terrain hillshade, standard NATO rectangles /
Warsaw Pact diamonds, objective control rings, order routes, and a live HUD panel.

Usage:
  python scripts/render_god_view_replay.py --checkpoint runs/.../best.pt --out promo/replay_v1.mp4
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fulda_ai.env import EnvStepCmd, VecHeadlessEnv  # noqa: E402
from fulda_ai.models import build_model, load_compatible_weights, parameter_report  # noqa: E402
from fulda_ai.protocol import cmd_pointer_to_c_env  # noqa: E402
from fulda_ai.inference import sample_categorical  # noqa: E402
import torch  # noqa: E402

FONT_REG = r"C:\Windows\Fonts\msyh.ttc"
FONT_BOLD = r"C:\Windows\Fonts\msyhbd.ttc"


def font(size: int, bold: bool = False):
    return ImageFont.truetype(FONT_BOLD if bold else FONT_REG, size)


def record_candidate_matches(ckpt_path: Path, num_matches: int = 4, max_seconds: int = 2700,
                             decision_seconds: int = 30, opp_style: int = 1, temperature: float = 0.1) -> list[dict[str, Any]]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = build_model(ck["model_config"])
    load_compatible_weights(model, ck["model_state"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    venv = VecHeadlessEnv(num_matches)
    matches: list[dict[str, Any]] = []
    try:
        cfgs, model_sides = [], []
        for i in range(num_matches):
            ms = i % 2
            model_sides.append(ms)
            ts = [0, 0]
            ts[1 - ms] = opp_style
            ts[ms] = opp_style  # teacher label reference for model side HUD comparison
            cfgs.append({
                "mode": "free", "symmetricFrontline": True, "objectiveCount": 3,
                "winHoldSeconds": 180, "seed": 700100 + i * 37, "decisionSeconds": decision_seconds,
                "maxSeconds": max_seconds, "teacherStyles": ts,
            })
        obs = venv.reset(cfgs)
        # snapshots: list per match of dict(ticks, slots [400,4] (x_km, y_km, alive_frac, scouting), objs [O,4], losses, model_actions, objective_score)
        snaps: list[list[dict[str, Any]]] = [[] for _ in range(num_matches)]
        finished = [False] * num_matches

        def take_snap(i: int, m_act: np.ndarray | None):
            ob = obs[i]
            ms = model_sides[i]
            sf = ob.slot_feat
            s_compact = np.stack([sf[:, 0] * 200, sf[:, 1] * 200, sf[:, 2] * 500, sf[:, 6]], axis=-1).astype(np.float32)
            o_comp = np.stack([ob.obj_feat[:, 0] * 200, ob.obj_feat[:, 1] * 200, ob.obj_feat[:, 2], ob.obj_feat[:, 3]], axis=-1).astype(np.float32)
            # last cumLosses from obs meta not stored; track separately in loop via last_losses
            return s_compact, o_comp

        last_losses = [[0, 0] for _ in range(num_matches)]
        last_obj_score = [[0.0, 0.0] for _ in range(num_matches)]

        while not all(finished):
            active = [i for i in range(num_matches) if not finished[i]]
            # Model forward batched on active envs
            u = torch.from_numpy(np.stack([obs[i].unit_feat for i in active])).to(device)
            s = torch.from_numpy(np.stack([obs[i].slots_for_side(model_sides[i]) for i in active])).to(device)
            o = torch.from_numpy(np.stack([obs[i].obj_feat for i in active])).to(device)
            with torch.no_grad():
                out = model(u, s, o, model.initial_state(len(active), device))
                cmd_t = sample_categorical(out["cmd_logits"], temperature).cpu().numpy()
                op_t = out["obj_logits"].argmax(dim=-1).cpu().numpy()

            cmds = {}
            model_acts = {}
            for k, i in enumerate(active):
                ms = model_sides[i]
                a = cmd_pointer_to_c_env(cmd_t[k], op_t[k], obs[i].obj_feat)
                model_acts[i] = a
                cmds[i] = EnvStepCmd(external={ms: a}, teacher=(1 - ms,), steps=decision_seconds)

            # Record pre-step state at current tick + model action issued now
            for i in active:
                sc, oc = take_snap(i, model_acts[i])
                snaps[i].append({
                    "ticks": int(obs[i].meta["ticks"]), "slots": sc.tolist(), "objs": oc.tolist(),
                    "losses": last_losses[i][:], "obj_score": last_obj_score[i][:],
                    "model_act": model_acts[i].tolist(),
                })

            res_map = venv.step_subset(cmds)
            for i in active:
                r = res_map[i]
                last_losses[i] = list(r.info.get("cumLosses", [0, 0]))
                last_obj_score[i] = list(r.info.get("objectiveScore", [0.0, 0.0]))
                if r.done:
                    finished[i] = True
                    snaps[i].append({
                        "ticks": int(r.obs.meta["ticks"]), "slots": [
                            [row[0], row[1], row[2], row[3]] for row in np.stack([
                                r.obs.slot_feat[:, 0] * 200, r.obs.slot_feat[:, 1] * 200,
                                r.obs.slot_feat[:, 2] * 500, r.obs.slot_feat[:, 6]
                            ], axis=-1)
                        ],
                        "objs": np.stack([r.obs.obj_feat[:, 0] * 200, r.obs.obj_feat[:, 1] * 200, r.obs.obj_feat[:, 2], r.obs.obj_feat[:, 3]], axis=-1).tolist(),
                        "losses": last_losses[i][:], "obj_score": last_obj_score[i][:],
                        "model_act": model_acts[i].tolist(),
                    })
                    ms = model_sides[i]
                    os_ = last_obj_score[i]
                    w = r.winner
                    if w < 0:
                        if abs(os_[0] - os_[1]) > 1e-6:
                            w = 0 if os_[0] > os_[1] else 1
                    result = "win" if w == ms else ("draw" if w < 0 else "loss")
                    matches.append({
                        "match_idx": i, "model_side": ms, "opponent_style": f"script:{opp_style}",
                        "result": result, "winner": w, "ticks": int(r.obs.meta["ticks"]),
                        "losses_nato_wp": last_losses[i], "obj_score": last_obj_score[i],
                        "snaps": snaps[i],
                    })
                else:
                    obs[i] = r.obs
        # order matches by index
        matches.sort(key=lambda m: m["match_idx"])
        return matches
    finally:
        venv.close()


def load_hillshade_background(x_min: float, y_min: float, side_km: float, pixels: int) -> Image.Image:
    """Build real elevation hillshade over [x_min, x_min+side_km] x [y_min, y_min+side_km] from game height tiles."""
    elev_root = ROOT / "runtime" / "数据" / "地图" / "高程"
    N = 600  # sample grid resolution
    xs = x_min + (np.arange(N) + 0.5) / N * side_km
    ys = y_min + (np.arange(N) + 0.5) / N * side_km
    grid = np.zeros((N, N), dtype=np.float32)
    tile_cache: dict[tuple[int, int], np.ndarray] = {}
    for ti, xk in enumerate(xs):
        tc = int(xk // 40)
        tx = int((xk - tc * 40) * 2000 / 40)
        tx = min(max(tx, 0), 1999)
        for tj, yk in enumerate(ys):
            tr = int(yk // 40)
            ty = int((yk - tr * 40) * 2000 / 40)
            ty = min(max(ty, 0), 1999)
            key = (tc, tr)
            if key not in tile_cache:
                fp = elev_root / f"height-{tc}-{tr}.bin.gz"
                try:
                    with gzip.open(fp, "rb") as f:
                        arr = np.frombuffer(f.read(), dtype="<u2").reshape(2000, 2000)
                    tile_cache[key] = arr
                except Exception:
                    tile_cache[key] = None
            arr = tile_cache[key]
            if arr is not None:
                grid[tj, ti] = arr[ty, tx]
    # Hillshade from gradient
    gy, gx = np.gradient(grid)
    slope_mag = np.hypot(gx, gy) + 1e-4
    # Light from NW (-x, -y)
    shade = (-gx - gy) / (slope_mag * np.sqrt(2))
    shade = np.clip(0.5 + 0.5 * shade, 0, 1)
    norm_h = np.clip((grid - np.percentile(grid, 2)) / max(1.0, np.percentile(grid, 98) - np.percentile(grid, 2)), 0, 1)
    # Hypsometric olive-drab military palette blended with hillshade
    low = np.array([38, 52, 46], dtype=np.float32)
    mid = np.array([68, 78, 60], dtype=np.float32)
    high = np.array([105, 96, 76], dtype=np.float32)
    rgb = np.zeros((N, N, 3), dtype=np.float32)
    lo_t = np.clip(norm_h * 2, 0, 1)[..., None]
    hi_t = np.clip((norm_h - 0.5) * 2, 0, 1)[..., None]
    rgb = low * (1 - lo_t) + mid * lo_t
    rgb = rgb * (1 - hi_t) + high * hi_t
    shade_f = (0.65 + 0.55 * shade[..., None])
    rgb = np.clip(rgb * shade_f * 0.85, 0, 255).astype(np.uint8)  # darken slightly for neon markers
    im = Image.fromarray(rgb, "RGB").resize((pixels, pixels), Image.Resampling.BILINEAR)
    return im


def render_video(match: dict[str, Any], ckpt_path: Path, out_mp4: Path, stills_dir: Path,
                 fps: int = 16, sub_per_step: int = 8) -> dict[str, Any]:
    W, H = 1440, 960
    MAP_PX = 920
    MAP_X0, MAP_Y0 = 24, 36

    # Compute square viewport from all unit positions & objectives
    first_slots = np.array(match["snaps"][0]["slots"])
    live0 = first_slots[first_slots[:, 2] > 10]
    xs = list(live0[:, 0]) + [o[0] for o in match["snaps"][0]["objs"]]
    ys = list(live0[:, 1]) + [o[1] for o in match["snaps"][0]["objs"]]
    # Track max extent across snapshots
    for s in match["snaps"][::3]:
        arr = np.array(s["slots"])
        arr = arr[arr[:, 2] > 10]
        xs.extend(arr[:, 0].tolist())
        ys.extend(arr[:, 1].tolist())
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    side_km = max(max(xs) - min(xs), max(ys) - min(ys)) + 24.0
    x_min, y_min = cx - side_km / 2, cy - side_km / 2

    def to_px(x_km: float, y_km: float) -> tuple[float, float]:
        return (MAP_X0 + (x_km - x_min) / side_km * MAP_PX, MAP_Y0 + (y_km - y_min) / side_km * MAP_PX)

    bg = load_hillshade_background(x_min, y_min, side_km, MAP_PX)
    # Add static map grid to background
    bgd = ImageDraw.Draw(bg)
    grid_step = 10.0
    gx = math.ceil(x_min / grid_step) * grid_step
    while gx <= x_min + side_km:
        px, _ = to_px(gx, 0)
        bgd.line([(px - MAP_X0, 0), (px - MAP_X0, MAP_PX)], fill=(120, 150, 145, 40), width=1)
        gx += grid_step
    gy = math.ceil(y_min / grid_step) * grid_step
    while gy <= y_min + side_km:
        _, py = to_px(0, gy)
        bgd.line([(0, py - MAP_Y0), (MAP_PX, py - MAP_Y0)], fill=(120, 150, 145), width=1)
        gy += grid_step
    # Darken grid lines slightly using blend lines instead: redraw clean subtle lines via overlay
    ov = Image.new("RGBA", (MAP_PX, MAP_PX), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    gx = math.ceil(x_min / grid_step) * grid_step
    while gx <= x_min + side_km:
        px, _ = to_px(gx, 0)
        od.line([(px - MAP_X0, 0), (px - MAP_X0, MAP_PX)], fill=(140, 175, 170, 32), width=1)
        gx += grid_step
    gy = math.ceil(y_min / grid_step) * grid_step
    while gy <= y_min + side_km:
        _, py = to_px(0, gy)
        od.line([(0, py - MAP_Y0), (MAP_PX, py - MAP_Y0)], fill=(140, 175, 170, 32), width=1)
        gy += grid_step
    bg = Image.alpha_composite(bg.convert("RGBA"), ov).convert("RGB")

    # Precompute ffmpeg pipe
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    stills_dir.mkdir(parents=True, exist_ok=True)
    cmd_ffmpeg = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", "21", "-pix_fmt", "yuv420p",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd_ffmpeg, stdin=subprocess.PIPE)

    import torch as _t
    _ck = _t.load(ckpt_path, map_location="cpu", weights_only=False)
    deploy_param_str = f"{parameter_report(build_model(_ck['model_config']))['deploy_actor_no_value']/1e6:.2f}M"
    ms_side = int(match["model_side"])
    model_color = (63, 169, 245) if ms_side == 0 else (240, 84, 79)
    opp_color = (240, 84, 79) if ms_side == 0 else (63, 169, 245)
    cmd_names = {0: "Keep", 1: "Move", 2: "Rally", 3: "Defend", 4: "Stop", 5: "Scout"}

    # Build event log from objective control changes & casualty milestones
    events: list[tuple[int, str]] = []
    prev_ctrl = [-1] * len(match["snaps"][0]["objs"])
    milestones = {5000: False, 15000: False, 30000: False}
    for s in match["snaps"]:
        t = s["ticks"]
        for j, o in enumerate(s["objs"]):
            ctrl = int(o[2])
            if ctrl != prev_ctrl[j]:
                if ctrl >= 0 and prev_ctrl[j] != -999:
                    who = "蓝方" if ctrl == 0 else "红方"
                    events.append((t, f"{who}控制据点 {j+1}" + ("（争夺中）" if o[3] > 0.5 else "")))
                prev_ctrl[j] = ctrl
        tot_l = sum(s["losses"])
        for ms_val in milestones:
            if not milestones[ms_val] and tot_l >= ms_val:
                milestones[ms_val] = True
                events.append((t, f"双方累计减员突破 {ms_val//1000} 千人，战线持续消耗"))

    S = len(match["snaps"])
    n_steps_anim = max(1, (S - 1)) * sub_per_step + 1
    still_pick = {int(n_steps_anim * 0.12): "opening", int(n_steps_anim * 0.5): "mid", int(n_steps_anim * 0.85): "climax"}

    for fi in range(n_steps_anim):
        pos = fi / sub_per_step
        i0 = min(int(pos), S - 1)
        i1 = min(i0 + 1, S - 1)
        alpha = pos - i0 if i0 < i1 else 0.0
        s0, s1 = match["snaps"][i0], match["snaps"][i1]
        t_interp = int(round(s0["ticks"] + (s1["ticks"] - s0["ticks"]) * alpha))

        frame = Image.new("RGB", (W, H), (11, 21, 28))
        frame.paste(bg, (MAP_X0, MAP_Y0))
        draw = ImageDraw.Draw(frame, "RGBA")

        # Top map header strip
        draw.rectangle([MAP_X0, MAP_Y0, MAP_X0 + MAP_PX, MAP_Y0 + 36], fill=(8, 18, 25, 210))
        draw.text((MAP_X0 + 14, MAP_Y0 + 7), "上帝视角 · 20 万兵员战场态势（符号按营聚合显示）", font=font(19, True), fill=(230, 244, 248))
        mm, ss = divmod(t_interp, 60)
        draw.text((MAP_X0 + MAP_PX - 180, MAP_Y0 + 7), f"T+{mm:02d}:{ss:02d}", font=font(21, True), fill=(245, 180, 69))

        # Draw objectives (rings with held progress)
        for j in range(len(s0["objs"])):
            ox0, oy0, oc0, ocon0 = s0["objs"][j]
            ox1, oy1, oc1, ocon1 = s1["objs"][j]
            ox = ox0 + (ox1 - ox0) * alpha
            oy = oy0 + (oy1 - oy0) * alpha
            ctrl = int(round(oc0 + (oc1 - oc0) * alpha))
            px, py = to_px(ox, oy)
            ring_col = (63, 169, 245) if ctrl == 0 else ((240, 84, 79) if ctrl == 1 else (190, 200, 200))
            if ocon0 > 0.5:
                ring_col = (245, 180, 69)
            r_outer = 16
            draw.ellipse([px - r_outer, py - r_outer, px + r_outer, py + r_outer], fill=(10, 20, 26, 180), outline=ring_col, width=3)
            draw.ellipse([px - 6, py - 6, px + 6, py + 6], fill=ring_col)
            draw.text((px - 18, py + 20), f"据点{j+1}", font=font(16, True), fill=(240, 246, 250))

        # Draw model order destination reticles (from latest issued action snapshot s0)
        m_act = np.array(s0["model_act"])
        live_a = np.array(s0["slots"])[ms_side * 200:(ms_side + 1) * 200]
        for si in range(min(200, m_act.shape[0])):
            cmd = int(m_act[si, 0])
            if cmd in (1, 2, 5):
                tx, ty = m_act[si, 1] * 200, m_act[si, 2] * 200
                ux, uy = live_a[si, 0], live_a[si, 1]
                if live_a[si, 2] > 5 and math.hypot(tx - ux, ty - uy) < 60:
                    p0 = to_px(ux, uy)
                    p1 = to_px(tx, ty)
                    # route hint line very faint
                    draw.line([p0, p1], fill=(56, 214, 232, 26), width=1)

        # Draw unit markers: NATO blue rectangles, WP red diamonds
        sl0 = np.array(s0["slots"])
        sl1 = np.array(s1["slots"])
        for row in range(400):
            x = sl0[row, 0] + (sl1[row, 0] - sl0[row, 0]) * alpha
            y = sl0[row, 1] + (sl1[row, 1] - sl0[row, 1]) * alpha
            cnt = sl0[row, 2] + (sl1[row, 2] - sl0[row, 2]) * alpha
            if cnt < 8:
                continue
            px, py = to_px(x, y)
            side = 0 if row < 200 else 1
            col = (63, 169, 245) if side == 0 else (240, 84, 79)
            sz = 5 + int(math.sqrt(max(0.0, cnt)) * 0.24)
            if side == 0:
                draw.rectangle([px - sz, py - sz * 0.72, px + sz, py + sz * 0.72], fill=col + (235,), outline=(10, 20, 26, 220), width=1)
            else:
                r = sz
                draw.polygon([(px, py - r), (px + r, py), (px, py + r), (px - r, py)], fill=col + (235,), outline=(10, 20, 26, 220))

        # Map legend bottom-left
        draw.rounded_rectangle([MAP_X0 + 12, MAP_Y0 + MAP_PX - 44, MAP_X0 + 470, MAP_Y0 + MAP_PX - 8], radius=8, fill=(8, 18, 25, 215))
        draw.rectangle([MAP_X0 + 24, MAP_Y0 + MAP_PX - 32, MAP_X0 + 42, MAP_Y0 + MAP_PX - 20], fill=(63, 169, 245))
        draw.text((MAP_X0 + 50, MAP_Y0 + MAP_PX - 36), "北约/蓝方", font=font(16, False), fill=(230, 240, 245))
        dx = MAP_X0 + 165
        draw.polygon([(dx + 10, MAP_Y0 + MAP_PX - 35), (dx + 20, MAP_Y0 + MAP_PX - 26), (dx + 10, MAP_Y0 + MAP_PX - 17), (dx, MAP_Y0 + MAP_PX - 26)], fill=(240, 84, 79))
        draw.text((dx + 28, MAP_Y0 + MAP_PX - 36), "华约/红方", font=font(16, False), fill=(230, 240, 245))
        draw.text((MAP_X0 + 290, MAP_Y0 + MAP_PX - 36), "橙圈=争夺中", font=font(16, False), fill=(245, 180, 69))

        # Right HUD sidebar (x from 964 to 1420)
        RX = 964
        draw.text((RX + 8, 38), "静默走廊 · 微型指挥脑实战", font=font(28, True), fill=(236, 245, 248))
        draw.text((RX + 8, 80), f"方案 C 非 LLM 决策网络 · {deploy_param_str} 参数", font=font(20, True), fill=(56, 214, 232))

        # Model side badge
        side_name = "蓝方（北约矩形）" if ms_side == 0 else "红方（华约菱形）"
        draw.rounded_rectangle([RX + 8, 118, W - 24, 166], radius=10, fill=(20, 48, 66) if ms_side == 0 else (64, 24, 26))
        draw.text((RX + 22, 128), f"本机模型接管：{side_name}", font=font(21, True), fill=(245, 180, 69))

        # Scoreboard
        losses = [s0["losses"][k] + (s1["losses"][k] - s0["losses"][k]) * alpha for k in range(2)]
        draw.text((RX + 8, 188), "累计战损（兵员）", font=font(20, True), fill=(180, 205, 215))
        draw.text((RX + 16, 220), f"蓝方: {int(losses[0]):,}", font=font(24, True), fill=(63, 169, 245))
        draw.text((RX + 230, 220), f"红方: {int(losses[1]):,}", font=font(24, True), fill=(240, 84, 79))
        max_l = max(10000.0, losses[0], losses[1])
        bw = int((W - 40 - RX - 16) * min(1.0, losses[0] / max_l))
        bw_r = int((W - 40 - RX - 16) * min(1.0, losses[1] / max_l))
        draw.rectangle([RX + 16, 256, RX + 16 + (W - RX - 40), 266], fill=(30, 45, 55))
        draw.rectangle([RX + 16, 256, RX + 16 + bw, 266], fill=(63, 169, 245))
        draw.rectangle([RX + 16, 272, RX + 16 + (W - RX - 40), 282], fill=(30, 45, 55))
        draw.rectangle([RX + 16, 272, RX + 16 + bw_r, 272 + 10], fill=(240, 84, 79))

        # Objectives controlled
        objs_now = s0["objs"]
        c0 = sum(1 for o in objs_now if int(round(o[2])) == 0)
        c1 = sum(1 for o in objs_now if int(round(o[2])) == 1)
        draw.text((RX + 8, 298), f"据点控制：蓝 {c0}  :  {c1} 红   （占领需持续 180 秒判胜）", font=font(18, True), fill=(220, 236, 242))

        # Model command mix bar
        m_cmds = np.array(s0["model_act"])[:, 0].astype(int)
        m_alive = np.array(s0["slots"])[ms_side * 200:(ms_side + 1) * 200, 2] > 20
        mix = {k: 0 for k in (0, 1, 3, 5)}
        for v in m_cmds[m_alive]:
            mix[int(v)] = mix.get(int(v), 0) + 1
        tot_c = max(1, sum(mix.values()))
        draw.text((RX + 8, 342), "模型本步对下属发出的指令分布", font=font(20, True), fill=(180, 205, 215))
        labels_bar = [(1, "机动 Move", (56, 214, 232)), (3, "守备 Defend", (245, 180, 69)),
                      (0, "不变 Keep", (150, 165, 175)), (5, "侦察 Scout", (150, 220, 120))]
        bx, by = RX + 8, 376
        bar_w_total = W - 40 - RX - 16
        cx_off = 0
        for code, name, col in labels_bar:
            frac = mix.get(code, 0) / tot_c
            wseg = int(bar_w_total * frac)
            if wseg > 0:
                draw.rectangle([bx + cx_off, by, bx + cx_off + wseg, by + 24], fill=col)
            cx_off += wseg
        yy = by + 34
        for i, (code, name, col) in enumerate(labels_bar):
            col_x = bx + (i % 2) * 220
            row_y = yy + (i // 2) * 30
            draw.rectangle([col_x, row_y + 6, col_x + 14, row_y + 20], fill=col)
            draw.text((col_x + 22, row_y), f"{name}: {mix.get(code,0)/tot_c*100:.0f}%", font=font(17, False), fill=(225, 238, 244))

        # Event feed
        draw.text((RX + 8, 488), "战况播报", font=font(20, True), fill=(180, 205, 215))
        past_events = [e for e in events if e[0] <= t_interp]
        if not past_events:
            past_events = [(0, "双方部队自部署线向目标区展开机动")]
        for k, (te, txt) in enumerate(past_events[-7:]):
            em, es = divmod(te, 60)
            col = (235, 244, 248) if k == len(past_events[-7:]) - 1 else (155, 180, 192)
            draw.text((RX + 8, 522 + k * 34), f"[{em:02d}:{es:02d}] {txt[:22]}", font=font(16, k == len(past_events[-7:]) - 1), fill=col)

        # Result / summary box at bottom-right
        draw.rounded_rectangle([RX + 8, 780, W - 24, 910], radius=12, fill=(18, 36, 46, 255), outline=(56, 214, 232), width=2)
        draw.text((RX + 22, 792), "对局设定", font=font(19, True), fill=(56, 214, 232))
        draw.text((RX + 22, 824), f"对手：脚本老师 {match['opponent_style']}", font=font(17, False), fill=(225, 238, 244))
        draw.text((RX + 22, 850), "无上帝视角作弊：模型按观测输入自主决策", font=font(15, False), fill=(165, 192, 202))
        if fi >= n_steps_anim - sub_per_step:
            res_txt = {"win": "本局结果：模型获胜", "loss": "本局结果：模型告负", "draw": "本局结果：平局"}[match["result"]]
            draw.text((RX + 22, 874), f"{res_txt}（T+{match['ticks']//60}分）", font=font(18, True), fill=(245, 180, 69))

        # Bottom progress bar
        draw.rectangle([MAP_X0, H - 10, W - 24, H - 4], fill=(30, 50, 62))
        draw.rectangle([MAP_X0, H - 10, MAP_X0 + int((W - 24 - MAP_X0) * fi / max(1, n_steps_anim - 1)), H - 4], fill=(56, 214, 232))

        raw = frame.tobytes()
        proc.stdin.write(raw)
        if fi in still_pick:
            frame.save(stills_dir / f"replay_still_{still_pick[fi]}.png")

    proc.stdin.close()
    rc = proc.wait(timeout=60)
    if rc != 0:
        raise RuntimeError(f"ffmpeg 编码失败退出码 {rc}")
    return {"mp4": str(out_mp4), "frames": n_steps_anim, "fps": fps, "duration_s": round(n_steps_anim / fps, 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", default=str(ROOT / "promo" / "replay_v1.mp4"))
    ap.add_argument("--opp-style", type=int, default=1)
    ap.add_argument("--max-seconds", type=int, default=2700)
    ap.add_argument("--decision-seconds", type=int, default=30)
    args = ap.parse_args()

    t0 = time.time()
    matches = record_candidate_matches(Path(args.checkpoint), num_matches=4, max_seconds=args.max_seconds,
                                       decision_seconds=args.decision_seconds, opp_style=args.opp_style)
    summary = [{"match_idx": m["match_idx"], "model_side": m["model_side"], "result": m["result"],
                "ticks": m["ticks"], "losses": m["losses_nato_wp"]} for m in matches]
    # Pick most exciting battle: prefer wins with high total casualties and long engagement (not one-sided early walkover)
    def rank(m):
        res_bonus = 1.0 if m["result"] == "win" else (0.5 if m["result"] == "draw" else 0.2)
        intensity = min(1.0, sum(m["losses_nato_wp"]) / 30000.0)
        length_score = min(1.0, m["ticks"] / 2400.0)
        return res_bonus + 0.5 * intensity + 0.3 * length_score
    chosen = max(matches, key=rank)
    out_mp4 = Path(args.out)
    info = render_video(chosen, Path(args.checkpoint), out_mp4, ROOT / "promo" / "replay_stills")
    report = {
        "chosen_match": {"model_side": chosen["model_side"], "opponent": chosen["opponent_style"], "result": chosen["result"],
                         "ticks": chosen["ticks"], "losses_nato_wp": chosen["losses_nato_wp"]},
        "all_4_matches_summary": summary,
        "video": info,
        "render_wall_s": round(time.time() - t0, 1),
    }
    (out_mp4.parent / "replay_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
