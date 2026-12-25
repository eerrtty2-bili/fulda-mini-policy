"""God's-eye replay video for v2.1 budgeted-command model on long-horizon matches.

Draws real troop sample dots on game terrain hillshade, budgeted command arrows by type,
and HUD with hours-scale game clock, active command count X/K, casualties & suppression bar,
and 6h favorable-terrain hold timer.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.render_god_view_replay import load_hillshade_background, font  # noqa: E402
from fulda_ai.budget_train import BudgetPolicyRunner  # noqa: E402
from fulda_ai.env import EnvStepCmd, VecHeadlessEnv, default_env_config  # noqa: E402
from fulda_ai.models.budget_policy import BudgetCommandModel  # noqa: E402


def record_budget_matches(ckpt_path: Path, num_matches: int = 4, max_seconds: int = 172800,
                          decision_seconds: int = 600, win_hold: int = 21600, loss_share: float = 0.30,
                          record_cap_seconds: int = 43200, formation_mode: str = "scrambled",
                          opp_style: int = 1, seed_base: int = 0, env_cmd_budget: int | None = None) -> list[dict[str, Any]]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = BudgetCommandModel(ck["model_config"])
    model.load_state_dict(ck["model_state"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    runner = BudgetPolicyRunner(model, device)
    k_budget = int(ck["model_config"]["command_budget"])

    venv = VecHeadlessEnv(num_matches)
    matches: list[dict[str, Any]] = []
    try:
        model_sides = [i % 2 for i in range(num_matches)]
        sb = seed_base if seed_base > 0 else int(time.time() * 1000) % 90000000 + 1000000
        cfgs = [default_env_config(seed=sb + i * 977, cmdBudget=env_cmd_budget or k_budget, decisionSeconds=decision_seconds,
                                   maxSeconds=max_seconds, winHoldSeconds=win_hold, lossShareWin=loss_share,
                                   teacherStyles=[opp_style, opp_style], formationMode=formation_mode) for i in range(num_matches)]
        obs = venv.reset(cfgs)
        snaps: list[list[dict[str, Any]]] = [[] for _ in range(num_matches)]
        finished = [False] * num_matches
        fixed_sample = np.arange(0, 200000, 16)  # ~12.5k deterministic entity slots sampled across both sides
        prev_losses = [[0, 0] for _ in range(num_matches)]
        prev_hold_h = [[0.0, 0.0] for _ in range(num_matches)]
        prev_ctrl = [[0, 0] for _ in range(num_matches)]

        def make_snap(i: int, m_act: np.ndarray) -> dict[str, Any]:
            u = obs[i].unit_feat[fixed_sample]
            alive_mask = u[:, 3] > 0
            ua = u[alive_mask]
            # Compact per-point [x_km, y_km, side, is_tank]
            pts = np.stack([ua[:, 0] * 200.0, ua[:, 1] * 200.0, (ua[:, 23] > 0.5).astype(np.float32), ua[:, 4]], axis=-1)
            return {"ticks": int(obs[i].meta["ticks"]), "pts": pts.tolist(), "losses": prev_losses[i][:],
                    "favH": prev_hold_h[i][:], "favCtrl": prev_ctrl[i][:], "m_act": m_act.tolist(), "active_orders": int(np.sum(m_act[:, 0] > 0.5))}

        while not all(finished):
            active = [i for i in range(num_matches) if not finished[i]]
            acts = runner.act(obs, model_sides, active, threshold=0.5)
            cmds = {i: EnvStepCmd(external={model_sides[i]: acts[i]}, teacher=(1 - model_sides[i],),
                                  steps=decision_seconds) for i in active}
            for i in active:
                if obs[i].meta["ticks"] <= record_cap_seconds:
                    snaps[i].append(make_snap(i, acts[i]))
            res_map = venv.step_subset(cmds)
            for i in active:
                r = res_map[i]
                prev_losses[i] = list(r.info.get("cumLosses", [0, 0]))
                prev_hold_h[i] = list(r.info.get("favHoldHours", [0.0, 0.0]))
                prev_ctrl[i] = list(r.info.get("favCtrl") or prev_ctrl[i])
                if r.done:
                    finished[i] = True
                    if obs[i].meta["ticks"] <= record_cap_seconds:
                        snaps[i].append(make_snap(i, acts[i]))
                    ms = model_sides[i]
                    l0, l1 = prev_losses[i]
                    w = r.winner
                    result = "win" if w == ms else ("loss" if w == (1 - ms) else "draw")
                    # Determine stated finish reason from final stats
                    tot_l = max(1, l0 + l1)
                    if result != "draw" and w >= 0 and ticks_is_cap(r.info["ticks"], max_seconds) is False:
                        reason = f"判胜结束（{result}）"
                    else:
                        reason = "达到时间上限按交换比判定"
                    matches.append({
                        "match_idx": i, "model_side": ms, "result": result, "winner": w,
                        "ticks": r.info["ticks"], "game_hours": round(r.info["ticks"] / 3600.0, 2),
                        "formation_mode": formation_mode, "opp_style": opp_style,
                        "env_cmd_budget": env_cmd_budget or k_budget,
                        "losses": prev_losses[i], "own_loss_share": round((l0 if ms == 0 else l1) / tot_l, 4),
                        "reason": reason, "snaps": snaps[i], "budget_K": k_budget,
                    })
                else:
                    obs[i] = r.obs
        matches.sort(key=lambda m: m["match_idx"])
        return matches
    finally:
        venv.close()


def ticks_is_cap(ticks: int, cap: int) -> bool:
    return ticks >= cap


def render_budget_video(match: dict[str, Any], ckpt_path: Path, out_mp4: Path, stills_dir: Path,
                        fps: int = 20, sub_per_step: int = 8) -> dict[str, Any]:
    W, H = 1440, 960
    MAP_PX, MAP_X0, MAP_Y0 = 920, 24, 36
    # Viewport fitted to initial spread
    s0_arr = np.array(match["snaps"][0]["pts"])
    xs, ys = s0_arr[:, 0], s0_arr[:, 1]
    cx, cy = float(np.median(xs)), float(np.median(ys))
    span = max(float(np.percentile(xs, 97) - np.percentile(xs, 3)), float(np.percentile(ys, 97) - np.percentile(ys, 3)))
    side_km = max(155.0, min(200.0, span * 1.12))
    x_min = max(0.0, min(200.0 - side_km, cx - side_km / 2))
    y_min = max(0.0, min(200.0 - side_km, cy - side_km / 2))

    def to_px(x: float, y: float) -> tuple[float, float]:
        return (MAP_X0 + (x - x_min) / side_km * MAP_PX, MAP_Y0 + (y - y_min) / side_km * MAP_PX)

    bg = load_hillshade_background(x_min, y_min, side_km, MAP_PX).convert("RGBA")
    ov = Image.new("RGBA", (MAP_PX, MAP_PX), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    for gx in range(math.ceil(x_min / 10) * 10, int(x_min + side_km) + 1, 10):
        px = (gx - x_min) / side_km * MAP_PX
        od.line([(px, 0), (px, MAP_PX)], fill=(160, 190, 185, 30), width=1)
    for gy in range(math.ceil(y_min / 10) * 10, int(y_min + side_km) + 1, 10):
        py = (gy - y_min) / side_km * MAP_PX
        od.line([(0, py), (MAP_PX, py)], fill=(160, 190, 185, 30), width=1)
    bg = Image.alpha_composite(bg, ov).convert("RGB")

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    from fulda_ai.models.budget_policy import parameter_report_budget
    m_param = parameter_report_budget(BudgetCommandModel(ck["model_config"]))["deploy_actor_no_value"]
    m_str = f"{m_param/1e6:.2f}M"

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    stills_dir.mkdir(parents=True, exist_ok=True)
    cmd_ffmpeg = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
                  "-s", f"{W}x{H}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "22",
                  "-pix_fmt", "yuv420p", str(out_mp4)]
    proc = subprocess.Popen(cmd_ffmpeg, stdin=subprocess.PIPE)

    order_colors = {0: (56, 214, 232), 1: (245, 180, 69), 2: (110, 230, 130), 3: (190, 130, 245), 4: (150, 150, 160), 5: (255, 96, 64)}
    order_names = {0: "机动", 1: "守备", 2: "侦察", 3: "后方集结", 4: "停止", 5: "进攻"}

    S = len(match["snaps"])
    n_anim = max(1, (S - 1)) * sub_per_step + 1
    still_pick = {int(n_anim * 0.08): "opening", int(n_anim * 0.45): "mid", int(n_anim * 0.85): "climax"}
    ms_side = int(match["model_side"])
    budget_K = int(match["budget_K"])
    sec_per_video_sec = (120.0 / (sub_per_step / fps)) * 2.5  # computed precisely below instead

    for fi in range(n_anim):
        pos = fi / sub_per_step
        i0 = min(int(pos), S - 1)
        i1 = min(i0 + 1, S - 1)
        alpha = pos - i0 if i0 < i1 else 0.0
        s0, s1 = match["snaps"][i0], match["snaps"][i1]
        t_ticks = s0["ticks"] + (s1["ticks"] - s0["ticks"]) * alpha
        # Interval shown in snapshot is between this snapshot and next: game seconds span
        step_sec = max(1.0, float(s1["ticks"] - s0["ticks"])) if i1 > i0 else 300.0
        # Interpolate clock from s0 to s1 over alpha
        t_clock = s0["ticks"] + (s1["ticks"] - s0["ticks"]) * alpha

        frame = Image.new("RGB", (W, H), (10, 20, 27))
        frame.paste(bg, (MAP_X0, MAP_Y0))
        draw = ImageDraw.Draw(frame, "RGBA")

        draw.rectangle([MAP_X0, MAP_Y0, MAP_X0 + MAP_PX, MAP_Y0 + 38], fill=(7, 16, 23, 220))
        draw.text((MAP_X0 + 14, MAP_Y0 + 7), "上帝视角 · 全图地形与兵力部署（无预设标点目标）", font=font(19, True), fill=(232, 244, 248))
        hh, mm = int(t_clock // 3600), int((t_clock % 3600) // 60)
        draw.text((MAP_X0 + MAP_PX - 245, MAP_Y0 + 7), f"T+{hh:02d}:{mm:02d} (时:分)", font=font(21, True), fill=(245, 180, 69))

        # Draw troop dots from interpolated positions (nearest snapshot dots for crispness, blend by weight)
        for snap, weight in ((s0, 1.0),):
            pts = np.array(snap["pts"])
            if len(pts) > 0:
                # Filter points inside viewport
                px = MAP_X0 + (pts[:, 0] - x_min) / side_km * MAP_PX
                py = MAP_Y0 + (pts[:, 1] - y_min) / side_km * MAP_PX
                inside = (px >= MAP_X0) & (px < MAP_X0 + MAP_PX) & (py >= MAP_Y0 + 38) & (py < MAP_Y0 + MAP_PX - 44)
                for x, y, side_flag, tank in zip(px[inside], py[inside], pts[inside, 2], pts[inside, 3]):
                    is_blue = side_flag > 0.5
                    col = (70, 175, 255) if is_blue else (255, 82, 78)
                    if tank > 0.5:
                        draw.ellipse([x - 2.2, y - 2.2, x + 2.2, y + 2.2], fill=col + (235,))
                    else:
                        draw.point((x, y), fill=col + (215,))

        # Draw budget order arrows from model's issued K records at this interval
        m_act = np.array(s0["m_act"])
        arrow_cnt = 0
        for row in m_act[:160]:
            if row[0] < 0.5:
                continue
            order_t = int(row[5])
            p_src = to_px(float(row[1]), float(row[2]))
            p_dst = to_px(float(row[6]), float(row[7]))
            col = order_colors.get(order_t, (56, 214, 232))
            # Only draw if source or dest near viewport to avoid line clutter from far away
            if not (0 <= p_src[0] <= W and MAP_Y0 <= p_src[1] <= MAP_Y0 + MAP_PX):
                continue
            draw.line([p_src, p_dst], fill=col + (120,), width=2)
            ang = math.atan2(p_dst[1] - p_src[1], p_dst[0] - p_src[0])
            ah = 10
            tip = p_dst
            l1 = (tip[0] - ah * math.cos(ang - 0.45), tip[1] - ah * math.sin(ang - 0.45))
            l2 = (tip[0] - ah * math.cos(ang + 0.45), tip[1] - ah * math.sin(ang + 0.45))
            draw.polygon([tip, l1, l2], fill=col + (210,))
            draw.ellipse([p_dst[0] - 4, p_dst[1] - 4, p_dst[0] + 4, p_dst[1] + 4], outline=col + (230,), width=2)
            arrow_cnt += 1

        # Legend bottom of map
        draw.rounded_rectangle([MAP_X0 + 10, MAP_Y0 + MAP_PX - 40, MAP_X0 + 880, MAP_Y0 + MAP_PX - 6], radius=8, fill=(7, 16, 23, 220))
        lx = MAP_X0 + 20
        for ot in (0, 1, 2, 3, 5):
            col = order_colors[ot]
            draw.line([(lx, MAP_Y0 + MAP_PX - 23), (lx + 20, MAP_Y0 + MAP_PX - 23)], fill=col + (255,), width=3)
            draw.text((lx + 25, MAP_Y0 + MAP_PX - 34), order_names[ot], font=font(14, True), fill=(230, 240, 245))
            lx += 108
        draw.text((lx + 8, MAP_Y0 + MAP_PX - 34), "点=抽样兵员位置", font=font(15, False), fill=(185, 205, 215))

        # Right HUD
        RX = 964
        draw.text((RX + 8, 38), "静默走廊 · 预算指挥小模型", font=font(28, True), fill=(236, 245, 248))
        draw.text((RX + 8, 80), f"方案C改件 · 非LLM · {m_str} 参数", font=font(20, True), fill=(56, 214, 232))

        draw.rounded_rectangle([RX + 8, 118, W - 24, 164], radius=10, fill=(20, 48, 66) if ms_side == 0 else (64, 24, 26))
        opp_lbl = {0: "均衡老师", 1: "强攻老师(进攻令)", 2: "守备老师"}.get(int(match.get("opp_style", 0)), "脚本老师")
        draw.text((RX + 22, 127), f"模型接管：{'蓝方' if ms_side == 0 else '红方'} · 对手：{opp_lbl}", font=font(18, True), fill=(245, 180, 69))

        # Budget box prominent
        draw.rounded_rectangle([RX + 8, 180, W - 24, 272], radius=12, fill=(16, 38, 50), outline=(56, 214, 232), width=2)
        real_act = int(s0.get("active_orders", arrow_cnt))
        env_cap = int(match.get("env_cmd_budget", budget_K))
        draw.text((RX + 20, 188), f"提案指令：{real_act} 条 · 硬上限 {env_cap}", font=font(21, True), fill=(245, 180, 69))
        draw.rectangle([RX + 20, 226, W - 44, 240], fill=(32, 56, 70))
        fill_w = int((W - 64 - RX) * min(1.0, real_act / max(1, min(env_cap, max(budget_K, 1)))))
        draw.rectangle([RX + 20, 226, RX + 20 + fill_w, 240], fill=(56, 214, 232))
        draw.text((RX + 20, 246), f"模型提案槽 {budget_K} 个 · 上限可调(≤5000) · 画面箭头抽样", font=font(14, False), fill=(175, 205, 215))

        # Casualties & suppression ratio
        l0, l1 = s0["losses"]
        tot_l = max(1, l0 + l1)
        share0, share1 = l0 / tot_l, l1 / tot_l
        draw.text((RX + 8, 288), "累计减员与战损压制（目标 7:3 或全灭）", font=font(19, True), fill=(180, 205, 215))
        draw.text((RX + 12, 318), f"蓝方减员: {l0:,}", font=font(22, True), fill=(70, 175, 255))
        draw.text((RX + 220, 318), f"红方减员: {l1:,}", font=font(22, True), fill=(255, 82, 78))
        draw.rectangle([RX + 12, 352, RX + 12 + int(430 * share0), 368], fill=(70, 175, 255))
        draw.rectangle([RX + 12 + int(430 * share0), 352, RX + 442, 368], fill=(255, 82, 78))
        draw.text((RX + 12, 374), f"蓝方占总减员 {share0*100:.1f}%  |  红方占 {share1*100:.1f}%", font=font(16, False), fill=(215, 230, 238))

        # 6h favorable terrain timer
        fh = s0["favH"]
        draw.text((RX + 8, 412), f"有利地形保持计时（满 6h 提前获胜）", font=font(19, True), fill=(180, 205, 215))
        draw.text((RX + 12, 442), f"蓝方 {fh[0]:.2f}h  /  红方 {fh[1]:.2f}h", font=font(21, True), fill=(245, 180, 69))
        fc = s0.get("favCtrl", [0, 0])
        draw.text((RX + 12, 472), f"64 个有利地形格控制：蓝 {fc[0]} 格 · 红 {fc[1]} 格", font=font(14, False), fill=(175, 205, 215))

        # Time compression & horizon info
        # Each sub step = (1/sub_per_step) of a decision interval (decision interval in seconds = step_sec)
        real_sec_per_frame = 1.0 / fps
        game_sec_per_frame = (s1["ticks"] - s0["ticks"]) / sub_per_step if (s1["ticks"] - s0["ticks"]) > 0 else 300.0 / sub_per_step
        game_min_per_real_sec = game_sec_per_frame * fps / 60.0
        draw.rounded_rectangle([RX + 8, 496, W - 24, 580], radius=10, fill=(16, 32, 42))
        fm_lbl = {"scenario": "标准战线", "wide": "宽域分散", "scrambled": "全图打散"}.get(match.get("formation_mode", "scenario"), "随机阵型")
        draw.text((RX + 20, 506), f"阵型：{fm_lbl} · 本局时长 {match['game_hours']:.1f}h", font=font(17, True), fill=(225, 240, 245))
        draw.text((RX + 20, 538), f"回放时间压缩：1 现实秒 ≈ {game_min_per_real_sec:.0f} 游戏分钟", font=font(16, False), fill=(56, 214, 232))

        draw.text((RX + 8, 602), "图例与说明", font=font(19, True), fill=(180, 205, 215))
        notes = [
            "· 目标区不再由人工标点指定",
            "· 模型根据高程/坡度/掩体判断地形",
            "· 指令按 4 个兵种角色配额分配到",
            "  步兵/装甲/侦察/后方支援槽位",
            "· 战损比 7:3 (己损占≤30%) 判压制胜",
        ]
        for i, line in enumerate(notes):
            draw.text((RX + 8, 636 + i * 30), line, font=font(16, False), fill=(210, 225, 234))

        if fi >= n_anim - sub_per_step:
            draw.rounded_rectangle([RX + 8, 800, W - 24, 908], radius=10, fill=(18, 40, 52), outline=(245, 180, 69), width=2)
            draw.text((RX + 20, 812), f"本局结果：{match['result']}", font=font(23, True), fill=(245, 180, 69))
            draw.text((RX + 20, 848), f"对局时长 {match['game_hours']:.2f} 游戏小时", font=font(19, True), fill=(235, 245, 250))
            draw.text((RX + 20, 878), f"己方减员占比 {match['own_loss_share']*100:.1f}%", font=font(17, False), fill=(180, 205, 215))

        draw.rectangle([MAP_X0, H - 8, W - 24, H - 3], fill=(28, 46, 58))
        draw.rectangle([MAP_X0, H - 8, MAP_X0 + int((W - 24 - MAP_X0) * fi / max(1, n_anim - 1)), H - 3], fill=(56, 214, 232))

        proc.stdin.write(frame.tobytes())
        if fi in still_pick:
            frame.save(stills_dir / f"budget_still_{still_pick[fi]}.png")

    proc.stdin.close()
    rc = proc.wait(timeout=60)
    if rc != 0:
        raise RuntimeError("ffmpeg 编码失败")
    return {"mp4": str(out_mp4), "frames": n_anim, "duration_s": round(n_anim / fps, 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", default=str(ROOT / "promo" / "replay_v2.mp4"))
    args = ap.parse_args()

    matches = record_budget_matches(Path(args.checkpoint))
    def rank(m):
        rb = 1.0 if m["result"] == "win" else (0.6 if m["result"] == "draw" else 0.2)
        return rb + min(1.0, m["game_hours"] / 6.0) * 0.4 + min(1.0, sum(m["losses"]) / 30000.0) * 0.4
    chosen = max(matches, key=rank)
    # Annotate max_h from env cap (48)
    chosen["max_h"] = 48
    info = render_budget_video(chosen, Path(args.checkpoint), Path(args.out), ROOT / "promo" / "replay_stills_v2")
    summary = [{k: m[k] for k in ("match_idx", "model_side", "result", "game_hours", "losses", "own_loss_share")} for m in matches]
    report = {"chosen": {k: chosen[k] for k in ("model_side", "result", "game_hours", "losses", "own_loss_share")},
              "all_4_matches": summary, "video": info}
    (Path(args.out).parent / "replay_v2_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
