"""Render v3 self-play / formation-randomization summary card from runs/flex_v3/report.json."""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.make_promo_materials import font  # noqa: E402


def main() -> None:
    rep = json.loads((ROOT / "runs/flex_v3/report.json").read_text(encoding="utf-8"))
    out_dir = ROOT / "promo" / "v3"
    out_dir.mkdir(parents=True, exist_ok=True)
    W, H = 1560, 1120
    im = Image.new("RGB", (W, H), (9, 24, 32))
    d = ImageDraw.Draw(im)
    d.text((46, 34), "阵型打散 × 模型自博弈 · 灵活性对抗实测", font=font(36, True), fill=(236, 245, 248))
    d.text((48, 92), "4.28M 非 LLM 决策模型 · 新增第6指令类 Attack(进攻接敌) · 强化学习 PPO + 自博弈互训", font=font(21, True), fill=(56, 214, 232))

    fm_labels = {"scenario": "标准战线", "wide": "宽域分散", "scrambled": "全图打散"}
    y = 156
    d.text((50, y), "一、对强攻脚本老师（风格1，含进攻令）· 各阵型独立随机种子、12 局、6h 窗口", font=font(23, True), fill=(245, 180, 69))
    headers = ["阵型模式", "新自博弈模型胜率", "新模型己方战损占比", "旧困难档胜率", "旧困难档己方战损占比"]
    cols = [50, 400, 690, 980, 1250]
    for cx, h in zip(cols, headers):
        d.text((cx, y + 44), h, font=font(19, True), fill=(164, 194, 204))
    for idx, fm in enumerate(("scenario", "wide", "scrambled")):
        yy = y + 92 + idx * 56
        row = rep["cross_formation_script1"].get(fm, {})
        nw = row.get("new", {}); ow = row.get("old_hard", {})
        vals = [fm_labels[fm], f"{nw.get('win_rate',0)*100:.1f}% ({nw.get('wins',0)}胜{ nw.get('losses',0)}负)",
                f"{nw.get('mean_own_loss_share',0)*100:.1f}%", f"{ow.get('win_rate',0)*100:.1f}% ({ow.get('wins',0)}胜{ow.get('losses',0)}负)",
                f"{ow.get('mean_own_loss_share',0)*100:.1f}%"]
        for cx, v in zip(cols, vals):
            d.text((cx, yy), v, font=font(22, True), fill=(236, 245, 248))

    y2 = y + 300
    d.text((50, y2), "二、模型直接互相对抗：新自博弈模型 vs 旧困难档（每组 24 局、随机种子、6h 窗口）", font=font(23, True), fill=(245, 180, 69))
    for idx, h in enumerate(rep.get("head_to_head", [])):
        yy = y2 + 50 + idx * 56
        txt = (f"{fm_labels.get(h['formation_mode'], h['formation_mode'])}：新模型 {h['a_wins']} 胜 {h['b_wins']} 负"
               f"（胜率 {h['a_win_rate']*100:.1f}%，新模型己方战损占比 {h['a_mean_loss_share']*100:.1f}%）")
        d.text((56, yy), txt, font=font(23, True), fill=(236, 245, 248))

    d.rounded_rectangle([44, H - 210, W - 44, H - 32], radius=16, fill=(16, 42, 56), outline=(56, 214, 232), width=2)
    notes = [
        f"训练方式：24 轮自博弈 PPO（3 车道模型左右互搏双方同训 + 2 车道历史模型池 + 3 车道随机风格脚本老师）",
        f"阵型配比：25% 标准战线 / 35% 宽域分散 / 40% 全图打散（营级编队整体撒开）；作用半径 0/3/10/30km；每局随机种子",
        "模型参数 4.28M（actor 4,282,999），INT8 ONNX 约 4.9 MiB；C# 端每时刻硬上限 24 条指令已验证。",
        "说明：所有数字均为自动对局实测，样本量有限存在波动，对手为脚本或历史模型版本。",
    ]
    for i, t in enumerate(notes):
        d.text((64, H - 194 + i * 40), t, font=font(20, False), fill=(210, 230, 240))

    out = out_dir / "v3_01_flex_scorecard.png"
    im.save(out)
    print("WROTE", out)


if __name__ == "__main__":
    main()
