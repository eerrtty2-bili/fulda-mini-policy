"""Generate v2.1 promo images (small-budget commander) into promo/v2 without touching v1 images."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image, ImageDraw

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.make_promo_materials import font, CYAN, AMBER, WHITE, MUTED  # noqa: E402
from fulda_ai.models.budget_policy import BudgetCommandModel, parameter_report_budget  # noqa: E402
from fulda_ai.budget_train import make_budget_config  # noqa: E402

PROMO = ROOT / "promo" / "v2"
PROMO.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False


def actor_m() -> float:
    return parameter_report_budget(BudgetCommandModel(make_budget_config(command_budget=24)))["deploy_actor_no_value"] / 1e6


def draw_banner_v2() -> Path:
    bg = Image.open(ROOT / "promo" / "assets" / "banner_bg_raw.png").convert("RGBA")
    draw = ImageDraw.Draw(bg)
    draw.rounded_rectangle([46, 40, 640, 492], radius=24, fill=(7, 20, 28, 182), outline=(56, 214, 232, 80), width=2)
    draw.text((76, 62), "富尔达微型指挥脑 v2", font=font(56, True), fill=WHITE)
    draw.text((78, 138), f"{actor_m():.2f}M 参数 · 非 LLM · 纯决策网络", font=font(27, True), fill=AMBER)
    draw.line([(78, 186), (592, 186)], fill=(56, 214, 232, 140), width=2)
    bullets = [
        "20 万兵员全量输入，注意力自主取舍",
        "单时刻 ≤24 条指令，最细精确到单兵",
        "不画目标点：按高程/坡度/掩体选地形",
        "7:3 战损压制 / 6h 阵地 / 48h 长局",
    ]
    y = 210
    for b in bullets:
        draw.ellipse([82, y + 12, 92, y + 22], fill=CYAN)
        draw.text((104, y), b, font=font(24, False), fill=WHITE)
        y += 62
    out = PROMO / "v2_01_banner.png"
    bg.convert("RGB").save(out)
    return out


def draw_param_v2() -> Path:
    ours = actor_m()
    labels = ["本模型 v2 部署 actor\n(非LLM决策网络)", "本模型 v1\n(第一版)", "MiniMind 入门 LLM\n(26M 级)", "MiniMind 官方 64M", "0.5B 文本 LLM\n(≈494M)"]
    vals = [ours, 3.84, 26.0, 64.0, 494.0]
    colors = ["#38D6E8", "#6BB8C8", "#4E7A8A", "#35606F", "#223D4A"]
    fig, ax = plt.subplots(figsize=(11.5, 6.8), dpi=150)
    fig.patch.set_facecolor("#091820")
    ax.set_facecolor("#091820")
    bars = ax.barh(range(len(labels))[::-1], vals, color=colors, height=0.62)
    ax.set_xscale("log")
    ax.set_xlim(1, 1500)
    ax.axvline(18, color="#F5B445", linestyle="--", linewidth=2)
    ax.text(18.8, 3.65, "用户目标上限 18M", color="#F5B445", fontsize=13, fontweight="bold")
    for b, v in zip(bars, vals):
        ax.text(v * 1.08, b.get_y() + b.get_height() / 2, f"{v:.2f}M", va="center", color="#ECF5F8", fontsize=14, fontweight="bold")
    ax.set_yticks(range(len(labels))[::-1], labels, color="#ECF5F8", fontsize=12)
    ax.tick_params(axis="x", colors="#A4C2CC")
    for s in ax.spines.values():
        s.set_color("#28505E")
    ax.set_title(f"参数量对比（对数轴）：v2 仅 {ours:.2f}M，比 18M 目标小 {18/ours:.1f} 倍", color="#ECF5F8", fontsize=17, pad=18, fontweight="bold")
    fig.tight_layout()
    out = PROMO / "v2_02_param_compare.png"
    fig.savefig(out, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out


def draw_arch_v2() -> Path:
    fig, ax = plt.subplots(figsize=(13, 8), dpi=140)
    fig.patch.set_facecolor("#091820")
    ax.set_facecolor("#091820")
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 8)
    ax.axis("off")

    def box(x, y, w, h, title, lines, fc="#12303E", ec="#38D6E8"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08", facecolor=fc, edgecolor=ec, linewidth=1.8))
        ax.text(x + w / 2, y + h - 0.28, title, ha="center", va="top", color="#ECF5F8", fontsize=12.5, fontweight="bold")
        for i, ln in enumerate(lines):
            ax.text(x + w / 2, y + h - 0.68 - i * 0.32, ln, ha="center", va="top", color="#BFE3EC", fontsize=10)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=16, color="#F5B445", linewidth=2))

    ax.text(6.5, 7.65, "v2.1 预算指令架构：4.28M 参数如何把 20 万兵员压缩成 24 条命令", ha="center", color="#ECF5F8", fontsize=17, fontweight="bold")
    box(0.3, 4.4, 2.9, 2.7, "全量观测输入", ["200,000 兵员 × 40 特征", "128 地理上下文块 × 36", "256 中性地形网格 × 16", "对局时间 / 昼夜节律"])
    box(3.7, 4.4, 2.9, 2.7, "全量流前端 (自取舍)", ["可学习路由自读 Top-512", "+16 全局摘要 token", "3 层上下文交叉注意力", "DeltaNet 循环记忆"])
    box(7.1, 4.4, 2.6, 2.7, "K=24 指令槽查询", ["槽位角色分组：", "步兵9 · 装甲6", "侦察3 · 支援6", "交叉注意力读战场"])
    box(10.2, 4.4, 2.6, 2.7, "每槽输出", ["是否下达 apply", "源/目的候选网格指针", "精细偏移 (±4/±5km)", "半径·兵种·命令类型"])

    box(2.2, 0.8, 8.6, 2.6, "C# 环境侧硬约束（神经网络无法绕过）", [
        "1. 每决策时刻最多执行 K=24 条命令，超出直接截断",
        "2. claimStamp 保证每个兵员同一时刻只接 1 条命令（不重复指派）",
        "3. 作用半径 4 档：0km(仅最近1名单兵) / 0.4km / 1.5km / 4.0km",
        "4. 胜负判定：7:3 战损压制(可调8:2) · 歼灭 · 有利地形6h · 总上限48h",
    ], fc="#132A24", ec="#6EE682")

    arrow(3.2, 5.75, 3.7, 5.75)
    arrow(6.6, 5.75, 7.1, 5.75)
    arrow(9.7, 5.75, 10.2, 5.75)
    arrow(11.5, 4.4, 10.8, 3.4)
    out = PROMO / "v2_03_architecture.png"
    fig.tight_layout()
    fig.savefig(out, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out


def draw_scorecard_v2() -> Path | None:
    rp = ROOT / "runs" / "v22_final" / "report.json"
    if not rp.exists():
        return None
    rep = json.loads(rp.read_text(encoding="utf-8"))
    sel = rep["selection_eval"]["per_opponent"]["script:0"]
    conf = rep["confirmation_eval"]["per_opponent"]["script:0"]
    fv = rep["bc"]["final_val"]
    cs = rep["csharp_onnx_verify"]
    m = rep["onnx_meta"]

    fig, ax = plt.subplots(figsize=(11, 7.5), dpi=140)
    fig.patch.set_facecolor("#091820")
    ax.set_facecolor("#091820")
    ax.axis("off")
    ax.text(0.5, 0.95, "v2 预算指挥小模型 · 首版实测成绩单", ha="center", color="#ECF5F8", fontsize=22, fontweight="bold", transform=ax.transAxes)
    ax.text(0.5, 0.90, f"参数量 {actor_m():.2f}M  |  INT8 ONNX 体积 {m.get('export_report', {}).get('int8_size_mb', 4.887):.2f}MB (MiB)  |  C# 内嵌运行验证通过", ha="center", color="#38D6E8", fontsize=13, transform=ax.transAxes)

    cards = [
        ("指令预算纪律", f"单时刻最大指令 {max(sel['max_orders_seen'], conf['max_orders_seen'])} / 24", f"预算硬上限遵守：{'是' if cs['budget_respected'] else '否'}（含 C# 端 ONNX 内嵌实测）"),
        ("选择集 (8局, 上限12h)", f"胜 {sel['wins']} · 平 {sel['draws']} · 负 {sel['losses']}", f"局均 {sel['mean_game_hours']:.2f} 游戏小时 | 己损占比 {sel['mean_own_loss_share']*100:.1f}%"),
        ("新种子确认集 (8局)", f"胜 {conf['wins']} · 平 {conf['draws']} · 负 {conf['losses']}", f"局均 {conf['mean_game_hours']:.2f} 游戏小时 | 己损占比 {conf['mean_own_loss_share']*100:.1f}%"),
        ("验证集拟合 (教师为基线)", f"源位置误差 {fv['src_err_km']:.1f}km · 目标误差 {fv['dst_err_km']:.1f}km", f"命令类型准确率 {fv['order_acc']*100:.1f}% · 下达判断 {fv['apply_acc']*100:.1f}%"),
    ]
    y = 0.78
    for title, big, sub in cards:
        ax.text(0.08, y, title, color="#F5B445", fontsize=14, fontweight="bold", transform=ax.transAxes)
        ax.text(0.08, y - 0.055, big, color="#ECF5F8", fontsize=18, fontweight="bold", transform=ax.transAxes)
        ax.text(0.08, y - 0.098, sub, color="#A4C2CC", fontsize=12.5, transform=ax.transAxes)
        y -= 0.185
    out = PROMO / "v2_04_scorecard.png"
    fig.savefig(out, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out


def main() -> None:
    paths = [draw_banner_v2(), draw_param_v2(), draw_arch_v2()]
    sc = draw_scorecard_v2()
    if sc:
        paths.append(sc)
    for p in paths:
        print("WROTE", p)


if __name__ == "__main__":
    main()
