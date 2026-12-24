"""Generate promotional images for the Fulda mini-policy project.

- Uses pre-generated AI art backgrounds in promo/assets/ (keeps the corner AI label untouched).
- Uses crisp local Chinese fonts (Microsoft YaHei) for typography & real data for charts.
- Safe to re-run as A/B and v1 results appear; only renders sections whose data exists.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
PROMO = ROOT / "promo"
PROMO.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT))

from fulda_ai.models import build_model, make_config, parameter_report  # noqa: E402

FONT_REG = r"C:\Windows\Fonts\msyh.ttc"
FONT_BOLD = r"C:\Windows\Fonts\msyhbd.ttc"

CYAN = (56, 214, 232)
AMBER = (245, 180, 69)
WHITE = (236, 245, 248)
MUTED = (164, 194, 204)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False


def font(size: int, bold: bool = False):
    return ImageFont.truetype(FONT_BOLD if bold else FONT_REG, size)


def draw_banner() -> Path:
    bg = Image.open(PROMO / "assets" / "banner_bg_raw.png").convert("RGBA")
    draw = ImageDraw.Draw(bg)
    # Left dark panel for readability (never near bottom-left label at y~595)
    draw.rounded_rectangle([46, 48, 580, 478], radius=24, fill=(7, 20, 28, 175), outline=(56, 214, 232, 70), width=2)
    draw.text((76, 74), "富尔达微型指挥脑", font=font(62, True), fill=WHITE)
    rep = parameter_report(build_model(make_config("c_base")))
    m_str = f"{rep['deploy_actor_no_value'] / 1e6:.2f}M"
    draw.text((78, 154), f"FULDA MINI POLICY · {m_str}", font=font(26, True), fill=AMBER)
    draw.line([(78, 198), (536, 198)], fill=(56, 214, 232, 140), width=2)
    bullets = [
        "200,000 兵员实体全量输入",
        "模型自己决定 Top-K 读谁（非规则硬筛）",
        "MiniMind 骨架改件 + 循环记忆",
        "无 LLM 词表 · ONNX 直接嵌回游戏",
    ]
    y = 220
    for b in bullets:
        draw.ellipse([80, y + 13, 90, y + 23], fill=CYAN)
        draw.text((102, y), b, font=font(25, False), fill=WHITE)
        y += 56
    out = PROMO / "01_github_banner.png"
    bg.convert("RGB").save(out)
    return out


def draw_param_compare() -> Path:
    rep = parameter_report(build_model(make_config("c_base")))
    ours_m = rep["deploy_actor_no_value"] / 1e6
    labels = ["本项目部署模型\n(纯决策网络, 非LLM)", "MiniMind 入门 LLM\n(约 26M 参数级)", "MiniMind 经典 LLM\n(官方标称 64M)", "常见轻量文本 LLM\n(0.5B 级 ≈ 494M)"]
    vals = [ours_m, 26.0, 64.0, 494.0]
    colors = ["#38D6E8", "#4E7A8A", "#35606F", "#223D4A"]

    fig, ax = plt.subplots(figsize=(11.5, 6.8), dpi=150)
    fig.patch.set_facecolor("#091820")
    ax.set_facecolor("#091820")
    bars = ax.barh(range(len(labels))[::-1], vals, color=colors, height=0.62, edgecolor="none")
    ax.set_xscale("log")
    ax.set_yticks(range(len(labels))[::-1], labels, color="#ECF5F8", fontsize=12)
    ax.set_xlim(1, 1200)
    ax.set_xlabel("参数量（百万，对数坐标，仅作数量级直观对比，任务类型不同）", color="#A4C2CC", fontsize=11)
    ax.tick_params(axis="x", colors="#A4C2CC")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.2, color="#38D6E8")
    for b, v in zip(bars, vals):
        txt = f"{v:.2f}M" if v < 10 else f"{v:.0f}M"
        ax.text(v * 1.08, b.get_y() + b.get_height() / 2, txt, va="center", color="#F5B445" if v < 10 else "#ECF5F8",
                fontsize=13, fontweight="bold")
    ratio_str = int(494 / ours_m)
    ax.set_title(f"把「参数量」省下来，让模型在 20 万兵员战场里决策对抗\n部署策略参数实测 {rep['deploy_actor_no_value']:,}（约 {ours_m:.2f}M，约为 0.5B LLM 的 1/{ratio_str}）",
                 color="#ECF5F8", fontsize=15, fontweight="bold", pad=18)
    out = PROMO / "02_param_compare.png"
    plt.tight_layout()
    plt.savefig(out, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out


def draw_architecture() -> Path:
    fig, ax = plt.subplots(figsize=(13.6, 9.2), dpi=150)
    ax.set_xlim(0, 17)
    ax.set_ylim(0, 11.5)
    ax.axis("off")
    fig.patch.set_facecolor("#F6F9FA")

    def box(x, y, w, h, title, sub="", fc="#E6F7FA", ec="#1B9AAA"):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.18", fc=fc, ec=ec, lw=2)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h * 0.68 if sub else y + h / 2, title, ha="center", va="center", fontsize=13, fontweight="bold", color="#102A33")
        if sub:
            ax.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center", fontsize=10.2, color="#33555F", linespacing=1.35)

    def arrow(x1, y1, x2, y2, dashed=False, color="#2A6F7B"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=16, lw=2,
                                    linestyle="--" if dashed else "-", color=color, shrinkA=2, shrinkB=2))

    ax.text(8.5, 11.05, "方案 C：全量输入 · 模型自选精读 · 循环记忆（+ 可剥离 JEPA 辅助训练）", ha="center", va="center",
            fontsize=17, fontweight="bold", color="#102A33")

    box(0.5, 4.6, 3.0, 1.7, "全部 20 万实体输入", "不做规则预筛 · 28 维/实体", fc="#DDF3F7")
    box(4.4, 4.6, 2.9, 1.7, "共享实体编码器", "同一 MLP 并行编码全部 N")
    box(8.2, 6.2, 3.5, 1.9, "全局注意力汇聚", "16 个摘要槽看遍全部 N\n宏观兵力动向永不漏", fc="#E8F4EA", ec="#2E8B57")
    box(8.2, 2.3, 3.5, 1.9, "上下文路由器", "局势 FiLM 调制打分\n自选 Top-K=512 精读", fc="#FFF3DF", ec="#D68A1E")
    box(13.0, 5.3, 3.4, 1.9, "方案 C 混合主干", "受令槽自注意力/交叉注意力\n+ DeltaNet 循环记忆层", fc="#E4F0FA", ec="#2B6CB0")
    box(13.0, 1.9, 3.4, 1.9, "动作输出（共享头）", "6 类指令分布\n连续目标点 (x,y) 回归", fc="#FCE8E6", ec="#C0564B")
    box(4.0, 8.9, 7.8, 1.4, "JEPA 潜空间预测辅助头（训练专用，部署时剥离）",
        "当前 latent + 动作摘要 → 预测下一时刻 latent（EMA 目标编码器）", fc="#F3F0FA", ec="#805AD5")

    arrow(3.5, 5.45, 4.4, 5.45)
    arrow(7.3, 5.9, 8.2, 7.0)
    arrow(7.3, 5.0, 8.2, 3.3)
    arrow(11.7, 7.1, 13.0, 6.3)
    arrow(11.7, 3.2, 13.0, 5.7)
    arrow(14.7, 5.3, 14.7, 3.8)
    arrow(5.8, 6.3, 5.8, 8.9, dashed=True, color="#805AD5")
    arrow(11.8, 9.25, 14.1, 7.2, dashed=True, color="#805AD5")

    ax.text(8.5, 0.55, "读取复杂度 O(N·d + M² + M·K)：不计算 20 万 × 20 万 注意力矩阵；同骨架 ONNX CPU 全量前向实测约 31 ms",
            ha="center", fontsize=11.2, color="#33555F")
    out = PROMO / "03_architecture.png"
    plt.tight_layout()
    plt.savefig(out, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out


def draw_ab_curves() -> Path | None:
    base = ROOT / "runs" / "ab_frontline_geo"
    sfile = base / "summary.json"
    if not sfile.exists():
        return None
    summary = json.loads(sfile.read_text(encoding="utf-8"))
    if len(summary.get("experiments", {})) < 2:
        return None

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8), dpi=150)
    fig.patch.set_facecolor("#091820")
    colors = {"A_jepa_0.1": "#38D6E8", "B_jepa_0.0": "#F5B445"}
    names = {"A_jepa_0.1": "方案 C + JEPA 0.1", "B_jepa_0.0": "方案 C（JEPA=0）"}

    for tag, exp in summary["experiments"].items():
        vfile = base / f"exp_{tag}" / "val_metrics.jsonl"
        if not vfile.exists():
            continue
        vals = [json.loads(l) for l in vfile.read_text(encoding="utf-8").splitlines() if l.strip()]
        xs = [v["step"] for v in vals]
        axes[0].plot(xs, [v["cmd_acc"] for v in vals], marker="o", color=colors[tag], label=names[tag], lw=2.5)
        axes[1].plot(xs, [v["pos_target_err_km"] for v in vals], marker="s", color=colors[tag], label=names[tag], lw=2.5)

    axes[0].set_title("验证集指令准确率", color="#ECF5F8", fontsize=13)
    axes[1].set_title("位置类目标点平均误差 (km，越低越好)", color="#ECF5F8", fontsize=13)

    xpos = [0, 1]
    w = 0.32
    for i, tag in enumerate(("A_jepa_0.1", "B_jepa_0.0")):
        e = summary["experiments"][tag]
        s0 = e["closed_loop_per_opponent"].get("script:0", {}).get("score_rate", 0)
        s1 = e["closed_loop_per_opponent"].get("script:1", {}).get("score_rate", 0)
        axes[2].bar([x - 0.18 for x in xpos[i:i+1]], [s0], width=0.32, color=colors[tag], alpha=0.85)
        # explicit grouped positions for clarity
    axes[2].clear()
    s0_vals = [summary["experiments"][t]["closed_loop_per_opponent"].get("script:0", {}).get("score_rate", 0) for t in ("A_jepa_0.1", "B_jepa_0.0")]
    s1_vals = [summary["experiments"][t]["closed_loop_per_opponent"].get("script:1", {}).get("score_rate", 0) for t in ("A_jepa_0.1", "B_jepa_0.0")]
    xx = [0, 1]
    axes[2].bar([v - w / 2 for v in xx], s0_vals, width=w, label="对阵 均衡 script:0", color="#4FD1C5")
    axes[2].bar([v + w / 2 for v in xx], s1_vals, width=w, label="对阵 强攻 script:1", color="#F5B445")
    axes[2].set_xticks(xx, ["方案 C + JEPA 0.1", "方案 C（JEPA=0）"], color="#ECF5F8", fontsize=10)
    axes[2].set_ylim(0, 1.0)
    axes[2].set_title("闭环实战得分率（越高越好）", color="#ECF5F8", fontsize=13)
    axes[2].legend(facecolor="#091820", labelcolor="#ECF5F8", fontsize=9)

    for ax in axes[:2]:
        ax.set_facecolor("#0E2430")
        ax.tick_params(colors="#A4C2CC")
        ax.legend(facecolor="#091820", labelcolor="#ECF5F8", fontsize=9)
        for sp in ax.spines.values():
            sp.set_color("#2A4B58")
    axes[2].set_facecolor("#0E2430")
    axes[2].tick_params(axis="y", colors="#A4C2CC")
    for sp in axes[2].spines.values():
        sp.set_color("#2A4B58")
    fig.suptitle("两组同预算初步对照（同种子 42 · 同数据流 · 各 300 步 BC）", color="#ECF5F8", fontsize=16, fontweight="bold")
    out = PROMO / "04_ab_comparison.png"
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out


def draw_scorecard() -> Path | None:
    rfile = ROOT / "runs" / "v1_usable_geo" / "report.json"
    if not rfile.exists():
        return None
    rep = json.loads(rfile.read_text(encoding="utf-8"))
    if "final" not in rep:
        return None
    f = rep["final"]
    conf = f["confirmation_closed_per_opponent"]
    val = f.get('confirmation_val', {})
    bg = Image.open(PROMO / "assets" / "poster_bg_raw.png").convert("RGBA")

    import torch
    best_ck = torch.load(rep["final"]["best_ckpt"], map_location="cpu", weights_only=False)
    params = parameter_report(build_model(best_ck["model_config"]))["deploy_actor_no_value"]
    m_lbl = f"{params/1e6:.2f}M"
    # Top typography (above battle scene, well clear of bottom-left AI label)
    draw = ImageDraw.Draw(bg)
    draw.text((56, 64), f"{m_lbl} 参数，能指挥 20 万大军吗？", font=font(50, True), fill=WHITE)
    draw.text((58, 132), "非 LLM · 纯决策网络 · MiniMind 改件", font=font(28, True), fill=CYAN)
    draw.text((58, 178), "20 万实体全量输入 / 自选 Top-K 精读 / 循环记忆", font=font(24, False), fill=MUTED)

    # Bottom summary card above the watermark label (watermark sits near y~1490)
    card_y1, card_y2 = 1180, 1455
    overlay = Image.new("RGBA", bg.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    od.rounded_rectangle([40, card_y1, 984, card_y2], radius=22, fill=(6, 20, 28, 215), outline=(56, 214, 232, 120), width=2)
    bg = Image.alpha_composite(bg, overlay)
    draw = ImageDraw.Draw(bg)

    int8_p = Path(f["exported_int8_onnx"])
    param_line = (f"部署参数：{params:,}   |   INT8 模型仅 {int8_p.stat().st_size/1024**2:.2f} MB"
                  if int8_p.exists() else f"部署参数：{params:,}")
    ov = f.get("confirmation_closed_overall", {})
    lines = [
        (param_line, AMBER),
        (f"新种子总胜率：{ov.get('win_rate', 0)*100:.1f}%（{ov.get('wins',0)}胜{ov.get('losses',0)}负，共 {ov.get('games', 0)} 局）", WHITE),
    ]
    y = card_y1 + 18
    for txt, col in lines:
        draw.text((66, y), txt, font=font(24, True), fill=col)
        y += 38
    draw.text((66, y + 4), "独立新种子检验（每对手 8 局，交换先后手阵营）：", font=font(20, True), fill=MUTED)
    y += 36
    for key, label in (("script:0", "对 均衡老师"), ("script:1", "对 强攻老师"), ("script:2", "对 防守老师")):
        v = conf.get(key, {})
        s = f"{label}：{v.get('wins',0)}胜{v.get('losses',0)}负（胜率 {v.get('win_rate',0)*100:.0f}%）"
        draw.text((66, y), s, font=font(23, True), fill=WHITE)
        y += 34

    out = PROMO / "05_v1_scorecard_poster.png"
    bg.convert("RGB").save(out)
    return out


def main() -> None:
    made = [str(draw_banner()), str(draw_param_compare()), str(draw_architecture())]
    ab = draw_ab_curves()
    if ab is not None:
        made.append(str(ab))
    sc = draw_scorecard()
    if sc is not None:
        made.append(str(sc))
    print(json.dumps({"generated": made}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
