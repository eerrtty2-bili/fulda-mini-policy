"""Generate v2 PPO promo images (banner, param compare, architecture, final scorecard, difficulty ladder)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.make_promo_v2 import draw_banner_v2, draw_param_v2, draw_arch_v2  # noqa: E402

PROMO = ROOT / "promo" / "v2"
PROMO.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False


def draw_scorecard(report: dict) -> Path:
    hard = report["tiers"]["hard"]["bench_6h_eval"]
    c12 = report["confirm_12h_fresh_seeds"]["hard"]
    f48 = report["hard_full_48h_eval"]
    cs = report["csharp_onnx_verify"]["hard"]
    ex = report["tiers"]["hard"]["export"]

    fig, ax = plt.subplots(figsize=(11.5, 8), dpi=140)
    fig.patch.set_facecolor("#091820")
    ax.set_facecolor("#091820")
    ax.axis("off")
    ax.text(0.5, 0.95, "v2 PPO 强化小模型 · 实测成绩单", ha="center", color="#ECF5F8", fontsize=23, fontweight="bold", transform=ax.transAxes)
    int8_mb = ex["int8_size_mb"]
    ax.text(0.5, 0.90, f"参数量 4.28M（非LLM） | INT8 ONNX {int8_mb:.2f}MiB | C# 内嵌 fp32/INT8 双验证通过 | 单时刻硬上限 24 条",
            ha="center", color="#38D6E8", fontsize=12.5, transform=ax.transAxes)

    h2h_p = ROOT / "runs/v23_ppo/head_to_head.json"
    h2h = json.loads(h2h_p.read_text(encoding="utf-8")) if h2h_p.exists() else []
    h24 = next((x for x in h2h if x.get("a_label") == "ppo_iter24"), None)
    ok_bool = "是" if (cs['int8']['budget_respected'] and cs['fp32']['budget_respected']) else "否"
    h2h_big = f"困难档直接对战普通(BC)档：{h24['a_wins']} 胜 {h24['b_wins']} 负" if h24 else "已做闭环评测"
    h2h_sub = (f"胜率 {h24['a_win_rate']*100:.1f}% | 困难档己方战损占比 {h24['a_mean_loss_share']*100:.1f}%" if h24 else "")
    rows = [
        ("指令预算纪律", f"单时刻最大指令 ≤24 条（C# 实测最大 {cs['int8']['max_orders_seen']} 条）",
         f"预算硬上限全部遵守：{ok_bool}（fp32 与 INT8 均通过）"),
        ("PPO 强化提升（两两直接对战 24 局）", h2h_big, h2h_sub),
        ("对脚本老师 · 全新种子 12h 窗口", f"胜 {c12['wins']} · 平 {c12['draws']} · 负 {c12['losses']}",
         f"己方平均战损占比 {c12['mean_own_loss_share']*100:.1f}% | 局均 {c12['mean_game_hours']:.2f}h"),
        ("对脚本老师 · 完整 48h 官方规则", f"胜 {f48['wins']} · 平 {f48['draws']} · 负 {f48['losses']}",
         f"局均时长 {f48['mean_game_hours']:.2f}h | 己方战损占比 {f48['mean_own_loss_share']*100:.1f}%（超时交换比结算）"),
    ]
    y = 0.80
    for title, big, sub in rows:
        ax.text(0.07, y, title, color="#F5B445", fontsize=14, fontweight="bold", transform=ax.transAxes)
        ax.text(0.07, y - 0.052, big[:44], color="#ECF5F8", fontsize=15.5, fontweight="bold", transform=ax.transAxes)
        ax.text(0.07, y - 0.092, sub[:62], color="#A4C2CC", fontsize=12, transform=ax.transAxes)
        y -= 0.185
    out = PROMO / "v2_04_scorecard.png"
    fig.savefig(out, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out


def draw_ladder(report: dict) -> Path:
    labels = ["简单 easy", "普通 medium", "困难 hard"]
    tiers = [report["tiers"][t]["bench_6h_eval"] for t in ("easy", "medium", "hard")]
    win_rates = [t["win_rate"] * 100 for t in tiers]
    loss_shares = [t["mean_own_loss_share"] * 100 for t in tiers]

    x = np.arange(3)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), dpi=140)
    fig.patch.set_facecolor("#091820")
    colors = ["#6BB8C8", "#F5B445", "#38D6E8"]
    for ax, vals, title, fmt in ((axes[0], win_rates, "对脚本老师胜率 (%)", "{:.0f}%"),
                                 (axes[1], loss_shares, "己方平均战损占比 (%, 越低越强)", "{:.1f}%")):
        ax.set_facecolor("#091820")
        bars = ax.bar(x, vals, color=colors, width=0.58)
        ax.set_xticks(x, labels, color="#ECF5F8", fontsize=13, fontweight="bold")
        ax.set_title(title, color="#ECF5F8", fontsize=14, pad=12, fontweight="bold")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + max(vals) * 0.03 + 0.5, fmt.format(v),
                    ha="center", color="#ECF5F8", fontsize=14, fontweight="bold")
        ax.set_ylim(0, max(max(vals) * 1.3, 12))
        ax.tick_params(axis="y", colors="#A4C2CC")
        for s in ax.spines.values():
            s.set_color("#28505E")
    fig.suptitle("三档人机难度梯度（同一评测种子、6h 窗口、各 12 局、先后手各半）", color="#ECF5F8", fontsize=16, fontweight="bold", y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = PROMO / "v2_05_difficulty_ladder.png"
    fig.savefig(out, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out


def draw_h2h() -> Path | None:
    h2h_p = ROOT / "runs/v23_ppo/head_to_head.json"
    if not h2h_p.exists():
        return None
    arr = json.loads(h2h_p.read_text(encoding="utf-8"))
    labels_map = {"ppo_iter12": "PPO 第12轮", "ppo_iter20": "PPO 第20轮", "ppo_iter24": "PPO 第24轮 (困难)"}
    items = [(labels_map.get(x["a_label"], "简单 easy (早期)") if x.get("b_label") != "medium_bc" else "简单 easy (对普通档)",
              x["a_win_rate"] * 100, x["a_wins"], x["b_wins"]) for x in arr]
    # Order for clean visual: easy first, then medium->hard progression
    items.sort(key=lambda t: t[1])
    fig, ax = plt.subplots(figsize=(10.5, 5.5), dpi=140)
    fig.patch.set_facecolor("#091820")
    ax.set_facecolor("#091820")
    y = np.arange(len(items))
    vals = [t[1] for t in items]
    cols = ["#4E7A8A" if v < 50 else ("#6BB8C8" if v == 50 else "#38D6E8") for v in vals]
    ax.barh(y, vals, color=cols, height=0.6)
    ax.axvline(50, color="#F5B445", linestyle="--", linewidth=1.8)
    for b, t in zip(ax.patches, items):
        ax.text(t[1] + 1.0, b.get_y() + b.get_height() / 2, f"{t[1]:.1f}%（{t[2]}胜{t[3]}负）",
                va="center", color="#ECF5F8", fontsize=12, fontweight="bold")
    ax.set_yticks(y, [t[0] for t in items], color="#ECF5F8", fontsize=12)
    ax.set_xlim(0, 95)
    ax.tick_params(axis="x", colors="#A4C2CC")
    for s in ax.spines.values():
        s.set_color("#28505E")
    ax.set_title("各候选模型直接对战普通(BC)档的胜率（每组 24 局，6h 窗口，先后手各半）", color="#ECF5F8", fontsize=14, pad=14, fontweight="bold")
    fig.tight_layout()
    out = PROMO / "v2_06_head_to_head.png"
    fig.savefig(out, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out


def main() -> None:
    rp = ROOT / "runs" / "v23_ppo" / "final_v2_report.json"
    paths = [draw_banner_v2(), draw_param_v2(), draw_arch_v2()]
    if rp.exists():
        rep = json.loads(rp.read_text(encoding="utf-8"))
        paths += [draw_scorecard(rep), draw_ladder(rep)]
    h2 = draw_h2h()
    if h2:
        paths.append(h2)
    for p in paths:
        print("WROTE", p)


if __name__ == "__main__":
    main()
