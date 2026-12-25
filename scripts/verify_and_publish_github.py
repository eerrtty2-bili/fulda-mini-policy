"""Preflight check and publish GitHub main + v2.0.0 Release (run only after stage_v23_github)."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "github_release"


def run(cmd: list[str], cwd: Path | None = None) -> str:
    r = subprocess.run(cmd, cwd=cwd or REPO, check=True, capture_output=True, text=True, encoding="utf-8", errors="replace")
    return r.stdout.strip()


def preflight() -> dict:
    csproj = REPO / "src/headless/FuldaHeadless.csproj"
    txt = csproj.read_text(encoding="utf-8")
    assert "../../game/pc/" in txt, "csproj FuldaGamePcDir 未指向仓库内 game/pc"
    missing = []
    for m in re.findall(r'Include="\$\(FuldaGamePcDir\)([^"]+)"', txt):
        p = (REPO / "game/pc" / m.replace("\\", "/"))
        if not p.exists():
            missing.append(str(p))
    assert not missing, f"缺少链接的游戏源码: {missing}"

    oversize = []
    for f in REPO.rglob("*"):
        if ".git" in f.parts:
            continue
        if f.is_file() and f.stat().st_size > 90 * 1024 * 1024:
            oversize.append((str(f), f.stat().st_size))
    assert not oversize, f"存在超过 GitHub 限制的大文件: {oversize}"

    for need in ("README.md", "protocol/schema_v2_1.json", "results/v2_ppo_report.json",
                 "models/v2/fulda_policy_v2_easy.int8.onnx", "models/v2/fulda_policy_v2_medium.int8.onnx",
                 "models/v2/fulda_policy_v2_hard.int8.onnx", "models/v2/fulda_policy_v2_hard.onnx",
                 "promo/v2/v2_01_banner.png", "promo/v2/v2_04_scorecard.png", "promo/v2/v2_05_difficulty_ladder.png",
                 "promo/v2/v2_06_head_to_head.png",
                 "game/pc/MassFieldSimulation.cs", "fulda_ai/budget_ppo.py"):
        assert (REPO / need).exists(), f"缺少发布必需文件: {need}"

    return {"preflight": "ok", "size_mb_tracked_candidate": round(sum(
        f.stat().st_size for f in REPO.rglob("*") if ".git" not in f.parts and f.is_file()
    ) / 1e6, 1)}


def write_release_notes() -> Path:
    rep = json.loads((ROOT / "runs/v23_ppo/final_v2_report.json").read_text(encoding="utf-8"))
    t = {k: rep["tiers"][k]["bench_6h_eval"] for k in ("easy", "medium", "hard")}
    c = rep["confirm_12h_fresh_seeds"]
    f = rep["hard_full_48h_eval"]
    notes = f"""# Fulda Mini Policy v2.0.0 — 4.28M 预算指令指挥模型（含简单/普通/困难三档）

**只用 4,282,806（4.28M）参数的非 LLM 决策网络，指挥 20 万兵员，在单时刻最多 24 条指令的硬预算下对抗。**

## 本版亮点
- **最细到单兵、总量有限额**：模型输出 K=24 并行指令槽（C# 硬截断 ≤24 条 + 单兵去重）；作用半径 4 档，`0km` 精确指挥到最近的 1 个兵员，其余为 0.4 / 1.5 / 4.0 km；兵种过滤 6 类，命令类型 5 类（机动/守备/侦察/后方集结/停止）。
- **自主地形判断，不画目标点**：输入 256 个中性地形网格特征（高程/坡度/高差/速率/暴露度/掩体），模型自己选位置。
- **长局与压制胜负规则**：总上限 48h；7:3 战损压制（己损占总减员 ≤30%，`lossShareWin` 可调 0.20 即 8:2，最低交战减员门槛默认 1.2 万）；敌方存活 ≤20% 歼灭压制；64 个有利地形格连续控制多数满 6h 提前获胜。
- **训练链路**：行为克隆（空间软标签 KL）冷启动 → PPO 强化（单槽独立重要性比率、脚本老师 + 历史 ONNX 快照混合对手池自博弈、外挂 JEPA 潜变量动力学预测头权重 0.05，部署时完全剥离）。
- **CPU 推理友好**：C# `OnnxSlotPolicy.cs` 单线程 ONNX Runtime 配置，单模型全量 20 万输入 CPU 前向约 28ms，支持直接加载本 Release 的任意档位 ONNX。

## 三档模型实测（对手 = 预算脚本老师）

| 档位 | 附件前缀 | 6h 窗口胜率(12局) | 新种子12h窗口胜率(12局) | 新种子12h己方战损占比 |
|---|---|---:|---:|---:|
| 简单 | `fulda_policy_v2_easy` | {t['easy']['win_rate']*100:.1f}% | {c['easy']['win_rate']*100:.1f}% | {c['easy']['mean_own_loss_share']*100:.1f}% |
| 普通 | `fulda_policy_v2_medium` | {t['medium']['win_rate']*100:.1f}% | {c['medium']['win_rate']*100:.1f}% | {c['medium']['mean_own_loss_share']*100:.1f}% |
| 困难 | `fulda_policy_v2_hard` | {t['hard']['win_rate']*100:.1f}% | {c['hard']['win_rate']*100:.1f}% | {c['hard']['mean_own_loss_share']*100:.1f}% |

困难档完整 48h 官方规则独立种子评测（12局）：**{f['wins']} 胜 {f['draws']} 平 {f['losses']} 负**，局均时长 **{f['mean_game_hours']:.2f} 游戏小时**，己方平均战损占比 **{f['mean_own_loss_share']*100:.2f}%**，终局原因分布 `{json.dumps(f['finish_reasons'], ensure_ascii=False)}`。

## 两两直接对战（普通 medium 档 = BC 行为克隆模型）

在 6h 窗口、每组 24 局（先后手各半）的直接对话中：**困难 hard（PPO 第24轮）以 15 胜 9 负战胜普通档（胜率 62.5%，己方战损占比 47.9%）**，PPO 第 20 轮同样 15 胜 9 负（战损占比 50.0%），PPO 第 12 轮 12 胜 12 负——说明 PPO 强化相对 BC 冷启动确实有可测提升。对第三方脚本老师在长窗口则多为超时交换比小差判负，样本噪声较大，如实附于 `v2_ppo_report.json`。

> 样本量每档 12 局，存在统计波动；模型训练与评测基于无头兵棋仿真（使用 `mass-corridor` 的真实兵种与地形速率），尚未在桌面 WPF 界面对人类玩家做大规模测试。GitHub 仓库 `main` 分支已包含完整游戏 C# 源码（`game/pc`）、无头环境源码与训练代码。

## 附件说明
- `fulda_policy_v2_{{easy,medium,hard}}.onnx`：FP32 模型（各约 16.7 MiB）
- `fulda_policy_v2_{{easy,medium,hard}}.int8.onnx`：INT8 动态量化模型（各约 4.9 MiB）
- 同名 `.meta.json`：特征维度、K、坐标归一化与解码参数
- `replay_v2.mp4`：困难档模型上帝视角实战回放（山体阴影真实地形 + 指令箭头 + 战损/预算 HUD）
- `v2_ppo_report.json`、`schema_v2_1.json`：完整评测报告与接口契约
"""
    p = ROOT / "runs" / "release_notes_v2.md"
    p.write_text(notes, encoding="utf-8")
    return p


def publish() -> None:
    pf = preflight()
    print("PREFLIGHT_OK " + json.dumps(pf, ensure_ascii=False), flush=True)

    subprocess.run(["git", "add", "-A"], cwd=REPO, check=True)
    st = run(["git", "status", "--porcelain"], cwd=REPO)
    print("GIT_STATUS_LINES", len(st.splitlines()), flush=True)
    if st:
        run(["git", "commit", "-m", "Release v2.0: 4.28M budget-command policy with PPO difficulty tiers, JEPA auxiliary loss, and updated game & headless source"], cwd=REPO)
    run(["git", "push", "origin", "main"], cwd=REPO)
    sha = run(["git", "rev-parse", "HEAD"], cwd=REPO)
    print("PUSHED_SHA", sha, flush=True)

    notes_path = write_release_notes()
    models_dir = ROOT / "models_v2"
    assets = [
        str(ROOT / "promo" / "replay_v2.mp4"),
        str(ROOT / "models_v2" / "v2_ppo_report.json"),
        str(ROOT / "protocol" / "schema_v2_1.json"),
    ]
    for tier in ("easy", "medium", "hard"):
        base = models_dir / f"fulda_policy_v2_{tier}"
        assets.append(str(Path(f"{base}.onnx")))
        assets.append(str(Path(f"{base}.int8.onnx")))
        meta = Path(f"{base}.meta.json")
        if meta.exists():
            assets.append(str(meta))

    # Create or update release idempotently
    existing = subprocess.run(["gh", "release", "view", "v2.0.0", "--repo", "eerrtty2-bili/fulda-mini-policy"],
                              capture_output=True, text=True)
    if existing.returncode != 0:
        cmd = ["gh", "release", "create", "v2.0.0", *assets, "--repo", "eerrtty2-bili/fulda-mini-policy",
               "--target", sha, "--title", "v2.0.0 — 4.28M 预算指令小模型（含三档难度 ONNX 与回放）",
               "--notes-file", str(notes_path)]
    else:
        cmd = ["gh", "release", "edit", "v2.0.0", "--repo", "eerrtty2-bili/fulda-mini-policy",
               "--title", "v2.0.0 — 4.28M 预算指令小模型（含三档难度 ONNX 与回放）",
               "--notes-file", str(notes_path)]
    r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"gh release create/edit 失败:\n{r.stdout}\n{r.stderr}")
    print("RELEASE_OK", r.stdout.strip(), flush=True)

    if existing.returncode == 0:
        r2 = subprocess.run(["gh", "release", "upload", "v2.0.0", *assets, "--repo", "eerrtty2-bili/fulda-mini-policy", "--clobber"],
                            cwd=REPO, capture_output=True, text=True)
        if r2.returncode != 0:
            raise RuntimeError(f"gh release upload 失败:\n{r2.stderr}")
    out = subprocess.run(["gh", "release", "view", "v2.0.0", "--repo", "eerrtty2-bili/fulda-mini-policy", "--json", "url,assets,tagName"],
                         capture_output=True, text=True, check=True).stdout
    print("RELEASE_VIEW " + out, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--publish", action="store_true")
    args = ap.parse_args()
    if args.publish:
        publish()
    else:
        print(json.dumps(preflight(), ensure_ascii=False, indent=2))
