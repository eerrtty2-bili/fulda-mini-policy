"""Stage v2 (schema 2.1.0, budget commander + PPO tiers) into github_release/ without touching v1 archive files.

Only stages files; git commit/push/release are executed explicitly after verification.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "github_release"


def copy_tree_clean(src: Path, dst: Path, ignore_names: set[str]) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns(*ignore_names))


def strip_details(ev: dict) -> dict:
    out = {}
    for k, v in ev.items():
        if isinstance(v, dict) and "game_details" in v:
            v = {kk: vv for kk, vv in v.items() if kk != "game_details"}
        out[k] = v
    return out


def main() -> None:
    rp = ROOT / "runs" / "v23_ppo" / "final_v2_report.json"
    if not rp.exists():
        raise SystemExit(f"缺少 {rp}，请先运行后处理流水线")
    rep = json.loads(rp.read_text(encoding="utf-8"))
    bc_rep = json.loads((ROOT / "runs/v22_final/report.json").read_text(encoding="utf-8"))

    ignore_common = ["__pycache__", "*.pyc", ".pytest_cache", "bin", "obj"]
    copy_tree_clean(ROOT / "fulda_ai", OUT / "fulda_ai", set(ignore_common))
    copy_tree_clean(ROOT / "src/headless", OUT / "src/headless", set(ignore_common))
    csproj_out = OUT / "src/headless" / "FuldaHeadless.csproj"
    txt = csproj_out.read_text(encoding="utf-8")
    txt = txt.replace("../../../fulda-demo-handoff/fulda-demo/pc/", "../../game/pc/")
    txt = txt.replace("..\\..\\..\\fulda-demo-handoff\\fulda-demo\\pc\\", "..\\..\\game\\pc\\")
    csproj_out.write_text(txt, encoding="utf-8")

    # Game source code (sync latest)
    game_src_root = ROOT.parent / "fulda-demo-handoff" / "fulda-demo"
    game_out = OUT / "game"
    game_out.mkdir(parents=True, exist_ok=True)
    for doc_name in ("README.md", "CHANGELOG.md", "PROJECT-NOTES.md"):
        if (game_src_root / doc_name).exists():
            shutil.copy2(game_src_root / doc_name, game_out / doc_name)
    pc_src, pc_dst = game_src_root / "pc", game_out / "pc"
    pc_dst.mkdir(parents=True, exist_ok=True)
    for f in pc_src.iterdir():
        if f.name in ("bin", "obj", "__pycache__", "Assets"):
            continue
        if f.is_file() and f.suffix.lower() in (".cs", ".xaml", ".csproj", ".ps1", ".py", ".md", ".json", ".manifest"):
            shutil.copy2(f, pc_dst / f.name)
        elif f.is_dir() and f.name in ("Scenarios", "Data", "launcher"):
            dst_sub = pc_dst / f.name
            if dst_sub.exists():
                shutil.rmtree(dst_sub)
            shutil.copytree(f, dst_sub, ignore=shutil.ignore_patterns("*.exe", "*.dll", "bin", "obj", "__pycache__"))
    (pc_dst / "Assets").mkdir(exist_ok=True)
    for small_map in ("world.png", "region.png"):
        if (pc_src / "Assets" / small_map).exists():
            shutil.copy2(pc_src / "Assets" / small_map, pc_dst / "Assets" / small_map)

    for sub in ("configs", "scripts"):
        (OUT / sub).mkdir(exist_ok=True)
        for f in (ROOT / sub).iterdir():
            if f.is_file() and not f.name.startswith("_") and f.suffix in (".py", ".ps1", ".yaml", ".json"):
                shutil.copy2(f, OUT / sub / f.name)
    copy_tree_clean(ROOT / "configs", OUT / "configs", {"__pycache__"})
    (OUT / "protocol").mkdir(exist_ok=True)
    shutil.copy2(ROOT / "protocol/schema_v1.json", OUT / "protocol/schema_v1.json")
    shutil.copy2(ROOT / "protocol/schema_v2_1.json", OUT / "protocol/schema_v2_1.json")
    (OUT / "tests").mkdir(exist_ok=True)
    for f in (ROOT / "tests").glob("*.py"):
        shutil.copy2(f, OUT / "tests" / f.name)
    shutil.copy2(ROOT / "requirements.txt", OUT / "requirements.txt")
    (OUT / "docs").mkdir(exist_ok=True)
    if (ROOT / "方案.md").exists():
        shutil.copy2(ROOT / "方案.md", OUT / "docs/设计方案与训练路线.md")

    # Models: keep v1 models, add v2 tiers
    m_out = OUT / "models" / "v2"
    m_out.mkdir(parents=True, exist_ok=True)
    for tier in ("easy", "medium", "hard"):
        base = ROOT / "models_v2" / f"fulda_policy_v2_{tier}"
        for suffix in (".int8.onnx", ".meta.json"):
            srcf = Path(str(base) + suffix)
            if srcf.exists():
                shutil.copy2(srcf, m_out / srcf.name)
    for suffix in (".onnx", ".meta.json"):
        srcf = Path(str(ROOT / "models_v2" / "fulda_policy_v2_hard") + suffix)
        if srcf.exists():
            shutil.copy2(srcf, m_out / srcf.name)

    # Results (compact JSON without large per-game arrays)
    res_out = OUT / "results"
    res_out.mkdir(exist_ok=True)
    compact = dict(rep)
    compact["ladder_benchmark"] = [
        {"ckpt_label": r["label"], "bench_window_hours": r["bench_window_hours"],
         "composite_score": r["composite_score"], "eval": strip_details(r["eval"])}
        for r in rep["ladder_benchmark"]
    ]
    compact["tiers"] = {}
    for tier, d in rep["tiers"].items():
        compact["tiers"][tier] = {
            k: (strip_details(v) if k == "bench_6h_eval" else v)
            for k, v in d.items() if k != "ckpt"
        }
    compact["confirm_12h_fresh_seeds"] = {t: strip_details(v) for t, v in rep["confirm_12h_fresh_seeds"].items()}
    compact["hard_full_48h_eval"] = strip_details(rep["hard_full_48h_eval"])
    (res_out / "v2_ppo_report.json").write_text(json.dumps(compact, ensure_ascii=False, indent=2), encoding="utf-8")

    # Promo v2 images
    (OUT / "promo" / "v2").mkdir(parents=True, exist_ok=True)
    for p in (ROOT / "promo" / "v2").glob("*.png"):
        shutil.copy2(p, OUT / "promo" / "v2" / p.name)

    # Design doc v2
    doc_v2 = f"""# v2.1 预算指令与 PPO 强化设计说明

## 与 v1 的核心差异
- 动作从“据点指针”改为 **K=24 个并行预算指令槽**（C# 硬截断 ≤K 条，`claimStamp` 保证单兵单时刻只接一条命令）。
- 最细作用半径 `0km`：只圈选离 `src` 最近的 1 个匹配兵员，实现指挥到单兵；其余 3 档半径 0.4 / 1.5 / 4.0 km。
- 取消人工标点目标：输入 256 个均匀分布的中性地形候选网格（高程、坡度、相对高差、速率、暴露度、掩体、地形有利度），模型用指针注意力自行选择源与目的位置，加连续偏移精修。
- 为什么训练用 `scenario` 模式：源码中 FreePlay 模式不构建 `CampaignTerrain` 与 `CompanyDuties` 档案，20 万单位会全部退化为 Infantry（实测 duty 全 0、`is_tank=0`）。`mass-corridor` 战役模式提供真实兵种编制（步兵 6 万、装甲 9600、侦察 1.6 万、指挥 2.4 万、支援 9.04 万）和真实地形通行速率；环境忽略游戏自带目标点与自带胜负判定。

## 胜负规则（Reset 可配置）
- 战损压制：己方减员占双方总减员 ≤ `lossShareWin`（默认 0.30 即 7:3，设 0.20 即 8:2），总减员 ≥ `minTotalLossForRatio`（默认 12000），且己方减员低于对方。
- 歼灭压制：敌方存活兵力 ≤ 初始 20%（`annihilationFrac`）。
- 有利地形保持：64 个静态地形有利度最高的候选格（只用于环境判胜，不发给模型当目标），格内 8km 兵力 ≥80 且超过对方 1.2 倍判为该方控制；连续控制 ≥33 格满 `winHoldSeconds`（默认 6h）提前获胜。
- 总时长上限 `maxSeconds`（默认 48h = 172800s），超时按累计战损交换比判胜（己损占比更低者胜）。

## 训练流程
1. 行为克隆冷启动（`fulda_ai/budget_train.py`）：空间位置用高斯软标签 KL（σ_src=2.5km，σ_dst=1.5km）+ 候选格内偏移 MSE，600 步约 13.7 分钟。
2. PPO 强化（`fulda_ai/budget_ppo.py`）：
   - **按槽位独立的重要性比率**：24 个槽位各自算 `ratio_k = exp(Δlogp_k)` 并做 PPO clip（避免把 24 槽 logp 相加后产生指数级比率方差爆炸）；价值损失在 `z.detach()` 上只训练价值头，不扭曲共享主干。
   - **分类温度 τ=25 与全批量梯度累积**：BC 软标签把空间分类 logits 拉到标准差约 200 的极尖锐分布，直接采样几乎没有探索、微小参数变动也会引发大 KL。PPO 阶段对 5 个分类头用统一温度 τ=25 计算采样分布与 logp（严格 on-policy；部署端用 argmax，argmax 对正温度缩放不变，ONNX 无需改动），并用全批量梯度累积把每次 rollout 的全部样本梯度平均后再迈步（每次 rollout 最多 2 次优化器更新，探针实测 KL 超阈值即停）。实测 PPO 单轮 KL 稳定在约 0.005–0.03。
   - 混合对手池：2/3 环境对脚本老师，1/3 环境对 C# 内嵌的历史策略 ONNX 快照（自博弈池，每 4 迭代补充新快照并保留最近 4 个），槽位侧别每局轮换消除地图先手偏差。
   - JEPA 适度引入：独立外挂 `BudgetJEPAHead` 以“当前潜向量（detach）+ 动作摘要”预测 EMA 目标编码器下一决策步的潜向量与奖励（权重 0.05），只训练预测器（动作条件潜空间动力学模型），不反向干扰策略编码器；导出 ONNX 完全剥离，部署参数量不变。
   - 工程稳定性：环境管道单次调用 120 秒看门狗与直接 kill 回收（不留孤儿进程）；ONNX Runtime 会话固定单线程（`IntraOpNumThreads=1`）防止多进程推理线程互抢；周期评测复用训练环境池避免双倍内存占用。

## 本版实测数值摘要
- 参数量：actor {rep['parameter_report']['deploy_actor_no_value']:,}（约 4.28M），INT8 ONNX 约 4.89 MiB。
- 三档难度选择集（6h 窗口，12 局）：
  - easy：胜率 {rep['tiers']['easy']['bench_6h_eval']['win_rate']*100:.1f}%，己损占比 {rep['tiers']['easy']['bench_6h_eval']['mean_own_loss_share']*100:.1f}%
  - medium：胜率 {rep['tiers']['medium']['bench_6h_eval']['win_rate']*100:.1f}%，己损占比 {rep['tiers']['medium']['bench_6h_eval']['mean_own_loss_share']*100:.1f}%
  - hard：胜率 {rep['tiers']['hard']['bench_6h_eval']['win_rate']*100:.1f}%，己损占比 {rep['tiers']['hard']['bench_6h_eval']['mean_own_loss_share']*100:.1f}%
"""
    (OUT / "docs" / "预算指令架构与PPO_v2.md").write_text(doc_v2, encoding="utf-8")

    t_easy = rep["tiers"]["easy"]["bench_6h_eval"]
    t_med = rep["tiers"]["medium"]["bench_6h_eval"]
    t_hard = rep["tiers"]["hard"]["bench_6h_eval"]
    c12_h = rep["confirm_12h_fresh_seeds"]["hard"]
    f48 = rep["hard_full_48h_eval"]
    reasons_md = "、".join(f"{k}={v}" for k, v in f48["finish_reasons"].items())

    h2h_path = ROOT / "runs" / "v23_ppo" / "head_to_head.json"
    h2h_rows_md = ""
    h2h_img_md = ""
    if h2h_path.exists():
        h2h_arr = json.loads(h2h_path.read_text(encoding="utf-8"))
        (res_out / "v2_head_to_head.json").write_text(
            json.dumps([{k: v for k, v in x.items() if k != "games_detail"} for x in h2h_arr], ensure_ascii=False, indent=2),
            encoding="utf-8")
        name_map = {"ppo_iter24": "困难 hard（PPO 第24轮）", "ppo_iter20": "PPO 第20轮", "ppo_iter12": "PPO 第12轮",
                    "easy_cur": "简单 easy"}
        for x in h2h_arr:
            la = name_map.get(x["a_label"], x["a_label"])
            h2h_rows_md += f"| {la} vs 普通 medium(BC) | {x['a_wins']} : {x['b_wins']} | {x['a_win_rate']*100:.1f}% | {x['a_mean_loss_share']*100:.1f}% |\n"
        h2h_img_md = "![Head to head](promo/v2/v2_06_head_to_head.png)"

    readme = f"""# 富尔达微型指挥脑 · Fulda Mini Policy

![Banner v2](promo/v2/v2_01_banner.png)

> **只用 4.28M 参数的非 LLM 决策网络，在 20 万兵员规模的实时兵棋里和玩家/脚本对抗。**
> 全量兵员输入、注意力自主取舍读取；单时刻最多下达 **24 条指令**（环境硬约束），最细可精确指挥到**单个兵员**；不画目标点，模型自己根据高程、坡度、掩体判断有利地形。

🎬 **v2 上帝视角实战回放视频**：[replay_v2.mp4（Release v2.0.0）](https://github.com/eerrtty2-bili/fulda-mini-policy/releases/download/v2.0.0/replay_v2.mp4)

📦 **模型下载（GitHub Release v2.0.0）**：[Releases 页面](https://github.com/eerrtty2-bili/fulda-mini-policy/releases/tag/v2.0.0)
- 仓库内轻量模型：`models/v2/` 下有三档 INT8 模型（每档约 4.9 MiB）与困难档 FP32 模型（17.5MB）。
- Release `v2.0.0` 附件包含全部三档 FP32 + INT8 ONNX、回放视频 `replay_v2.mp4` 与评测报告 JSON。

## v2 三档人机难度（实测，不是同一模型硬调参数）

三档是训练中不同阶段/强度评测选出的**独立权重 checkpoint**：

| 档位 | 6h 窗口基准胜率（12局） | 6h 窗口己方平均战损占比 | 新种子 12h 窗口胜率（12局） | 新种子 12h 己方平均战损占比 |
|---|---:|---:|---:|---:|
| 简单 easy | {t_easy['win_rate']*100:.1f}% | {t_easy['mean_own_loss_share']*100:.1f}% | {rep['confirm_12h_fresh_seeds']['easy']['win_rate']*100:.1f}% | {rep['confirm_12h_fresh_seeds']['easy']['mean_own_loss_share']*100:.1f}% |
| 普通 medium | {t_med['win_rate']*100:.1f}% | {t_med['mean_own_loss_share']*100:.1f}% | {rep['confirm_12h_fresh_seeds']['medium']['win_rate']*100:.1f}% | {rep['confirm_12h_fresh_seeds']['medium']['mean_own_loss_share']*100:.1f}% |
| 困难 hard | {t_hard['win_rate']*100:.1f}% | {t_hard['mean_own_loss_share']*100:.1f}% | {c12_h['win_rate']*100:.1f}% | {c12_h['mean_own_loss_share']*100:.1f}% |

困难档（hard）在**完整 48h 官方规则**（上限 48h、7:3 战损压制且总减员 ≥1.2 万、歼灭 ≤20%、有利地形 6h 保持，独立种子 12 局）下：
- 战绩：**{f48['wins']} 胜 {f48['draws']} 平 {f48['losses']} 负**（胜率 {f48['win_rate']*100:.1f}%）
- 局均游戏时长：**{f48['mean_game_hours']:.2f} 游戏小时**
- 己方平均战损占比：**{f48['mean_own_loss_share']*100:.2f}%**（50% 为完全均势交换比）
- 终局原因分布：`{reasons_md}`

![Difficulty Ladder](promo/v2/v2_05_difficulty_ladder.png)
![Scorecard](promo/v2/v2_04_scorecard.png)

> **如实说明**：所有成绩均为自动对局实测（每组 12 或 24 局，样本量有限，存在统计波动），对手是内置脚本老师或模型两两对战，**不是对人类玩家的胜率**。12h/48h 窗口下多数对局没有触发 7:3 压制或 6h 阵地提前胜，而是打满窗口按超时战损交换比判胜（0:1 小差定胜负）；模型对脚本老师的己方平均战损占比在 50%–54% 区间（接近均势消耗），对 BC 基线的直接对战则能稳定占优（见下表）。规则参数（`lossShareWin`、`minTotalLossForRatio`、`winHoldSeconds`、`maxSeconds`）均可在环境 Reset 时调整。

### 两两直接对战证据（困难/普通档强度关系）

在同一 6h 窗口、每组 24 局（先后手各半）下让各候选模型**直接互相对阵**（而非只打第三方脚本老师）：

| 对阵双方 | 比分（左方胜 : 右方胜） | 左方胜率 | 左方平均战损占比 |
|---|---:|---:|---:|
{h2h_rows_md}
{h2h_img_md}

## 核心设计：小参数量怎么指挥 20 万人

![Architecture](promo/v2/v2_03_architecture.png)

![Parameter Compare](promo/v2/v2_02_param_compare.png)

- **参数量极小**：部署 actor 实测 **{rep['parameter_report']['deploy_actor_no_value']:,} 参数（4.28M）**，比 18M 目标上限小 4 倍多；无 LLM 词表、无文本解码器。INT8 量化后单个 ONNX 文件约 4.89 MiB，纯 CPU 即可跑（实测 CPU 单次全量 20 万单位前向约 28ms）。
- **全量输入 + 自主注意力取舍**：全部 200,000 个兵员实体特征都输入模型（40 维/人，含兵种、地形坡度、兵种通行速率、暴露度、局部兵力比、时间比例、昼夜节律），前端用可学习路由自选 Top-512 精读 + 16 个全局摘要保底宏观态势，配合交叉注意力与 DeltaNet 循环记忆跟踪跨决策态势。
- **单时刻硬预算 K=24 + 单兵级精度**：模型并行提出 24 条候选指令，环境侧硬性截断最多执行 24 条，并用 `claimStamp` 保证一个兵员在同一时刻只接一条命令。作用半径 4 档：`0km` 精确点名单兵，其余为 0.4 / 1.5 / 4.0 km 区域。每条命令还有兵种过滤（6 类）与指令类型（机动 / 守备 / 侦察 / 后方集结 / 停止）。
- **地形判断而非人工标点**：输入给模型的是 256 个均匀分布的中性候选网格的地形特征，不包含“任务目标点”标签；模型用指针注意力自己挑源位置和目标位置。
- **训练期适度引入 JEPA**：PPO 阶段外挂一个轻量潜变量预测头，用“当前潜向量（截断梯度）+ 动作摘要”预测 EMA 目标编码器的下一步潜向量与奖励（权重 0.05）。只训练预测器不干扰策略主干，部署导出时整个剥离，不占任何推理参数。
- **PPO 稳定性设计**：对 24 个指令槽分别计算重要性比率 `ratio_k` 做截断（避免 24 槽 logp 连乘导致比率爆炸）；分类头统一加 τ=25 探索温度（ rollout 与 logp 计算一致，保持严格 on-policy，推理端 argmax 不受影响）解决 BC 极尖锐 logits 探索死锁；全批量梯度累积后只迈 1–2 步优化器更新并做实测 KL 早停；价值损失与 JEPA 损失在共享特征处截断，避免辅助任务扭曲策略主干；对手池混合脚本老师与历史策略 ONNX 快照自博弈。

## 仓库组成（游戏与模型一体两面）

- `game/pc/`：《静默走廊 / 冲击富尔达》C# / WPF 桌面游戏源码（含剧本 JSON、规则 JSON、地图生成脚本；省略数百 MB 高程瓦片与编译产物，可用 `game/pc/build_maps.py` 生成或从本地发行版 `数据/地图` 复制）。
- `src/headless/`：C# 无头训练/推理环境（`FuldaHeadless.csproj` 默认引用 `../../game/pc/` 链接编译游戏源码；`OnnxSlotPolicy.cs` 只依赖 `Microsoft.ML.OnnxRuntime`，可直接嵌进游戏做 CPU 单线程推理，支持按难度加载 easy/medium/hard ONNX）。
- `fulda_ai/`：Python 侧协议、并行环境池、模型定义、行为克隆（`budget_train.py`）、PPO + 自博弈池 + JEPA（`budget_ppo.py`）、评测与导出脚本。
- `protocol/schema_v2_1.json`：v2.1 观测维度、8 字段指令记录格式、胜负规则硬保证的完整契约（v1 契约保留在 `schema_v1.json`）。
- `models/v1`（根 `models/` 下）与 `models/v2/`：两代模型权重；`results/`：各版本评测原始 JSON。
- `tests/`：协议、模型、ONNX 导出与 C# 运行时对齐测试（`pytest` 验证）。

## 构建与复现

环境要求：.NET 10 SDK、Python 3.11+（PyTorch / onnx / onnxruntime / numpy）、有 GPU 更好（BC 与 PPO 的策略训练在 GPU 上，环境物理仿真在 CPU 多进程上）。

```powershell
# 1. 编译无头环境（模型训练不需要 WPF 桌面程序启动）
dotnet publish src/headless/FuldaHeadless.csproj -c Release -o runtime/程序 -p:FuldaGamePcDir="game/pc"

# 2. 准备规则/剧本与高程瓦片数据到 runtime/数据（若已有游戏发行版数据目录）
python scripts/prepare_runtime.py --src-data "你的游戏发行版/数据"

# 3. 单元测试
python -m pip install -r requirements.txt
python -m pytest tests -q

# 4. 阶段一：预算指令行为克隆冷启动（约 13 分钟 GPU）
python -c "from fulda_ai.budget_train import run_budget_bc, make_budget_config; run_budget_bc({{'model': make_budget_config(24), 'device': 'cuda', 'num_envs': 12, 'minibatch_size': 6, 'max_updates': 600, 'decision_seconds': 300, 'env_max_seconds': 172800, 'env_win_hold': 21600, 'out_dir': 'runs/bc_v2', 'val_cache': 'runs/bc_v2_val.npz'}})"

# 5. 阶段二：PPO + 自博弈池 + JEPA 强化（scripts/launch_v23_ppo.py 为完整配置示例）
python -m scripts.launch_v23_ppo
```

**关于训练时“CPU 满、GPU 利用率低”**：这是兵棋仿真负载的正常现象。20 万实体移动与交战在 C# CPU 多进程上跑满物理核；4.28M 参数的策略在 GPU 上每个决策步只占几十到几百毫秒（脉冲式使用）。我们已经为 CPU 仿真做了两项提速：对受控单位跳过每帧重型折线重规划、减少手动单位的自动重扫描，仿真吞吐从约 428 提升到约 1690 游戏秒/现实秒。

## 与 GitHub 现有项目的区别（如实说明）

GitHub 上有“小参数模型做决策”的相关工作，但侧重不同（本仓库重点是**极小参数纯决策网络的训练与嵌入兵棋**）：

| 项目 | 规模/形态 | 与本项目的关系 |
|---|---|---|
| [jingyaogong/minimind](https://github.com/jingyaogong/minimind) | 26M~64M 级从零训练的小语言模型 | 本项目借鉴其轻量骨架组件思想，去掉词表改作纯决策网络 |
| [Farama-Foundation/MicroRTS](https://github.com/Farama-Foundation/MicroRTS) 及 UECD / SB3 衍生项目 | 8×8 等小网格 RTS 强化学习基准，配小型 CNN/MLP 策略 | 小模型 RL 训练同类思路；本场景是 20 万兵员连续地图分层兵棋与有限指令预算 |
| [Panopticon-AI-team/panopticon](https://github.com/Panopticon-AI-team/panopticon) | 兼容 RL 智能体的兵棋推演平台 | 平台侧相近，非本模型架构 |
| [swanwickk/dahetaotao-ai](https://github.com/swanwickk/dahetaotao-ai) | 六角格兵棋的 **97k 参数**图注意力 + 自博弈 | 同样主打超小参数兵棋网络（参数甚至更小），规则为六角格离散棋类 |

本项目差异点：把 20 万实体的全量观测压成极小的 4.28M 纯决策网络，用**单时刻有限指令预算 + 单兵到区域连续半径 + 无预标目标点 + 战损压制长局**做训练和嵌入自研游戏。不宣称首创“小模型玩游戏”，欢迎交流指正。

## 历史版本 v1（存档）

v1 是第一代 3.84M 据点指针模型，模型与报告保留在 `models/` 根目录与 `results/`，回放视频在 [Release v1.0.0](https://github.com/eerrtty2-bili/fulda-mini-policy/releases/tag/v1.0.0)。v2 在动作表达（单兵级预算指令）、地形自主选择、长局规则与 PPO 自博弈上整体取代了 v1。

## License

本仓库模型训练与工具代码采用 MIT 许可证；`game/` 目录内游戏源码版权归游戏项目作者所有（随仓库一并公开以便一体复现）。
"""
    (OUT / "README.md").write_text(readme, encoding="utf-8")
    print(json.dumps({"staged": str(OUT), "v2_models_dir": str(m_out)}, ensure_ascii=False))


if __name__ == "__main__":
    sys.exit(main())
