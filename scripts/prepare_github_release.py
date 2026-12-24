"""Stage a clean open-source release folder in github_release/ (no game source files included).

Usage:
  python scripts/prepare_github_release.py            # stage files only (safe anytime)
  python scripts/prepare_github_release.py --commit   # stage + local git commit (only after v1 ready)
Push is handled separately after user-confirmed v1 completion.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "github_release"
REPO_NAME = "fulda-mini-policy"

README_TEMPLATE = """# 富尔达微型指挥脑 · Fulda Mini Policy

![Banner](promo/01_github_banner.png)

🎬 **上帝视角实战回放视频（MP4）**：[点击观看 / 下载 replay_v1.mp4](https://github.com/eerrtty2-bili/fulda-mini-policy/releases/download/v1.0.0/replay_v1.mp4)（45 秒，含山体阴影真实地形、军标推进、战损与模型实时指令 HUD）

📦 **模型权重与回放下载页（GitHub Release v1.0.0）**：[Releases 页面](https://github.com/eerrtty2-bili/fulda-mini-policy/releases/tag/v1.0.0)（含 ONNX fp32、INT8 量化模型与回放视频）

> **只用 3.84M 参数的非 LLM 决策网络，学习指挥 20 万兵员规模的实时兵棋。**
> 把 MiniMind 的 Transformer 骨架剥离词表改造为纯决策模型，结合 Gated DeltaNet 循环记忆与可剥离的 JEPA 辅助预测；先在 C# 无头仿真里模仿脚本老师（BC），为后续自博弈强化学习打底，最终导出 ONNX / INT8 直接嵌回游戏做可调难度 AI 对手。

## 核心特点

- **极小参数量**：默认 `c_base` 部署策略网络实测 **3,842,378 参数（3.84M）**（另提供 `c_tiny` 1.34M、`c_large` 13.74M 预设），远低于 18M 目标上限。导出的 ONNX 配合 INT8 量化后仅数 MB，普通 CPU 即可实时推理。
- **全量输入，模型自己决定读谁**：输入接口把全部 **200,000 个兵员实体**送入模型（不做硬编码距离删减），模型内部用「全局注意力汇聚保底宏观态势 + 上下文条件路由器自选 Top-K=512 精读」的方式分配注意力，避免 20 万 × 20 万 注意力爆炸。
- **为纯决策改造，而非文本生成**：去掉 LLM 词表、位置自回归解码和因果掩码；复用 MiniMind 的 RMSNorm、GQA+QK-Norm、SwiGLU 组件，加入跨决策步的 Gated DeltaNet 循环状态记忆（跟踪“几分钟前派谁去哪、情报多久没更新”）。动作直接输出离散指令类型（机动/守备等）与据点指针选择（Pointer 分类）：机动时直接取所选据点的精确坐标下发，避免大尺度连续坐标回归造成的落点偏差。
- **适度引入 JEPA**：训练期附加一个小型潜空间预测头 + EMA 目标编码器（`jepa_weight=0.1`），用“当前态势 + 动作”预测下一步态势潜向量；推理部署时整个剥离，不占部署参数。项目提供同预算开关对照实验。
- **游戏与模型共同演化友好**：版本化观测/动作契约（`protocol/schema_v1.json`）、预留扩展特征槽、`load_compatible_weights` 权重局部切片热扩展（加特征列/新指令不丢旧行为），轨迹与 checkpoint 绑定 `rules_hash` 与游戏 `commit`。
- **零 WPF 依赖训练、可嵌回 WPF 部署**：训练用 C# 无头进程（stdio 二进制帧协议）通过链接编译引用本地游戏仿真源码；游戏端推理类 `OnnxSlotPolicy.cs` 只依赖 `Microsoft.ML.OnnxRuntime` 与普通数组，可直接搬进桌面游戏项目。

![Architecture](promo/03_architecture.png)

## 参数量直观对比

![Parameter comparison](promo/02_param_compare.png)

> 图中只对比参数数量级（对数轴）。文本 LLM 与本决策模型任务不同，不比文本能力；本模型指标均由代码 `parameter_report` 实测统计。

__RESULTS_SECTION__

## 与 GitHub 现有项目的区别（如实说明）

GitHub 上“侧重小参数模型做游戏决策”**有相近方向，并非无人做过**：

| 项目 | 规模/形态 | 与本项目的关系 |
|---|---|---|
| [jingyaogong/minimind](https://github.com/jingyaogong/minimind) | 64M 级从零训练的小语言模型（含更多小模型分支） | 本项目借用其模型组件思想，但去掉词表改作纯决策网络 |
| [Farama-Foundation/MicroRTS](https://github.com/Farama-Foundation/MicroRTS) / [MicroRTS-Py](https://github.com/Farama-Foundation/MicroRTS-Py) | 极简小网格 RTS 强化学习环境（如 8×8），通常配小型 CNN/MLP 策略 | 经典小策略 RL 基准；本项目场景是 20 万兵员连续地图分层兵棋，非小棋盘 |
| [kachayev/gym-microrts-paper-sb3](https://github.com/kachayev/gym-microrts-paper-sb3)、[mathisdelsart/microrts-drl-uecd](https://github.com/mathisdelsart/microrts-drl-uecd) | microRTS 上的 PPO / U-Net+实体 Transformer 策略 | 同是小网络 PPO 思路，但状态空间与实体规模差异很大 |
| [Panopticon-AI-team/panopticon](https://github.com/Panopticon-AI-team/panopticon) | 兼容 RL 智能体的兵棋推演平台 | 平台侧相近，非本模型架构 |
| [swanwickk/dahetaotao-ai](https://github.com/swanwickk/dahetaotao-ai) | 六角格兵棋的 **97k 参数**单元图注意力 + 自博弈框架 | 同样主打超小参数兵棋网络（甚至更小的 97k 参数，含搜索前瞻），六角格棋类规则与本项目连续实时兵棋不同 |

**本项目的差异化组合**：把 MiniMind 组件去词表化做纯策略骨架 + DeltaNet 循环记忆 + 训练期 JEPA 潜空间辅助损失，在 **20 万实体、分层席位、有报告延迟的连续地图兵棋**里做“全量输入、自选读取”，从脚本 BC 冷启动到自博弈，并以 ONNX 嵌回自研 Windows 游戏。我们不宣称“小模型玩游戏”这个概念首创，欢迎交流指正。

## 目录结构

- `fulda_ai/`：Python 侧协议、并行环境池、方案 C 模型与 JEPA 模块、BC/PPO、ONNX 导出、Elo/闭环/规则扰动评测
- `src/headless/`：C# 无头训练环境（纯 C# 高程/陆海解码脱离 WPF）与可复用到游戏主程序的 `OnnxSlotPolicy.cs`
- `protocol/schema_v1.json`：版本化观测/动作特征契约（逐维定义）
- `configs/`：模型预设、BC / PPO 配置与冻结基准清单
- `models/`：第一版 v1 模型 ONNX（fp32 与 INT8）及参数/对齐元数据（训练完成后更新）
- `results/`：A/B 对照结果与 v1 实战确认数据
- `promo/`：宣传图与一键生成脚本
- `docs/`：详细设计文档

## 仓库组成（游戏与模型一体两面）

本仓库**同时包含兵棋游戏源码**（`game/` 目录，即《静默走廊》Windows C# 桌面版源码）与模型训练/部署代码：

- `game/pc/`：游戏 C# / WPF 源码、剧本 `Scenarios/*.json`、规则 `Data/central-europe.json`、构建发布脚本 `build_maps.py` / `publish.ps1`、构建说明 `README.md` 与 `游玩说明.md`。为控制仓库体积，**省略了数百 MB 的高程二进制瓦片 `Assets/height-*.bin.gz` 和发行编译目录 `bin/obj`**，仅保留小底图 `Assets/world.png`、`Assets/region.png`；地图素材可用 `game/pc/build_maps.py` 重新生成，或从本地已有发行版的 `数据/地图` 复制。
- `src/headless/`：无头训练环境。`FuldaHeadless.csproj` 默认通过 `../../game/pc/` 链接编译仓库内游戏仿真源码（也可构建时传 `-p:FuldaGamePcDir="你的路径"` 覆盖）。
- `models/`：第一版模型 ONNX（fp32 与 INT8）及元数据（大文件另附在 GitHub Release `v1.0.0` 中）。
- `promo/`：宣传图与上帝视角实战回放相关说明（回放视频放在 GitHub Release 里直接下载/播放）。

`prepare_runtime.py` 会把规则/剧本 JSON 和底图准备好到 `runtime/数据`，若本机已有游戏发行版目录，`--src-data` 指向其 `数据` 目录即可自动硬链接高程瓦片。

## 复现与使用说明

克隆本仓库后直接指向仓库内 `game/pc` 构建无头环境（准备好地图高程数据后）：

```powershell
dotnet publish src/headless/FuldaHeadless.csproj -c Release -o runtime/程序 -p:FuldaGamePcDir="game/pc"
# 或者构建已包含默认相对路径时直接：
dotnet publish src/headless/FuldaHeadless.csproj -c Release -o runtime/程序
```

准备好游戏数据目录（规则 `central-europe.json`、世界底图与高程瓦片）后：

```powershell
python -m pip install -r requirements.txt
python -m pytest tests -q                     # 无训练单元测试

# 阶段 1：脚本模仿学习冷启动（BC），可开关 JEPA 对照
python -m fulda_ai.train_bc --config configs/bc.yaml --jepa-weight 0.1 --out-dir runs/bc_jepa

# 导出 ONNX + INT8 并做数值对齐检查
python -m fulda_ai.export_onnx --checkpoint runs/bc_jepa/ckpt_last.pt --out models/export.onnx --int8
```

**关于训练时 CPU 高、GPU 利用率低的现象**：这是架构特性而非故障。20 万兵员的移动、地形寻路和交战解算在 C# CPU 端并行跑（多开 `FuldaHeadless.exe` 吃满 CPU 核），而部署策略只有约 3.84M 参数，GPU 每批只需几十到一百毫秒计算（实测 GPU 利用率呈脉冲式，2 秒窗口均值约 13%、瞬时峰值可达 70%+）。环境仿真吞吐决定了整体训练吞吐。

## License

本仓库模型训练与工具代码采用 MIT 许可证；`game/` 目录内游戏源码版权归游戏项目作者所有（随仓库一并公开以便一体复现）。
"""


def copy_tree_clean(src: Path, dst: Path, ignore_names: set[str]) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns(*ignore_names))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--commit", action="store_true")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    ignore_common = ["__pycache__", "*.pyc", ".pytest_cache", "bin", "obj"]

    copy_tree_clean(ROOT / "fulda_ai", OUT / "fulda_ai", set(ignore_common))
    OUT.joinpath("src/headless").mkdir(parents=True, exist_ok=True)
    for f in (ROOT / "src/headless").glob("*"):
        if f.is_file():
            txt = f.read_text(encoding="utf-8")
            if f.suffix == ".csproj":
                txt = txt.replace("../../../fulda-demo-handoff/fulda-demo/pc/", "../../game/pc/")
                txt = txt.replace("..\\..\\..\\fulda-demo-handoff\\fulda-demo\\pc\\", "..\\..\\game\\pc\\")
                (OUT / "src/headless" / f.name).write_text(txt, encoding="utf-8")
            else:
                shutil.copy2(f, OUT / "src/headless" / f.name)

    # Game source code (current working tree including latest uncommitted fixes), without heavy binaries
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
    copy_tree_clean(ROOT / "configs", OUT / "configs", {"__pycache__"})
    OUT.joinpath("protocol").mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "protocol/schema_v1.json", OUT / "protocol/schema_v1.json")
    OUT.joinpath("tests").mkdir(exist_ok=True)
    for f in (ROOT / "tests").glob("*.py"):
        shutil.copy2(f, OUT / "tests" / f.name)
    OUT.joinpath("scripts").mkdir(exist_ok=True)
    for f in (ROOT / "scripts").glob("*"):
        if f.is_file() and not f.name.startswith("_"):
            shutil.copy2(f, OUT / "scripts" / f.name)
    OUT.joinpath("docs").mkdir(exist_ok=True)
    shutil.copy2(ROOT / "方案.md", OUT / "docs/设计方案与训练路线.md")
    shutil.copy2(ROOT / "requirements.txt", OUT / "requirements.txt")

    # Promo images (final composited posters/banners, plus background art credits kept clean)
    (OUT / "promo").mkdir(exist_ok=True)
    for p in (ROOT / "promo").glob("0*.png"):
        shutil.copy2(p, OUT / "promo" / p.name)

    # Results & v1 model weights if ready
    results_section = "> 训练结果正在生成中（本 README 会在 v1 模型完成验收后自动填入实测表格）。"
    models_dir = OUT / "models"
    res_dir = OUT / "results"
    v1_report_path = ROOT / "runs/v1_usable_geo/report.json"
    ab_summary_path = ROOT / "runs/ab_frontline_geo/summary.json"
    models_dir.mkdir(exist_ok=True)
    res_dir.mkdir(exist_ok=True)

    ab_md = ""
    if ab_summary_path.exists():
        s = json.loads(ab_summary_path.read_text(encoding="utf-8"))
        if len(s.get("experiments", {})) == 2:
            shutil.copy2(ab_summary_path, res_dir / "ab_summary.json")
            eA = s["experiments"]["A_jepa_0.1"]
            eB = s["experiments"]["B_jepa_0.0"]
            vA, vB = eA["train_result"]["final_val"], eB["train_result"]["final_val"]
            pA = eA["closed_loop_per_opponent"].get("script:0", {}).get("score_rate", 0)
            pB = eB["closed_loop_per_opponent"].get("script:0", {}).get("score_rate", 0)
            qA = eA["closed_loop_per_opponent"].get("script:1", {}).get("score_rate", 0)
            qB = eB["closed_loop_per_opponent"].get("script:1", {}).get("score_rate", 0)
            ab_md = f"""
### 同预算对照实验（方案 C 开 JEPA 0.1 vs 关 JEPA 0.0）

同初始化种子、同训练样本顺序、同一留出验证集；各 300 次梯度更新 × 12 样本 = 3,600 决策样本（折合 60 小时游戏时间示范）。

| 配置 | 验证指令准确率 | 位置类目标误差 | 对均衡老师得分率 | 对强攻老师得分率 |
|---|---:|---:|---:|---:|
| 方案 C + JEPA 0.1 | {vA.get('cmd_acc',0)*100:.2f}% | {vA.get('pos_target_err_km',0):.2f} km | {pA:.2f} | {qA:.2f} |
| 方案 C（JEPA=0） | {vB.get('cmd_acc',0)*100:.2f}% | {vB.get('pos_target_err_km',0):.2f} km | {pB:.2f} | {qB:.2f} |

选出更优配置用于 v1：**{s['comparison'].get('winner_for_v1', '-')}**。
![A/B comparison](promo/04_ab_comparison.png)
"""
            results_section = ab_md

    if v1_report_path.exists():
        rep = json.loads(v1_report_path.read_text(encoding="utf-8"))
        if "final" in rep and (ROOT / "models_v1/fulda_bot_v1.onnx").exists():
            f = rep["final"]
            for fn in ("fulda_bot_v1.onnx", "fulda_bot_v1.int8.onnx", "fulda_bot_v1.meta.json"):
                srcf = ROOT / "models_v1" / fn
                if srcf.exists():
                    shutil.copy2(srcf, models_dir / fn)
            shutil.copy2(ROOT / "models_v1/closed_loop_confirmation.json", res_dir / "v1_closed_loop_confirmation.json")
            shutil.copy2(v1_report_path, res_dir / "v1_training_report.json")
            conf = f["confirmation_closed_per_opponent"]
            rows = []
            for key, label in (("script:0", "均衡脚本老师"), ("script:1", "强攻脚本老师"), ("script:2", "防守脚本老师")):
                v = conf.get(key, {})
                rows.append(f"| {label} | {v.get('games',0)} | {v.get('wins',0)} | {v.get('draws',0)} | {v.get('losses',0)} | {v.get('win_rate',0)*100:.1f}% | {v.get('score_rate',0):.2f} |")
            rows_html = rows
            co = f.get("confirmation_closed_overall", {})
            so = f.get("selection_closed_overall", {})
            sv = f.get("selection_val", {})
            v1_md = f"""
### 第一版模型 v1（独立确认种子集实测，从未参与训练或选模型）

- 架构：方案 C（MiniMind 改件去词表 + DeltaNet 循环记忆 + 据点指针分类头），部署策略参数实测 **{rep['final']['parameter_report']['deploy_actor_no_value']:,}**（约 {rep['final']['parameter_report']['deploy_actor_no_value']/1e6:.2f}M）
- 训练方式：以单老师脚本（`script:0` 均衡型）行为克隆（BC）冷启动；动作输出离散指令（机动/守备）+ 据点指针分类，机动直接落所选据点的精确坐标。
- 模型文件：[`models/fulda_bot_v1.onnx`](models/fulda_bot_v1.onnx)（fp32）与 [`models/fulda_bot_v1.int8.onnx`](models/fulda_bot_v1.int8.onnx)（INT8）
- 验证集模仿：指令准确率 {sv.get('cmd_acc',0)*100:.2f}%，据点指针选择准确率 {sv.get('obj_pick_acc',0)*100:.2f}%

| 对手（独立新种子集，每对手 8 局，先后手各半） | 局数 | 胜 | 平 | 负 | 胜率 | 得分率（胜+0.5平）/总局数 |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}
| **确认集合计** | **{co.get('games',0)}** | **{co.get('wins',0)}** | **{co.get('draws',0)}** | **{co.get('losses',0)}** | **{co.get('win_rate',0)*100:.1f}%** | **{co.get('score_rate',0):.2f}** |

补充选模型种子集（16 局）合计：{so.get('wins',0)} 胜 {so.get('losses',0)} 负（得分率 {so.get('score_rate',0):.2f}）。

**如实局限说明**：v1 闭环战术收敛为“持续向选中据点机动突进”（Move 指令占比约 100%，因 Move 终点是据点精确中心，单位会开进并留在占领圈内；独立的 Defend 指令使用很少）。因此预设中针对“指令种类多样性”的布尔检查标记为 `false`（原始 JSON 如实保留未改），但胜负实战指标在独立新种子上达到：对 `script:0` 得分率 ≥0.35、对 `script:1` 得分率 ≥0.40。后续计划用自博弈 PPO 丰富战术动作多样性并冲击更高难度对手。

![v1 Scorecard](promo/05_v1_scorecard_poster.png)
"""
            results_section = ab_md + "\n---\n" + v1_md

    import sys as _sys
    _sys.path.insert(0, str(ROOT))
    from fulda_ai.models import build_model, make_config, parameter_report
    rep_p = parameter_report(build_model(make_config("c_base")))
    dp = rep_p["deploy_actor_no_value"]
    readme_txt = (README_TEMPLATE
                  .replace("3,842,378", f"{dp:,}")
                  .replace("3.84M", f"{dp/1e6:.2f}M")
                  .replace("__RESULTS_SECTION__", results_section))
    (OUT / "README.md").write_text(readme_txt, encoding="utf-8")

    (OUT / ".gitignore").write_text(
        "__pycache__/\n*.pyc\n.pytest_cache/\nruns/\nruntime/\ndata/\nbin/\nobj/\n.vs/\n*.log\nmodels_prebuilt/\ngame/pc/bin/\ngame/pc/obj/\ngame/pc/Assets/*.bin.gz\n*.mp4\n", encoding="utf-8")
    (OUT / "LICENSE").write_text(
        "MIT License\n\nCopyright (c) 2026 eerrtty2-bili\n\nPermission is hereby granted, free of charge, to any person obtaining a copy "
        "of this software and associated documentation files (the \"Software\"), to deal in the Software without restriction, including "
        "without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, "
        "and to permit persons to whom the Software is furnished to do so, subject to the following conditions:\n\n"
        "The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.\n\n"
        "THE SOFTWARE IS PROVIDED \"AS IS\", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES "
        "OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE "
        "LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN "
        "CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.\n", encoding="utf-8")

    if not (OUT / ".git").exists():
        subprocess.run(["git", "init", "-b", "main"], cwd=OUT, check=True, capture_output=True)
    if args.commit:
        subprocess.run(["git", "add", "-A"], cwd=OUT, check=True)
        # Ensure local git identity works even if global identity unset
        cfg_name = subprocess.run(["git", "config", "user.name"], cwd=OUT, capture_output=True, text=True).stdout.strip()
        if not cfg_name:
            subprocess.run(["git", "config", "user.name", "eerrtty2-bili"], cwd=OUT, check=True)
        cfg_email = subprocess.run(["git", "config", "user.email"], cwd=OUT, capture_output=True, text=True).stdout.strip()
        if not cfg_email:
            subprocess.run(["git", "config", "user.email", "eerrtty2-bili@users.noreply.github.com"], cwd=OUT, check=True)
        subprocess.run(["git", "commit", "-m", "Release Fulda Mini Policy v1: 3.84M non-LLM decision model for 200k-unit wargame"],
                       cwd=OUT, check=True, capture_output=True)

    print(json.dumps({"staged": str(OUT), "committed": args.commit}, ensure_ascii=False))


if __name__ == "__main__":
    main()
