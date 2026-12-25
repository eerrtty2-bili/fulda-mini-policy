"""Stage v3.0 (self-play formation-randomized commander + flexible cmdBudget up to 5000) into github_release/."""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "github_release"


def copy_tree_clean(src: Path, dst: Path, ignore: set[str]) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns(*ignore))


def main() -> None:
    flex = json.loads((ROOT / "runs/flex_v3/report.json").read_text(encoding="utf-8"))
    c5000 = json.loads((ROOT / "runs/cmd5000_v3/report.json").read_text(encoding="utf-8"))

    ignore = ["__pycache__", "*.pyc", ".pytest_cache", "bin", "obj"]
    copy_tree_clean(ROOT / "fulda_ai", OUT / "fulda_ai", set(ignore))
    copy_tree_clean(ROOT / "src/headless", OUT / "src/headless", set(ignore))
    csproj = OUT / "src/headless" / "FuldaHeadless.csproj"
    txt = csproj.read_text(encoding="utf-8").replace("../../../fulda-demo-handoff/fulda-demo/pc/", "../../game/pc/")
    txt = txt.replace("..\\..\\..\\fulda-demo-handoff\\fulda-demo\\pc\\", "..\\..\\game\\pc\\")
    csproj.write_text(txt, encoding="utf-8")

    # Game source sync (same policy as previous releases: source & rules, no heavy elevation tiles or binaries)
    game_src = ROOT.parent / "fulda-demo-handoff" / "fulda-demo"
    pc_src, pc_dst = game_src / "pc", OUT / "game/pc"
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
    for m in ("world.png", "region.png"):
        if (pc_src / "Assets" / m).exists():
            shutil.copy2(pc_src / "Assets" / m, pc_dst / "Assets" / m)
    for doc in ("README.md", "CHANGELOG.md", "PROJECT-NOTES.md"):
        if (game_src / doc).exists():
            shutil.copy2(game_src / doc, OUT / "game" / doc)

    for f in (ROOT / "tests").glob("*.py"):
        shutil.copy2(f, OUT / "tests" / f.name)
    for f in (ROOT / "scripts").iterdir():
        if f.is_file() and not f.name.startswith("_") and f.suffix in (".py", ".ps1"):
            shutil.copy2(f, OUT / "scripts" / f.name)
    (OUT / "protocol").mkdir(exist_ok=True)
    shutil.copy2(ROOT / "protocol/schema_v1.json", OUT / "protocol/schema_v1.json")
    shutil.copy2(ROOT / "protocol/schema_v2_1.json", OUT / "protocol/schema_v2_1.json")
    copy_tree_clean(ROOT / "configs", OUT / "configs", {"__pycache__"})
    shutil.copy2(ROOT / "requirements.txt", OUT / "requirements.txt")

    # Models: v3 recommended FP32+INT8 + cmd512 INT8 into models/v3 (full FP32 of cmd512 on Release)
    mv3 = OUT / "models/v3"
    mv3.mkdir(parents=True, exist_ok=True)
    for fname in ("fulda_selfplay_v3.onnx", "fulda_selfplay_v3.int8.onnx", "fulda_selfplay_v3.meta.json",
                  "fulda_cmd512_cap5000.int8.onnx", "fulda_cmd512_cap5000.meta.json"):
        srcf = ROOT / "models_v3" / fname
        if srcf.exists():
            shutil.copy2(srcf, mv3 / fname)

    (OUT / "results").mkdir(exist_ok=True)
    shutil.copy2(ROOT / "runs/flex_v3/report.json", OUT / "results/v3_flex_selfplay_report.json")
    shutil.copy2(ROOT / "runs/cmd5000_v3/report.json", OUT / "results/v3_cmd5000_report.json")

    (OUT / "promo/v3").mkdir(parents=True, exist_ok=True)
    for p in (ROOT / "promo/v3").glob("*.png"):
        shutil.copy2(p, OUT / "promo/v3" / p.name)

    doc_v3 = """# v3 自博弈互训、阵型随机化与弹性指令上限设计

## 1. 新增环境能力（C# Reset JSON 直接可配）
- `cmdBudget`：单时刻每方硬指令上限，**默认 5000**，可调范围 `1 ~ 5000`。模型提交的提案记录行数与 `cmdBudget` 解耦（可分别传 24、512 或不同行数，`externalKs` 逐侧标识），C# 只执行不超过上限的记录。
- `formationMode`：
  - `"scenario"`：默认战役初始战线加微幅旅级偏移；
  - `"wide"`：宽域分散，按营（500 兵/营）保持小队内聚但整体撒到更大纵深与横向范围；
  - `"scrambled"`：全图打散，营级编队随机散布到大陆区域（约 X∈[22,178], Y∈[12,188] km，组间最小间距控制约 6km），双方交错混合。
  - 传送完成后对所有非内置方调用 `HoldEntities(..., false)` 清除旧路线并把 `Destination` 重置为新位置，避免单位沿旧路线往回跑。
- 第 6 类命令 `order_type = 5`（Attack）：普通 `Move` 是行军令不主动寻敌，而游戏近战接触射程 `ContactReach` 仅约 0.053km（约 53m），部队到点即停很难进入交战距离。`Attack` 在指令 `dst` 附近 14km 内搜索最近存活敌兵位置作为突击终点，并用 `MassOrder.Attack` 原生突击接敌。模型 `num_orders` 可配置为 5（旧模型）或 6（新模型），ONNX 解码器按实际维度自适应。
- 作用半径档位 `scopeRadiiKm` 调整为 `[0.0, 3.0, 10.0, 30.0]` km（0km 精确点单兵；3/10/30km 覆盖小群到地域集团），并解锁了 `ApplyBudgetOrders` 原先 8km 的半径硬截断（现上限 32km）。注意：旧模型若直接在新版环境下跑，其 `scope` 索引对应的实际半径含义已改变。
- 脚本老师 `teacherStyles`（0 均衡 / 1 强攻含 Attack / 2 守备）真正接入 `StepBudget` 与 `ObserveArrays`；老师 `src` 改为簇内中位真实兵员坐标，避免在打散阵型下落在空地。

## 2. 自博弈强化训练（`fulda_ai/self_play_ppo.py`）
- 车道构成：3 条车道模型左右互搏且**双方同时学习**（每个车道维护两套循环状态 `state_side0` / `state_side1`，两侧动作都由当前策略采样并各自计算奖励与 GAE，零和激励）；2 条车道打历史模型 ONNX 快照池（C# 内嵌单线程 ORT）；3 条车道打随机风格脚本老师。
- 域随机化：每个 episode 随机抽阵型模式（可配权重，例如 25% 标准 / 35% 宽域 / 40% 打散）、随机老师风格、以及 `[1, 10^9]` 均匀随机种子。
- PPO 稳定配置：分类头温度 `τ=25`（rollout 采样与 logp 一致，保持 on-policy；部署 argmax 不受温度影响）、全批量梯度累积（每次 rollout 最多 2 次优化器更新，探针实测 KL 超阈值即停）、单槽独立重要性比率、价值与 JEPA 头在共享特征处 detach。
- JEPA 外挂潜变量动力学预测头（`BudgetJEPAHead`）仅训练期使用，ONNX 导出剥离，不占部署参数。

## 3. 模型规模与灵活性
- 24 提案槽自博弈模型（`fulda_selfplay_v3`）：部署 actor **4,282,999** 参数（约 4.28M），`num_orders=6`。
- 512 提案槽模型（`fulda_cmd512_cap5000`）：部署 actor **4,376,695** 参数（约 4.38M），环境上限设为 5000，模型提案槽扩展到 512。
- 模型权重本身在导出时槽数是固定的（`command_budget` 决定 `apply_logits` 等输出第二维），但**环境 `cmdBudget` 可随时任意调整**；如果游戏端只需要限流，改 `cmdBudget` 即可，无需重训。
"""
    (OUT / "docs/自博弈阵型随机与弹性指令上限_v3.md").write_text(doc_v3, encoding="utf-8")

    # README v3 hero + v2/v1 archive pointers
    h2h_f = {h["formation_mode"]: h for h in flex["head_to_head"]}
    h2h_c = {h["formation_mode"]: h for h in c5000["head_to_head_512_vs_24"]}
    fml = {"scenario": "标准战线", "wide": "宽域分散", "scrambled": "全图打散"}
    rows_f = "\n".join(
        f"| {fml[k]} | {h2h_f[k]['a_wins']} : {h2h_f[k]['b_wins']} | {h2h_f[k]['a_win_rate']*100:.1f}% | {h2h_f[k]['a_mean_loss_share']*100:.1f}% |"
        for k in ("scenario", "wide", "scrambled"))
    rows_c = "\n".join(
        f"| {fml[k]} | {h2h_c[k]['a_wins']} : {h2h_c[k]['b_wins']} | {h2h_c[k]['a_win_rate']*100:.1f}% | {h2h_c[k]['a_mean_loss_share']*100:.1f}% |"
        for k in ("scenario", "wide", "scrambled"))
    p_f = flex["parameter_report"]["deploy_actor_no_value"]
    p_c = c5000["parameter_report"]["deploy_actor_no_value"]

    readme = f"""# 富尔达微型指挥脑 · Fulda Mini Policy

![v3 自博弈与阵型打散成绩单](promo/v3/v3_01_flex_scorecard.png)

> **只用 4.28M 参数的非 LLM 纯决策网络，指挥 20 万兵员在实时兵棋里对抗。**
> 全量兵员输入、注意力自主取舍读取；单时刻指令硬上限**默认 5000、可在 1～5000 任意调整**（C# 环境硬截断），最细精确到**单个兵员**；支持进攻、守备、行军、侦察、后方集结、停止六类指令；支持标准战线、宽域分散、全图打散随机阵型。

🎬 **v3 实战回放视频（GitHub Release v3.0.0）**：
- [模型互训产物在“全图打散”阵型下的实战 replay_flex_scrambled.mp4](https://github.com/eerrtty2-bili/fulda-mini-policy/releases/download/v3.0.0/replay_flex_scrambled.mp4)
- [512 提案槽模型在“宽域分散”阵型下的实战 replay_cmd5000.mp4](https://github.com/eerrtty2-bili/fulda-mini-policy/releases/download/v3.0.0/replay_cmd5000.mp4)

📦 **模型下载**：
- 仓库内直接可取：`models/v3/fulda_selfplay_v3.onnx`（推荐，FP32）与 `fulda_selfplay_v3.int8.onnx`（约 4.9 MiB），以及 512 提案槽版 `fulda_cmd512_cap5000.int8.onnx`。
- Release 全量附件：[GitHub Release v3.0.0](https://github.com/eerrtty2-bili/fulda-mini-policy/releases/tag/v3.0.0)（含两款 v3 模型的 FP32+INT8 全量权重、回放视频、评测报告与接口契约）。

## v3 核心升级

1. **指令上限弹性可调（默认 5000）**：环境 `cmdBudget` 可调范围 1～5000，模型“提案槽数”与环境“硬上限”解耦——C# 只执行提交记录中不超过 `cmdBudget` 的条数，并通过 `claimStamp` 保证单个兵员同一时刻只接 1 条命令。
   - 实测压力截断：一次提交 6000 条针对独立单兵的指令，设 `cmdBudget=5000` 时 C# **精确执行 5000 条**，设 `cmdBudget=100` 时**精确执行 100 条**。
   - 同一 ONNX 模型在不同上限下实测：
     - 上限 5000 时 4 次决策模型主动下达：`{c5000['csharp_flex_verify']['caps']['5000']['model_orders_executed_per_step']}`
     - 上限 100 时模型主动下达：`{c5000['csharp_flex_verify']['caps']['100']['model_orders_executed_per_step']}`（该模型在部分地图上自主收敛到每次只用几十条，说明它学会了按需选择数量而非硬塞满槽位）。
2. **阵型随机化与多风格对手**：新增 `formationMode`（`scenario` 标准战线 / `wide` 宽域分散 / `scrambled` 全图打散）；脚本老师 3 种风格（0 均衡、1 强攻含进攻令、2 守备）真正生效；每局可用百万到十亿随机整数种子。
3. **模型互相对抗（自博弈互训）**：PPO 训练中让模型左右互搏且双方各自计算奖励同时学习，同时混合“历史模型 ONNX 快照池”自博弈与多风格脚本老师。
4. **第 6 类进攻指令 Attack 与半径解锁**：发现游戏近战接敌距离仅约 53 米，原 `Move` 行军令到位即停导致双方很难贴脸交战，因此新增 `Attack`（自动对准目标区附近敌军突击接敌），作用半径档位调整为 `[0, 3, 10, 30]` km（解锁原代码 8km 上限到 32km）。

## v3 模型一：自博弈互训强化模型（`fulda_selfplay_v3`，推荐）

- 参数量：部署 actor **{p_f:,}（约 4.28M）**，24 个提案槽，`num_orders=6`；INT8 ONNX 约 4.89 MiB，纯 CPU 单次全量 20 万单位推理约 29ms。
- 训练方式：从行为克隆与上一轮 PPO 权重热启动，做 24 轮域随机化自博弈 PPO（3 车道左右互搏双方同训 + 2 车道历史模型池 + 3 车道随机风格老师；分类温度 τ=25 + 全批量梯度累积，训练 KL 稳定在约 0.005～0.01）。
- 与上一代困难档模型**同种子直接互搏**（每组 24 局、6h 窗口、先后手各半）：

| 阵型模式 | 新模型胜 : 负 | 新模型胜率 | 新模型己方平均战损占比 |
|---|---:|---:|---:|
{rows_f}

- **72 局合计 44 胜 26 负（胜率 61.1%）**：正面决战极强，全图打散也净胜且交换比占优；宽域分散上仍逊于上一代困难档。
- 对第三方强攻脚本老师在各随机种子下的表现见 `results/v3_flex_selfplay_report.json`（注意不同随机种子组间波动较大，以直接互搏数据为主要强弱依据）。

## v3 模型二：512 提案槽弹性指令模型（`fulda_cmd512_cap5000`）

- 参数量：部署 actor **{p_c:,}（约 4.38M）**，512 个提案槽，环境上限 5000。
- 能探索大量并发指令（探索采样期平均每次下达约 494 条），收敛后学会按需调用几十条命令。但与 24 槽自博弈模型同种子直接互搏，整体未占上风：

| 阵型模式 | 512 槽新模型胜 : 负 | 胜率 | 己方平均战损占比 |
|---|---:|---:|---:|
{rows_c}

- 合计 72 局 **34 胜 38 负（胜率 47.2%）**——**扩指令槽/上限本身不会自动变强**，它是实现单兵微操与大集群精细控制的基础设施，配合更充分的分层训练才能发挥上限红利。

![Command budget 5000 card](promo/v3/v3_02_cmd_budget_5000.png)

> **如实说明**：以上均为与脚本或历史模型版本自动对局的实测（每格 12 或 24 局），存在统计波动，不是对人类玩家的胜率；当前多数对局在测试窗口内按战损交换比结算，7:3 压制与 6h 阵地提前胜触发条件仍较苛刻。此外 v3 调整了作用半径档位含义，旧 v2 模型在新 C# 代码下 `scope` 索引对应的半径会变，请搭配各自对应版本的训练配置使用。

## 架构与游戏一体两面

- **全量输入、模型自主决定读谁**：200,000 个兵员全部输入（每个 40 维特征，含兵种、地形坡度、通行速率、暴露度、局部兵力比、时间比例与昼夜节律），前端用可学习路由自选 Top-512 精读 + 16 个全局摘要，配合交叉注意力与 DeltaNet 循环记忆跨步跟踪态势。无 LLM 词表。
- **训练期适度 JEPA**：外挂潜变量预测头用“当前潜向量（detach）+ 动作摘要”预测 EMA 目标编码器下一决策的潜向量与奖励（权重 0.05），只训练动力学预测器不干扰策略主干，导出 ONNX 完全剥离。
- **PPO 稳定性设计**：分类头统一 τ=25 温度（采样与 logp 一致保持 on-policy，推理 argmax 不受影响）+ 全批量梯度累积 + 实测 KL 早停 + 价值/JEPA 共享特征截断；工程层有 120 秒管道看门狗、单路进程故障自动重启与直接 kill 回收、ONNX 单线程会话。
- **目录结构**：
  - `game/pc/`：《静默走廊》C# / WPF 桌面游戏源码（不含大体积高程瓦片，可用 `build_maps.py` 生成或从本地发行版复制）。
  - `src/headless/`：无头训练/推理环境（`FuldaHeadless.csproj` 默认链接 `../../game/pc/` 源码）。`OnnxSlotPolicy.cs` 可直接嵌入游戏做 CPU 推理（支持任意 `budgetK` 提案槽、5/6 类命令自适应解码、单线程 ORT 与 `ResetState()`）。
  - `fulda_ai/`：Python 环境池、模型（`models/budget_policy.py`）、BC（`budget_train.py`）、PPO（`budget_ppo.py`）、阵型随机自博弈 PPO（`self_play_ppo.py`）。
  - `protocol/schema_v2_1.json`：当前观测/8字段指令记录/胜负规则/弹性指令上限契约；`docs/` 下有各版本设计说明。

## 构建与使用示例

环境要求：.NET 10 SDK、Python 3.11+（PyTorch / onnx / onnxruntime / numpy）。

```powershell
# 编译无头环境（默认链接仓库内 game/pc 源码）
dotnet publish src/headless/FuldaHeadless.csproj -c Release -o runtime/程序 -p:FuldaGamePcDir="game/pc"

# 安装依赖并跑单元测试
python -m pip install -r requirements.txt
python -m pytest tests -q
```

游戏内或 Python 端加载 v3 模型（`load_onnx` 接口已验证，支持 24 槽或 512 槽 ONNX）：

```python
from fulda_ai.env import HeadlessProcess, EnvStepCmd, default_env_config

with HeadlessProcess() as env:
    # 环境单时刻硬上限默认 5000，可改为 64 / 1000 / 5000 任意值；阵型可选 scenario / wide / scrambled
    env.reset(default_env_config(seed=12345, cmdBudget=5000, formationMode="scrambled",
                                 teacherStyles=[1, 1], decisionSeconds=600))
    env.load_onnx("models/v3/fulda_selfplay_v3.onnx", side=0)  # 路径建议用绝对路径
    r = env.step(EnvStepCmd(onnx=(0,), teacher=(1,), steps=600))  # 模型接管 0 号方，对手用风格 1 强攻老师
    print(r.info["ordersExecuted"], r.info["cumLosses"], r.done)
```

**关于训练时 CPU 高、GPU 低**：20 万实体物理仿真在 C# CPU 多进程上跑，4.28M 策略推理只占零头（CPU 单次约 29ms，GPU 脉冲式利用），属于正常现象；已为 CPU 仿真做跳过重规划与手动单位跳过重扫描加速。

## 历史版本存档

- **v2.0.0**（4.28M 预算指令模型，三档难度 ONNX）：见 [Release v2.0.0](https://github.com/eerrtty2-bili/fulda-mini-policy/releases/tag/v2.0.0)，模型文件保留在仓库 `models/v2/` 与 `models/fulda_bot_v1*`（v1 模型）。
- 更早 v1 回放见 [Release v1.0.0](https://github.com/eerrtty2-bili/fulda-mini-policy/releases/tag/v1.0.0)。

## License

本仓库模型训练与工具代码采用 MIT 许可证；`game/` 目录内游戏源码版权归游戏项目作者所有（随仓库一并公开以便一体复现）。
"""
    (OUT / "README.md").write_text(readme, encoding="utf-8")

    # Preflight checks
    assert "../../game/pc/" in csproj.read_text(encoding="utf-8")
    for m in re.findall(r'Include="\$\(FuldaGamePcDir\)([^"]+)"', csproj.read_text(encoding="utf-8")):
        assert (OUT / "game/pc" / m.replace("\\", "/")).exists(), f"missing {m}"
    for need in ("models/v3/fulda_selfplay_v3.onnx", "models/v3/fulda_selfplay_v3.int8.onnx",
                 "models/v3/fulda_cmd512_cap5000.int8.onnx", "promo/v3/v3_01_flex_scorecard.png",
                 "promo/v3/v3_02_cmd_budget_5000.png", "results/v3_flex_selfplay_report.json",
                 "results/v3_cmd5000_report.json", "protocol/schema_v2_1.json", "fulda_ai/self_play_ppo.py",
                 "game/pc/MassFieldSimulation.cs"):
        assert (OUT / need).exists(), f"missing {need}"
    print(json.dumps({"staged_ok": True}, ensure_ascii=False))


if __name__ == "__main__":
    main()
