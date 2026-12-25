# 富尔达微型指挥脑 · Fulda Mini Policy

![v3 自博弈与阵型打散成绩单](promo/v3/v3_01_flex_scorecard.png)

> **只用 4.28M 参数的非 LLM 纯决策网络，指挥 20 万兵员在实时兵棋里对抗。**
> 全量兵员输入、注意力自主取舍读取；单时刻指令硬上限**默认 5000、可在 1～5000 任意调整**（C# 环境硬截断），最细精确到**单个兵员**；支持进攻、守备、行军、侦察、后方集结、停止六类指令；支持标准战线、宽域分散、全图打散随机阵型。

🎬 **深度解说复盘视频与决策逻辑分析报告**：
- **[8分40秒中文配音战役复盘视频 replay_analysis_701.mp4](https://github.com/eerrtty2-bili/fulda-mini-policy/releases/download/v3.0.0/replay_analysis_701.mp4)**（含自然中文语音讲解、同步字幕、双 800×800 大画面局部特写、反事实/地形/Top-512 路由图表拆解）
- **[模型决策逻辑深度分析报告（仓库内直接阅读，含 4 张图表与反事实数据）](docs/analysis/模型决策逻辑分析报告.md)**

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
     - 上限 5000 时 4 次决策模型主动下达：`[40, 40, 37, 39]`
     - 上限 100 时模型主动下达：`[40, 40, 37, 39]`（该模型在部分地图上自主收敛到每次只用几十条，说明它学会了按需选择数量而非硬塞满槽位）。
2. **阵型随机化与多风格对手**：新增 `formationMode`（`scenario` 标准战线 / `wide` 宽域分散 / `scrambled` 全图打散）；脚本老师 3 种风格（0 均衡、1 强攻含进攻令、2 守备）真正生效；每局可用百万到十亿随机整数种子。
3. **模型互相对抗（自博弈互训）**：PPO 训练中让模型左右互搏且双方各自计算奖励同时学习，同时混合“历史模型 ONNX 快照池”自博弈与多风格脚本老师。
4. **第 6 类进攻指令 Attack 与半径解锁**：发现游戏近战接敌距离仅约 53 米，原 `Move` 行军令到位即停导致双方很难贴脸交战，因此新增 `Attack`（自动对准目标区附近敌军突击接敌），作用半径档位调整为 `[0, 3, 10, 30]` km（解锁原代码 8km 上限到 32km）。

## v3 模型一：自博弈互训强化模型（`fulda_selfplay_v3`，推荐）

- 参数量：部署 actor **4,282,999（约 4.28M）**，24 个提案槽，`num_orders=6`；INT8 ONNX 约 4.89 MiB，纯 CPU 单次全量 20 万单位推理约 29ms。
- 训练方式：从行为克隆与上一轮 PPO 权重热启动，做 24 轮域随机化自博弈 PPO（3 车道左右互搏双方同训 + 2 车道历史模型池 + 3 车道随机风格老师；分类温度 τ=25 + 全批量梯度累积，训练 KL 稳定在约 0.005～0.01）。
- 与上一代困难档模型**同种子直接互搏**（每组 24 局、6h 窗口、先后手各半）：

| 阵型模式 | 新模型胜 : 负 | 新模型胜率 | 新模型己方平均战损占比 |
|---|---:|---:|---:|
| 标准战线 | 22 : 2 | 91.7% | 47.3% |
| 宽域分散 | 9 : 15 | 37.5% | 52.0% |
| 全图打散 | 13 : 11 | 54.2% | 47.8% |

- **72 局合计 44 胜 26 负（胜率 61.1%）**：正面决战极强，全图打散也净胜且交换比占优；宽域分散上仍逊于上一代困难档。
- 对第三方强攻脚本老师在各随机种子下的表现见 `results/v3_flex_selfplay_report.json`（注意不同随机种子组间波动较大，以直接互搏数据为主要强弱依据）。

## v3 模型二：512 提案槽弹性指令模型（`fulda_cmd512_cap5000`）

- 参数量：部署 actor **4,376,695（约 4.38M）**，512 个提案槽，环境上限 5000。
- 能探索大量并发指令（探索采样期平均每次下达约 494 条），收敛后学会按需调用几十条命令。但与 24 槽自博弈模型同种子直接互搏，整体未占上风：

| 阵型模式 | 512 槽新模型胜 : 负 | 胜率 | 己方平均战损占比 |
|---|---:|---:|---:|
| 标准战线 | 14 : 10 | 58.3% | 49.7% |
| 宽域分散 | 11 : 13 | 45.8% | 49.9% |
| 全图打散 | 9 : 15 | 37.5% | 51.9% |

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
