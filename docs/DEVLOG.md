# DEVLOG —— 项目二开发全过程实录

> 这份文档是**边写边记**的开发日志，不是事后总结。目标：让没参与的人（包括未来的自己、面试官）
> 能看清每一步是**怎么想的、踩了什么坑、怎么定位、怎么修的**。
>
> 记录约定（沿用项目一 `../../or-optimization-post-training/docs/DEVLOG.md`）：
> - `[日期]` 开头；`✅ 成功 / ❌ 报错 / 🔧 修复 / 💡 决策 / ⚠️ 风险 / 🐛 bug实录` 打标
> - 命令和报错**原样保留**，不做美化
> - 每个模块完成后 commit，commit hash 记录在案

---

## 2026-08-25 · Day 0：立项与范围对齐

### 💡 D0-P2-1 项目定位与复用策略

项目二 = **单 LLM Central Dispatcher + Agentic RL (GRPO)** 的网约车动态调度。
与项目一的关系不是"再来一个训练项目"，而是**同一套技术栈换一个任务形态**：

| | 项目一 | 项目二 |
|:--|:--|:--|
| 任务形态 | 静态推理（给题→写代码→求解器验证）| 动态决策（观测环境→输出动作→环境反馈）|
| reward 来源 | OR-Tools 沙箱重算（外部可验证）| 仿真环境的 episode 级多目标指标 |
| rollout | 单轮生成完整轨迹 | 多步交互，但 GRPO 只评第一步+Greedy 补齐 |
| 框架 | verl 主 + TRL 备 | **TRL 主 + verl 备**（见 D0-P2-3）|

### 💡 D0-P2-2 本地环境：直接复用项目一的 .venv，零重装

用户明确要求不重复下载。实测 P1 虚拟环境包清单（2026-08-25）：

```
torch==2.13.0(CPU) transformers==5.15.1 peft==0.20.0 trl==1.10.0
datasets==5.0.1 pandas==3.0.5 numpy==2.5.2 matplotlib==3.11.1
pyarrow==25.0.1 pytest==9.1.1 accelerate==1.14.0
```

pyarrow 在列 → 读 NYC parquet 无障碍。P2 所有本地脚本直接用
`../or-optimization-post-training/.venv/bin/python` 解释器执行，
本仓库不再建 venv。**教训沉淀：monorepo 式相邻项目的 venv 是可以跨仓库借用的，
只要 import 的包版本一致；比"每个项目一个 venv"省下的是每次 2GB+ 的下载。**

### 💡 D0-P2-3 训练框架：TRL 主 + verl 备 —— 与项目一方向相反

P1 是 verl 主/TRL 备，本项目反过来。理由：

1. P2 的 reward 是 **episode-level 且需要重放仿真环境**——自定义 Python 函数
   最自然的载体就是 TRL 的 `reward_funcs=[callable]`；
2. P2 不需要 verl 的杀手锏「多轮 agent-loop rollout」：GRPO 采用
   「LLM 出第一步动作 + Greedy 补齐 episode」的评估式 rollout（§6.4），
   单轮生成就够，verl 的复杂度花在了用不到的地方；
3. verl 版仍然保留一份启动脚本（`scripts/train_grpo_verl.sh` +
   `reward/verl_adapter.py`），理由与 P1 相同：新服务器依赖翻车时的保险丝。

### 💡 D0-P2-4 数据获取策略：用户手动下载 + 合成 fallback 解耦开发

用户对网络有顾虑，NYC TLC 数据由用户手动下载放入 `data/raw/`。
工程对策：**代码依赖与数据到位解耦**——

- `preprocess_nyc.py` 支持 `--synthetic` 模式：无原始数据时用参数化泊松过程
  造一份结构完全相同的 `zone_rates.json`，保证任何时刻全链路可跑；
- 真实数据到位后重跑一遍即完成替换，下游代码零改动。

这个模式在 P1 已验证过价值（dummy 后端把「评估器对不对」和「模型好不好」解耦），
本质是同一条工程原则：**把"外部资源不可得"从阻塞项降级为可测项**。

### 💡 D0-P2-5 可复现性红线：环境内置独立 RNG

计划文档的环境代码用全局 `np.random`（`np.random.poisson/randint`）。这有一个
致命隐患：GRPO 的 reward 函数需要**重放同一个初始局面**来对比不同的第一步动作
（组内相对优势的前提是"其他条件全部相同"），全局 RNG 在多进程/乱序调用下
无法保证 bit-exact 复现。

修正：env 持有独立 `self.rng = np.random.default_rng(seed)`，
所有随机性（初始车位、订单到达、max_wait 抽样）都走它。
`reset(seed=N)` 之后，同一个 N 永远得到同一个 episode 的订单流。
这不是锦上添花——没有它，GRPO 的组内对比就是"拿不同考卷比分数"。

### ⚠️ D0-P2-6 计划文档环境代码的三处已知缺陷（实现时修复，逐条记录）

写代码前先精读 md §3.1 示例代码，发现三处会在真实训练中爆掉的缺陷：

1. **move_to_zone 的 ETA 计算顺序 bug**：
   ```python
   self.total_idle_distance += self.distances[v['zone']][z]
   v['zone'] = z                              # ← 先改了位置
   v['eta'] = int(self.distances[v['zone']][z])  # ← 再算距离 = dist(z,z) = 0
   ```
   结果：空驶瞬移、eta 恒为 0，「空驶成本」这一 reward 分量形同虚设。
2. **观测与动作空间不一致**：obs 只展示前 5 个 pending orders，
   但 `_execute_action` 允许 accept_order_X 索引整个队列——模型看到的世界里
   第 6 单不存在，动作空间里却可以接它。LLM 会学到"幻觉接单"，reward 还会
   因此惩罚它，等于教模型学一个看不见的规则。
3. **并发抢单冲突未定义**：JSON 里两辆车同时 accept_order_3 时，
   第二次 pop(3) 要么弹错单要么静默失败——决策语义不明，reward 噪声来源。

修复方案在 env 实现的对应注释里（展示列表重索引 + 两阶段提交 + 就近分配）。

### 💡 D0-P2-7 距离/费用矩阵：从手造数组升级为真实数据推导

md §2.3 示例里的距离/费用矩阵是手写的示意数字。既然要下真实数据，顺手升级：

- **距离**：`taxi_zone_lookup.csv` 自带 263 个 zone 的质心经纬度 → Top10 zone
  两两 haversine 距离（km），再按 NYC 平均车速 ~25km/h 折算成分钟（1步=1分钟）；
- **费用**：从真实 parquet 按 (pickup_zone, dropoff_zone) 分组取 fare_amount
  中位数 —— OD 对稀疏时回退 pickup zone 中位数。

简历叙事同步升级："基于真实 OD 费用分布与地理质心构建仿真参数"
比 "手造矩阵" 有说服力，且成本只是预处理里几行 groupby。

### 💡 D0-P2-8 观测的马尔可夫性 → SFT 样本单轮化

关键观察：env 的文本观测包含决策所需的**全部状态**（车辆位置/状态/eta、订单队列、
时间步）。也就是说这个 MDP 是 fully observable 的，观测本身是马尔可夫的。

推论：SFT 不需要把 50 条 × 60 步的完整对话历史塞给模型（那样 context 会膨胀到
24k token，还远超 max_length）。每一步独立成一条样本：
`(system, obs_t) → action_t`，50 条轨迹 × 60 步 = 3000 条单轮样本。
这既是显存优化，也是可以主动讲的建模判断：「状态可完全观测时，
历史上下文是冗余的，砍掉它换来 8 倍的序列长度余量」。

---

## 2026-08-25 · Day 0（续）：模块实现中的设计决策

> 代码注释讲「这一行为什么」，这里讲「这个模块的取舍过程」。
> 各条目编号在代码注释中以 `D0-P2-x` 引用，保持双向可检索。

### 💡 D0-P2-9 订单展示协议：展示列表重索引（修 D0-P2-6 缺陷②）

每步构造观测时：pending 队列按 wait 降序排序（最紧急的在前），截取前
`max_pending_display=10` 条作为「展示列表」，观测中的 Order i 一律指展示列表
下标。`step()` 解析动作时用**同一份展示列表**校验——保证模型看到的索引和
环境解释的索引永远同一份。被接的单从未展示的溢出区进来是不可能的，
因为动作只能引用展示列表。队列超过 10 条时观测注明
`(showing 10 of N)`，信息损失诚实可见。

### 💡 D0-P2-10 reward 归一化：固定分母替代滚动分母

计划文档 `_compute_reward` 用 `/(self.time_step * k)` 做归一化。问题：
第 1 步时分母是 60 分之一，累计量的微小差异被放大成巨大的 reward 波动；
GRPO 组内对比要求 reward 尺度稳定，否则优势估计被噪声淹没。
改为固定 `norm_T = max_steps = 60` 及配套常数（configs.RewardConfig），
并把常数含义写成注释（"满负荷每步收入上限 20 元"这类可解释口径）。
代价：reward 数值整体变小（除以 60 而非当前步数），不影响组内相对序。

### 💡 D0-P2-11 动作执行的「两阶段提交」协议（修 D0-P2-6 缺陷③）

`step(actions_json)` 的解析分两阶段，模仿数据库事务：

- **阶段一（validate）**：JSON 语法 → 车辆 id 合法性 → 动作语法 → 前置条件
  （idle 才能接单/move；订单 id 存在于展示列表）。产出「意向表」。
- **阶段二（commit）**：冲突消解（多车抢同一单 → 给最近的车，其余改判 wait）
  → 按车辆 id 升序执行 → 更新统计。

非法项不抛异常而是记入 `info['action_stats']`（多少条动作因什么原因被丢弃），
这些计数既进训练日志也进评估指标（JSON 合规率的细分子项）。
**原则：环境对 LLM 输出的任何垃圾都要「可度量地消化」，而不是崩溃或静默吞掉。**

### 💡 D0-P2-12 空驶率口径修正：去接乘客也算空驶

md 只把 `move_to_zone` 计入 idle_distance。但行业口径里，接到订单后
**开往上车点**的那段同样是无客行驶（repositioning + approach 都属于 deadhead）。
修正：approach 段计入 idle，载客段（pickup→dropoff）计入 loaded，
空驶率 = idle/(idle+loaded)。影响：① 指标更符合面试官直觉；
② reward 的 idle 分量会自然抑制「接一个很远的单」的行为——这正是
「就近接单 vs 高价远单」权衡的经济学来源，reward 设计终于和环境动力学对上了。

### 💡 D0-P2-13 三基线的公平性设计

Greedy/Random/Fixed-Zone 不是陪跑，是论文意义上的对照组：

- **Greedy**：idle 车选「距离最近」的可接订单；无单时去历史最热 zone。
  它是 SFT 冷启动的老师，也是 GRPO 要打败的第一对手；
- **Random**：idle 车等概率选 {可接订单 ∪ move_to_zone ∪ wait}。
  它证明「学习到的策略」不是随便动动就能达到的；
- **Fixed-Zone**：每辆车固定巡逻一个 zone（按需求量降序分配）。
  它代表「静态经验主义」，反衬动态调度的价值。

三者共用同一批 eval seeds 和同一套指标聚合器——**对照实验的唯一变量必须是策略本身**。
run_baseline.py 与 evaluate.py 共享 runner 代码，防止"基线用了旧版环境"的经典事故。

---

## 2026-08-25 · Day 0：环境层实测 —— 基线跑分暴露的 4 个问题

> pytest 22/22 全绿之后，用合成数据跑了三基线 × 20 episodes（`logs/baseline_synthetic.log`）。
> **单测全绿 ≠ 环境可用**——下面这些问题全是跑分数字「不对劲」暴露的，
> 每一条都验证了计划文档 §10 那句"Day 2 必须先跑通 Greedy baseline 有基准指标再训练"。

### 🐛 D0-P2-15 首轮基线：完成率 6%，Greedy 形同瘫痪

首轮跑分（合成参数 v1）：

```
greedy:      income=132.05  wait=4.839  done%=6.64   reject%=93.36
random:      income= 63.17  wait=4.876  done%=3.12   reject%=96.88
fixed_zone:  income= 95.54  wait=4.830  done%=4.96   reject%=95.04
```

所有策略完成率都个位数 → 不是策略烂，是**任务物理上不可做**。两个根因：

1. **距离尺度失真**：合成网格 12km，行车 15-40 分钟；而订单 max_wait 只有
   3-8 分钟——车还没开到单就没了。Top10 曼哈顿热区的实际间距是 4km 以内，
   首版想当然用了"城市级"尺度。
2. **需求-运力失衡**：每 zone λ∈[0.15,0.45] ⇒ 总需求 ~3 单/分钟；
   而 5 车 × 平均服务一圈 ~12 分钟 ≈ 0.35 单/分钟的运力上限。
   供需比 8.6:1，95% 的订单注定超时。

**修复**（v2）：① 网格缩到 4km；② 新增 `target_demand_per_step=0.5` 配平参数——
真实数据预处理时同样先算原始 λ 总量再缩放（保留 zone 间相对热度，只调绝对总量），
meta 里记录 `demand_scale` 留痕。修复后：

```
greedy:      income=116.03  wait=1.428  done%=86.95  reject%=13.05
random:      income= 82.21  wait=2.654  done%=62.04  reject%=37.96
fixed_zone:  income= 64.38  wait=3.056  done%=45.91  reject%=54.09
```

层级立刻健康：Greedy > Random > Fixed-Zone，收入与完成率同序。
**这就是 GRPO 要打败的分母，也是 reward 有区分度的证明。**

方法论沉淀：**RL 环境的验收标准不是"能跑"，而是"随机策略显著差于规则策略、
规则策略有明确改进空间"**——两端都塌的任务（全员 6% 或全员 99%）学不出东西。

### 🐛 D0-P2-15b 重放测试失败：指纹比对对象选错

bit-exact 重放测试首版比对 `pending_orders`，step1 就分叉。排查发现：
贪心策略接走了订单，被接走的单合法地离开队列——两个策略的队列**应该**不同，
这不是 RNG 泄漏。修正：新增 `generated_orders` 全量流水（reset 起每个生成过的
订单都记账），重放不变量的比较对象改为这份只由 seed 决定的历史。
顺带收获：评估层做需求分析（总需求/时段分布）也有了现成数据源。

### 🐛 D0-P2-15c 两处测试断言的数学/语义错误

1. 「固定分母时间不变性」测试写成 `R(stats*0.5) == R(stats)`——这是非线性
   函数的性质，线性函数下根本不成立也不该成立。修正为正确的性质：
   **线性累积**（半局统计量 ⇒ 半额奖励）+ **有界性**（正常局面 |r|<0.5，
   极端差局面也不失控）。教训：**写断言前先在纸上推导要测的数学性质本身。**
2. avg_wait 断言 [0,1]——它是分钟数不是比率。照抄别的指标的范围检查，
   不看量纲，是最典型的"测试看起来很严谨其实在凑数"。

### ⚠️ D0-P2-15d 配平后初始订单稀疏 → 测试对随机的依赖显形

λ 总量降到 0.5/min 后，reset 一轮 Poisson 期望只有 0.5 单，「seed=9 必有
初始订单」「不同 seed 初始必不同」两个前提不再成立（都是概率事件了）。
修复：冲突消解测试改为**直接注入确定性订单**构造场景；种子差异测试改为
跑 20 步生成流后再比较。原则：**测试可以造场景，但不该赌随机数的手气。**

---

## 2026-08-25 · Day 0（终）：数据/SFT/GRPO/评估四层实现与冒烟实录

> 本轮目标：全部剩余模块一次成型，本地 CPU 把每条链路真实跑通。
> 最终状态：pytest **27/27 通过**；SFT 数据 3000 条生成；
> SFT/GRPO 训练脚本微型模型冒烟通过；评估器 policy+model 双后端验证通过。

### 💡 D0-P2-17 GRPO rollout 的最终形态与「rollout 体检」

`training/grpo_train_trl.py` 落地「LLM 第一步 + Greedy 补齐」：
reward = 世界分(episode 多目标) + 格式分(分级惩罚)。三个实现要点：

1. **JSON 抢救**（`extract_json_span`）：取首个 `{` 到最后一个 `}`。
   训练早期模型会输出 markdown 围栏、前后解释——一刀切判死会把
   「格式基本对但啰嗦」和「完全乱写」混为一谈，浪费可用梯度。
   抢救失败返回原文，交给环境按垃圾消化并计数。
2. **Rollout 体检**：reward 闭包向全局 Counter 累计 JSON 合规率、
   无效动作分类计数，train() 结束统一打印。GRPO 调参的第一依据就是这张表——
   「reward 不涨」时先看是格式问题还是世界分问题。
3. **verl 备份共享同一份 reward 逻辑**：`reward/verl_adapter.py` 只是签名转换，
   内部直接调用 TRL 版的 `rollout_first_step_reward`。两个框架若各写一份
   reward，「备份」就失去了口径一致性意义。

### 🐛 D0-P2-18 GRPO 冒烟暴露的真相：全垃圾组内没有梯度（SFT 必要性实证）

冒烟输出（微型随机模型）：

```
rewards/trl_reward/mean': '-0.9915', 'reward_std': '0',
'frac_reward_zero_std': '1', 'loss': '0'
===== Rollout 体检 ===== 样本数=4  JSON合规率=0.0%
```

链路完全符合设计：乱码 → 格式惩罚 -1 兜底；同组样本全是垃圾 → 环境状态
未被改变 → Greedy 补齐的结局相同 → 组内 std=0 → 零优势 → loss=0。

这**不是 bug，是 GRPO 的数学性质在报信**：组内没有差异就没有梯度。
推论直指 SFT 冷启动的存在意义——把模型推进「部分输出合法 JSON」的区间，
让组内出现好/坏分化，训练才有抓手。计划文档 §10「先跑 SFT-only 确保
格式合规」这条风险对策在这里得到了第一手实证。

### 💡 D0-P2-19 SFT 数据的动作分布观察：wait 占 78% 是否有害？

`build_sft_data.log`：3000 样本中 wait 13332 / accept 1102 / move 566。
直觉上担心模型学成"永远等待"。分析后接受现状：
wait 占比高是**状态条件的自然结果**（5 辆车多数时间在途，在途车唯一合法
动作就是 wait），模型学的是 P(action|state)，idle+有单状态下 accept 才是
主流标签。真正的风险指标是 GRPO 阶段的 `unknown_order/vehicle_not_idle`
计数——已进 rollout 体检，服务器实跑时回看。**记录在案，不预调。**

### 💡 D0-P2-20 评估器的 TinySmokeEngine：把"链路对不对"再解耦一次

evaluate.py 的 model 后端需要真实权重，但评估器自身的 bug 不该等到
服务器上才发现。`--smoke` 用微型随机模型走完 chat模板→generate→JSON抢救→
环境步进→六指标聚合整条管线。实测输出 `json%=0.00`（乱码模型的正确表现）、
income≈129（Greedy 补齐兜底正常）——链路健康。

### ✅ 本地验证最终状态

```
$ pytest tests/ -q                          # 27 passed
$ python data/preprocess_nyc.py --synthetic # 合成参数(4km网格+配平λ)
$ python baselines/run_baseline.py --episodes 20 --tag synthetic
  greedy: income=116.03 done%=86.95 | random: 82.21/62.04 | fixed_zone: 64.38/45.91
$ python data/build_sft_data.py             # 50轨迹→3000单轮样本
$ python training/sft_train.py --smoke-test --cpu      # 8步, loss 11.95→11.88
$ python training/grpo_train_trl.py --smoke-test --cpu # 2步, 体检表打印正常
$ python evaluation/evaluate.py --backend policy --policy greedy --episodes 5
$ python evaluation/evaluate.py --backend model --smoke
$ python evaluation/visualize.py            # 三图出图, shock图按缺数据跳过
```

### 📋 遗留事项（等服务器）

| # | 事项 | 触发时机 |
|:--|:--|:--|
| 1 | 真实 NYC parquet 到位 → preprocess_nyc.py 实跑替换合成参数 | 用户手动下载完成后 |
| 2 | SFT 合规率 <85% 时加 epoch 或检查 chat template | §4 体检不达标 |
| 3 | vLLM 批量推理提速（当前逐条 chat） | 百局级评估耗时成为瓶颈 |
| 4 | LLM 后端加入热力图对比（现仅规则策略参考系） | GRPO 训练完成 |
| 5 | num_generations=4 OOM 时降 2 并回填 configs.fallback | 训练首步 OOM |

---

## 2026-08-25 · Day 0（终²）：真实 NYC 数据落地 —— 两次环境标定实录

> 用户手动下载 `yellow_tripdata_2024-01.parquet`（实测 **48MB**——计划文档写
> ~3GB，第四处文档数字失实，前有 OptiBench 605≠816 / SearchBench 笔误 /
> 模型 ID 不存在）。真实数据一到位，立刻暴露了合成数据掩盖不住的问题。

### ✅ D0-P2-22 真实数据预处理：数字与计划文档互相印证的部分

```
原始 2,964,624 行 → 清洗后 2,866,890（剔时长/距离/费用越界 97,734 条）
Top10 zones: [237 UES-S, 161 MidtownCtr, 132 JFK, 236 UWS-S, 162 MidtownE,
              230 TimesSq, 186 Broadway, 142 LincolnSq, 138 LGA, 239 MidtownE]
覆盖率 39.7%（计划文档预估 ~40% ✓）   高峰小时 17:00（晚高峰 ✓）
票价矩阵: UES→JFK $70.0 / UES→LGA $41.5（真实机场经济结构自动浮现）
距离矩阵保留了最大 8min 的方向不对称（haversine 给不出的真实交通特征）
```

**这一段是"用真实数据造仿真参数"路线的回报**：所有数字不需要解释，
面试官自己会认出 JFK 的 $70。

### 🐛 D0-P2-23 标定第一课：完成率从 87% 崩到 29%，等待窗口不是真杠杆

真实参数下的首轮基线：Greedy 完成率仅 **28.6%**（合成网格上是 87%）。

诊断分两步，各用一个对照实验：

1. **假设「max_wait 太短」→ 部分成立但非主因**。三档实测：
   `(3,8)→33% / (4,12)→35% / (5,15)→39%`。窗口翻倍只救回 6 个点——
   因为瓶颈根本不在这。
2. **真凶是运力天花板**：~30 单/小时 ÷ (5 车 × 每单 20-40 分钟服务时长)
   ≈ 结构性完成上限 40-50%。需求端才是正确杠杆，二档实测：

```
λ_total=0.50/min → done%=32.6（重度过饱和）
λ_total=0.35/min → done%=47.8（中度稀缺，选单压力仍在）← 选定
λ_total=0.25/min → done%=64.9（轻度稀缺，收入总量下滑、决策边际影响变小）
```

**最终标定**：`target_demand_per_step=0.5→0.35`，`order_max_wait_range=(3,8)→(4,12)`。
标定后基线（50 episodes，`logs/baseline_nyc_real.log`）：

```
greedy:      income=87.13±30.71  done%=46.18  wait=5.23min  idle%=72.30
fixed_zone:  income=72.22±34.66  done%=30.14
random:      income=44.30±31.86  done%=21.46
```

层级拉开、差距显著 —— GRPO 的超越目标明确（先打 Greedy 的 $87/46%）。

方法论沉淀：**环境"难度"不是一个旋钮而是一组耦合旋钮**
（需求总量 × 等待窗口 × 运力 × 距离尺度），调参前先算运力天花板这个
解析上界，再决定动哪个旋钮——盲试是浪费 episode。
另一个值得记住的对照：**合成数据的"健康指标"会在真实数据面前全部重估**，
所以 §10 风险表坚持的"先跑基线再训练"必须在真实参数下重新执行一遍，
合成阶段的结论一个都不继承。

### 📌 附带修正

- grpo_train_trl.py 结尾提示语把 merge 步骤写成了不存在的
  `scripts/merge_lora.sh`，改为实际的 `python training/merge_lora.py ...`
  （提示语也是接口——指向不存在文件的提示比没有提示更糟）。

### ⚠️ D0-P2-24 网络实录：push 阶段 GitHub 连接失败

`git push` 报 `Error in the HTTP2 framing layer`；换 `http.version=HTTP/1.1`
重试两次均挂起超时。commit 已安全落本地，待网络恢复后
`git push origin main` 补推即可。这与用户最初"担心网络问题所以手动下载数据"
的判断互相印证——**国内环境下所有出网操作都要有"本地已落盘、随时可重放"的兜底**：
代码靠 git 本地提交，数据靠手动下载，模型走 modelscope。

### ✅ 真实数据端到端状态

```
$ python data/preprocess_nyc.py            # 真实参数入库(scale=0.0217)
$ pytest tests/ -q                         # 27 passed
$ python baselines/run_baseline.py --episodes 50 --tag nyc_real   # 上表
$ python data/build_sft_data.py            # 3000 单轮样本(accept 506/move 270/wait 14224)
$ python training/sft_train.py --smoke-test --cpu     # 通过
$ python training/grpo_train_trl.py --smoke-test --cpu # 通过(体检表正常)
$ python evaluation/visualize.py           # 图表以真实参数重建
```

剩余全部为服务器侧动作，见 `docs/server_runbook.md`。

---

## 2026-08-25 · Day 0（终³）：上线前全面 review —— 4 个真问题与一次信号解剖

> 用户要求「review 一遍代码」。方法沿用 P1：静态精读全部模块找跨模块协议
> 不一致 + 全量复跑验证。结果：**27 测试全绿的代码里仍抓出 1 个服务器必踩的
> 关键 bug 和 3 个次级问题** —— 单测永远替代不了人眼走查。

### 🔴 R1 download_models.sh 的 shell/python 变量作用域 bug（服务器阻断级）

原脚本把「下载」和「拷贝」拆成两个 python heredoc，第二段引用 `$snap`——
但 `snap` 是第一段 **python 进程内部**的变量，shell 展开时为空字符串。
后果：模型下载成功、拷贝静默失败、tokenizer 校验报路径不存在——
发生在服务器上的深夜，浪费的是最贵的排错时间。
修复：合并为单个 heredoc（下载→拷贝→校验一个进程内完成）。
教训：**bash 里的变量不会进入 python 的 heredoc，反之亦然；跨进程传值
要么用环境变量、要么用 stdout 解析、要么干脆别拆进程。**

### 🟡 R2 env 的 λ 缺失回退值是一颗陈旧地雷

`self.order_rates.get(z, 0.3)` 的 0.3 是标定前（总需求≈3 单/分）的数字；
现在总预算才 0.35 单/分，若 JSON 恰好缺某个 zone 的 key，
这一个 zone 就能吃掉几乎全部预算——而且只在配置不全时触发。
改为回退 0.0（无数据=无需求）。**魔法数字的保质期只到下一次调参，
带默认值的 `.get()` 是最容易漏改的位置。**

### 🟡 R3 可视化三连：键名冲突 / 冒烟污染 / 硬编码

1. 不同 tag（synthetic/nyc_real）的基线结果键名相同，合并字典时后者覆盖前者
   ——碰巧 glob 顺序让真实数据赢了，属于「错误设计+幸运执行」；
   改为系列名携带 tag。
2. `eval_model_smoke*.json`（乱码模型的链路冒烟）会被图1 收进正式对比——过滤。
3. 热力图硬编码 5 辆车——改读 EnvConfig。

### ⚡ R4 性能：GRPO reward 的隐藏磁盘 I/O

reward 重放每次构造 `LightDispatchEnv()` → 每次从磁盘读同一个
zone_rates.json。训练一步 = num_generations×batch 次 = 数百上千次重复读。
加 `@lru_cache` 参数加载层（参数文件训练期不可变，缓存安全的前提是
env 对它只读——注释里写明了这个契约）。

### 🔬 D0-P2-24 信号抽查的一场虚惊：恒定 -0.10 差值的解剖

抽查「主动接单 vs 全员等待」的首步 reward 差值时发现三个种子差值几乎
恒等 -0.100，怀疑记账 bug。逐分量对照后真相：

```
seed 103 初始队列=0（λ配平后常见）
GOOD 模板盲接 order_0/1 → 引用不存在的订单 ×2 → 两车判无效
→ coverage=3/5=0.6 → 格式分 = -0.05×2 = -0.10 ✓ 与世界分无关
```

**不是 bug，是格式惩罚在正确惩罚「幻觉接单」。** 顺带确认了 reward 的
经济学也在工作：不看位置盲目的 accept 平均反而输给 wait（空驶成本 +
占用机会成本），这正是我们想要模型学会的权衡。

### 💡 D0-P2-25 review 抓出的真正设计缺口：74% 空队列开局

信号抽查顺藤摸瓜：λ 配平后单分钟期望仅 0.35 单 ⇒ **74% 的初始局面是
空队列**。两个代价：① 任务过度偏向「空载起步决策」，带队列调度技能
覆盖不足；② GRPO prompt 多样性塌缩（四分之三的 prompt 长得一样）。
修复：`warmup_minutes=5` —— reset 时预演 5 分钟到达+超时（淘汰不计入
episode 统计：发生在开表之前），调度器面对「继承的队列」接手。
效果：空开局 74%→26%，队列均值 1.41。连带更新：
冲突消解测试的注入单改用高 wait 保证排序确定性；全局基准刷新为
Greedy $100.7/46.8% > Fixed-Zone $82.7/31.2% > Random $60.0/24.7%。

### ✅ Review 后最终状态

```
pytest 27/27 · bash -n 三脚本语法通过 · 四图重出 · SFT 数据以热身环境重建
```

---

## 2026-08-25 · Day 0（终⁴）：verl / TRL 两条训练路径的「能跑通什么」实测

> 用户问：verl 和 TRL 到底跑通没有？诚实回答并补齐证据链。

### 📊 验证状态总表（本地 Mac 无 GPU 的边界内）

| 路径 | 已验证 | 无法本地验证 |
|:--|:--|:--|
| **TRL 主线** | SFT/GRPO 脚本微型模型**真实运行通过**（loss 收敛、reward 函数真实触发、adapter 落盘、trainer_state.json 生成）| 4B 模型上的显存占用与收敛性 |
| **verl 备份** | ① 数据链路真跑：200 条局面 parquet，三列约定正确；② reward 适配器单测过；③ **32 个 CLI flag 对 v0.7.1 实物源码逐个核对全通过** | GPU 上的 ray/vLLM/FSDP 启动 |

### 🔍 verl flag 审计：对着实物源码核对，而不是对着文档记忆

GitHub 不可达 → 改从清华 PyPI 镜像下载 `verl==0.7.1` 的 whl 解包审计。
第一轮审计差点误判：直接 flatten `ppo_trainer.yaml` 只命中 9/32——
**v0.7.1 改成了 hydra 组合式配置**，真正的 key 散在 8 个组件 yaml 里，
由 defaults 段挂载到不同前缀（`data@data` / `actor@actor_rollout_ref.actor` /
`optim@optim`…）。按挂载规则重组后：

```
32 flags 全部有效 ✅
关键确认: rollout.mode 合法值 sync/async(默认async)
         kl_loss_type 默认即 low_var_kl(与我们显式值一致)
唯一弃用项: ppo_micro_batch_size [Deprecated] → 已改 ppo_micro_batch_size_per_gpu=1
```

方法论沉淀：**对迭代快的框架，「flag 存在性」必须对 whl 实物核对；
且新版本可能重构配置组织方式（平铺→组合），审计工具要跟着配置哲学走。**
P1 review-R8 当年只核对了 flag 名，这次连挂载结构一起核了——同一课的进阶版。

### 🐛 附带两个 bash 教训（都是本次编辑自己埋的、当场抓住）

1. 在续行命令中间插 `# 注释 \` —— bash 会把后续所有 flag 吞进注释，
   `bash -n` 都拦不住语义损坏（语法上合法）。注释只能放命令外。
   （已修复；这条和 R1 的 shell/python 作用域是同一主题：**多语言拼接处的
   注释与变量都要格外小心**。）
2. 编辑时 oldString 带上下文、newString 忘带 → 误删 `kl_loss_coef` 行。
   grep 复查当场恢复。**改完必看 diff 是唯一可靠的防线。**

### ✅ TRL 复跑证据（本轮新鲜输出）

```
sft_train --smoke-test --cpu : loss 11.95→11.88, adapter 保存 ✓
grpo_train_trl --smoke-test --cpu:
  rewards/trl_reward/mean=-1.008  frac_reward_zero_std=1（乱码组零梯度,符合预期）
  Rollout体检: 样本4 JSON合规率0% 世界分-0.0033 格式分-1.0
  outputs/grpo_model/checkpoint-2/trainer_state.json 生成 ✓
  → visualize 训练曲线用真实冒烟数据绘制 ✓
prepare_grpo_parquet: 200 局面入库, ground_truth={"seed":100} ✓
```

---

## 2026-08-25 · Day 0（终⁵）：增量 review —— 文档命令与代码参数的一致性走查

> 全面 review 之后代码又动了三处（verl 脚本两次手术、download_models 重写、
> parquet 脚本新增），且「runbook 里的命令」从未被对照 argparse 定义逐条验过。
> 增量走查四件事：py_compile 全仓 / 死引用扫描 / verl 脚本终态通读 / 
> runbook+README 每条命令对 argparse。

### 🔴 抓到的集成缺口：SFT 体检命令会当场崩

runbook §4 让 SFT 完成后立刻跑
`evaluate.py --backend model --model outputs/sft_model/final` 做格式体检。
但 `outputs/sft_model/final` 是 **PEFT adapter 目录**（只有低秩增量），
`HFEngine` 裸 `from_pretrained` 加载不了它——这条「训练完第一件事」的命令
在服务器上必崩，而且崩在用户最没防备的节点。

修复：HFEngine 检测 `adapter_config.json` → 自动读取其中的
`base_model_name_or_path` 回退加载基座再挂 adapter（vllm 引擎无此能力，
仍必须先 merge——两个引擎的能力差异在 runbook 里写明）。

教训：**文档里的每条命令都该有"这个路径此刻是什么形态"的意识**——
adapter 目录、合并目录、完整权重三种形态在这个 pipeline 里轮番出现，
任何一处张冠李戴都是服务器上的深夜。

### ✅ 其余走查结论

```
py_compile 全部 .py 通过 · 无 merge_lora.sh 类死引用 · verl 脚本终态通读干净
runbook/README 全部命令的 flag 与 argparse 定义逐一比对通过
种子隔离复核: SFT[0,50) GRPO[100,300) EVAL[1000,+) 三段零重叠
shock 配对逻辑复核: eval_<tag>_shock.json ↔ eval_<tag>.json 命名闭环 ✓
pytest 27/27
```

---

## 2026-08-26 · Day 1：第三方全面 review —— 种子口径分裂与评估解码两处修复

> 独立 review 轮（逐文件精读全部模块）。单测全绿的仓库里又抓出 1 个结果有效性
> 级问题和 1 个可复现性问题，外加文档漂移若干。

### 🔴 R5-1 基线基准与模型评估不在同一批考卷上（结果有效性级）

`run_baseline.py` 用 `env.reset(seed=seed)`（seeds **[0,50)**），而 `evaluate.py`
的模型评估用 `EVAL_SEED_OFFSET + seed`（**[1000,1050)**）。三重后果：

1. README 里「GRPO 要打破的」Greedy $100.7/46.8% 是 seeds 0..49 上的数字，
   模型评估却在 seeds 1000..1049 上跑 —— 收入 episode 间标准差 ±$30，
   跨种子比较「收入高 x%」的结论被场景差异污染；
2. 更糟的是 seeds [0,50) 恰好与 SFT 轨迹的训练局面重叠 —— 基线在
   「给老师做过的题」上自测，数字有偏高的嫌疑；
3. D0-P2-13 写的「对照实验的唯一变量必须是策略本身」在种子维度上失守了。

**修复**：run_baseline.py 统一到 `EVAL_SEED_OFFSET` 段，基线全部重跑。
新基准（50 eps，seeds=[1000,1050)）：

```
greedy:      income=101.49±38.04  done%=44.05  wait=5.48min  idle%=69.0
fixed_zone:  income= 77.72±28.28  done%=29.43
random:      income= 65.51±30.81  done%=27.51
```

层级不变（Greedy > Fixed-Zone > Random），README 基准行已同步刷新；
交叉验证：evaluate.py --backend policy greedy 3 局 $98.5/51.1%，量级吻合。

方法论沉淀：**「同一种子段」和「同一环境版本」一样是对照实验的前置条件——
种子漂移不会让任何东西报错，只会让结论悄悄失效。**

### 🟡 R5-2 评估解码温度与训练探索温度耦合

HFEngine/VllmEngine 此前直接复用 `cfg.DEFAULT_GRPO.temperature=0.7` 采样。
评估要的是「同一 checkpoint 重评 bit 级一致」+ 配对比较不被采样噪声放大
（P1 评估器就是贪心口径）。修复：新增 `--temperature`（默认 0=贪心），
两个引擎按温度分支；训练期探索温度仍在 configs.GRPOConfig，口径独立。

### 📝 附带修正

- README pipeline 图仍写「质心 haversine 距离矩阵」——实现早在 D0-P2-14
  就改成了 OD 行程时长中位数。图是给人看的第一印象，漂移的图比没有图更糟。

### ✅ 修复后状态

```
pytest 27/27 · bash -n 通过 · py_compile 通过
baseline_metrics_{nyc_real,synthetic}.json 以评估段种子重出
figures/ 四图重建 · README 基准行更新
```

---

