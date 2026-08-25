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

