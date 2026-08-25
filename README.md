# agentic-rl-central-dispatcher

基于 **Agentic RL（GRPO）** 的网约车动态调度系统 —— 单 LLM Central Dispatcher 范式。

> 项目二。计划文档：`../project2_agentic_rl_central_dispatcher.md`
> 状态：**仓库占位，代码未开始** —— 按双轨计划，项目一代码完成并服务器开训后启动本项目。
> 技术栈与项目一完全复用（Qwen3-4B + GRPO + LoRA），只替换环境与 reward：
>
> | 组件 | 计划 |
> |:---|:---|
> | 环境 | `LightDispatchEnv`：10 zones × 5 车 × 60 步，状态文本化、动作 JSON 化，~250 行纯 Python |
> | 数据 | NYC TLC 2024-01（Top10 热点 zone 的泊松到达率 + zone 距离/费用矩阵） |
> | 基线 | Greedy / Random / Fixed-Zone 三对照 |
> | Reward | 收入 .35 + 等待惩罚 .25 + 空驶成本 .20 + 完成率 .15 + 超时惩罚 .05（episode-level）|
> | 冷启动 | Greedy 策略生成 50 条 SFT 轨迹 |
>
> 开发实录同样走 DEVLOG 模式（见项目一 `docs/DEVLOG.md` 的记录约定）。
