# 在 MinT / Tinker 上跑 VitaBench，并用自有数据追求涨点

## 1. 目标

本 requirement 定义一个新的 `experiments/vitabench/` 实验，目标是在当前 `mint-cookbook` 合约下，基于 `Qwen/Qwen3.6-35B-A3B` 建立一条可审计、可复现实验线：

- benchmark 固定为官方 `VitaBench`
- 首期执行模型固定为 `Qwen/Qwen3.6-35B-A3B`
- 运行时默认遵守本仓库当前 `mint` 命名约定
- 如果底层依赖仍是 `tinker==0.15.x`，允许局部使用 `import mint as tinker` 兼容桥，但 `README`、CLI、环境变量、需求文档仍使用 `mint` / `MINT_*` 术语
- 先打通官方 benchmark eval 路径，再用**自有训练数据**做涨点

本 requirement 明确区分四层对象，避免后续实现时混淆：

- `benchmark`：官方 VitaBench benchmark contract
- `reproduction target method`：同 backbone 的公开结果锚点，即 `Qwen3.6-35B-A3B` 的公开 VitaBench 结果线
- `execution baseline`：本仓库里第一条必须真实跑通的本地实验线
- `training route`：基于自有数据，把本地 execution baseline 往更高 VitaBench 分数推进的路线

当前一句话目标定义如下：

> 以官方 `VitaBench` 为固定 benchmark，以 `Qwen/Qwen3.6-35B-A3B` 为首期可执行基线，先在本地复现稳定的 eval-only 路径，再利用自有 agent/tool-use 数据进行训练，在**不改变 benchmark contract、不过度污染 benchmark 测试集**的前提下追求 VitaBench 涨点。

本 requirement 与仓库级 contract 保持一致：

- canonical benchmark 入口是 `uv run train.py --eval-only --eval-data <full_eval_path>`
- canonical 训练入口是 `uv run train.py`
- 本地 dry-run 验证入口是 `uv run train.py --dry-run --eval-data <smoke_eval_path>`
- `autoresearch.sh` 是自动实验 wrapper 入口
- `train.py` 必须打印稳定的 `METRIC name=value` 行

首期目标实验目录：

- `experiments/vitabench/`

---

## 2. benchmark 定义与 contract

`VitaBench` 是一个面向真实生活服务场景的交互式 agent benchmark。根据官方 repo / 网站 / 论文摘要，当前公开 benchmark 的关键事实是：

- 任务覆盖 `delivery`、`instore`、`ota` 三类生活服务场景
- 环境包含 `66` 个工具
- benchmark 由 `100` 个 cross-scenario tasks 与 `300` 个 single-scenario tasks 构成
- 官方强调 `100` 个 cross-scenario tasks 是 main results
- 评测采用 rubric-based sliding window evaluator
- 官方运行接口区分 `user-llm`、`agent-llm`、`evaluator-llm`
- 官方 CLI 明确暴露 `language`、`domain`、`num-trials`、`max-steps`、`max-concurrency`

因此，本实验的 benchmark contract 需要分两层冻结：

### 2.1 主 benchmark 线

主 benchmark 线固定为：

- `VitaBench cross-scenario`
- 即官方 `100` 个 cross-scenario tasks
- 这是本实验对外主汇报口径

原因很直接：

- 官方 README 和 leaderboard 都把 cross-scenario 视为 main results
- cross-scenario 更符合“复杂多工具、多轮、多约束 agent 能力”的目标
- 如果训练目标是“真正涨 VitaBench”，最有价值的是先涨 cross-scenario 主指标，而不是只涨单域简单分项

### 2.2 辅助 benchmark 线

辅助 benchmark 线保留：

- `delivery` single-scenario
- `instore` single-scenario
- `ota` single-scenario

这些分项指标用于：

- 诊断模型在哪个 domain 掉点
- 判断训练是否只在单域提升、但损伤跨域
- 做 reward / data mixture 的调参依据

### 2.3 benchmark 版本冻结

VitaBench 官方在 `2026-01` 公布过一次更新版本，说明包括：

- rectified datasets and tools
- upgraded evaluation models
- updated metrics for proprietary and open language models based on the new evaluator

因此，本实验不能只写“跑 VitaBench”，而必须冻结以下对象：

- 官方 VitaBench repo 的 commit / tag
- 本地引用的 `vitabench-view` repo 的 commit / tag
- 本地实际采用的 evaluator 配置
- `user-llm`
- `agent-llm`
- `evaluator-llm`
- language 设定：`chinese` 或 `english`
- domain 设定：`delivery,instore,ota` 或单域
- `num_trials`
- `max_steps`
- `max_concurrency`
- agent 是否开启 thinking
- evaluator LLM 是什么
- tool schema 版本
- prompt 模板版本

只要以上任一项变化，就不能把新结果与旧结果直接并排比较；必须显式标成新的 benchmark contract 版本。

### 2.4 对 `vitabench-view` 的定位

你给出的参考代码仓库是：

- `https://github.com/Ori-Replication/vitabench-view`

基于当前公开内容，这个 repo 更像是**围绕官方 VitaBench 的轻量镜像 / 运行包装**，而不是另起炉灶的独立 benchmark fork。它保留了与官方 README 接近的 `vita run` / `vita view` / `vita log-view` 工作流，并额外提供了如 `run_single.sh` 这类便捷脚本。

因此，本 requirement 固定如下定位：

- benchmark truth 以官方 `VitaBench` repo / website / evaluator 为准
- `vitabench-view` 是首期**参考 eval 代码与观测 UI**来源
- `experiments/vitabench/` 可以 vendor / reference `vitabench-view` 的部分运行逻辑
- 但 canonical 运行入口必须始终回到本仓库的 `train.py`

也就是说：

- 可以参考 `vitabench-view`
- 不能把 `vitabench-view` 当成新的 benchmark 定义者

---

## 3. 最新公开结果总结

截至 `2026-05-07`，当前与本实验最相关的 VitaBench 公开结果有两组，必须分开看。

### 3.1 官方 VitaBench leaderboard 线

官方网站在 `2026-01-22` 更新的 leaderboard 显示：

- 顶部 cross-scenario 成绩约为 `32.5`
- 官方 summary 明确写到：即使最强模型，在 cross-scenario tasks 上也只有 `32.5%` success rate

这一组结果的重要含义是：

- VitaBench 仍然是一个难 benchmark
- 主 benchmark 线的绝对分数并不会很高
- “涨点”的价值主要体现在**相同 contract 下的相对提升**

当前官方 leaderboard 中，与本实验最相关的参考项包括：

- `Gemini-3-Flash (high)`：cross-scenario `32.5`
- `LongCat-Flash-Thinking-2601`：cross-scenario `29.3`
- `Qwen3-235B-A22B-Thinking-2507`：cross-scenario `14.5`
- `Qwen3-235B-A22B-Instruct-2507`：cross-scenario `12.3`

这些数字说明两点：

- 官方 leaderboard 上，Qwen 系在该 benchmark 上仍有较大优化空间
- 若本实验最终能把 `Qwen3.6-35B-A3B` 跑到显著高于公开 Qwen 官方 leaderboard 锚点，就有实际研究价值

### 3.2 Qwen 官方模型卡 / blog 线

`Qwen/Qwen3.6-35B-A3B` 的官方模型卡与 `2026-04-15` 博文给出了一个 `VITA-Bench = 35.6` 的 general-agent 数字。

这组数字**不能直接当作官方 VitaBench leaderboard 可比结果**，原因是当前公开页面没有把以下信息完整对齐到官方 leaderboard：

- 当前模型卡明确说明它采用的是 `Avg subdomain scores` 口径
- 模型卡还明确说明：`The judge model is updated to Seed2.0.`
- 这与官方 leaderboard 页面强调的 benchmark/evaluator 更新口径不必然相同
- agent scaffold、trial 聚合方式、judge prompt 是否完全一致，公开信息仍不足以证明

因此，本 requirement 对这组数字的定位固定为：

- 它是**同 backbone、同模型家族、同任务类型**的公开正向锚点
- 它不是本实验能直接宣称“已复现”的 leaderboard 数字
- 它更适合做 `reproduction target effect`，不适合做“官方 leaderboard 复刻声明”

### 3.3 当前 requirement 的结论

截至 `2026-05-07`，本实验最合理的公开参考线应拆成：

- `official benchmark comparison line`
  - VitaBench 官方 leaderboard `2026-01-22`
- `same-model public target line`
  - Qwen 官方模型卡 / `2026-04-15` 博文中的 `Qwen3.6-35B-A3B` `VITA-Bench = 35.6`

也就是说：

- 本实验的**benchmark 可比性**，以官方 VitaBench leaderboard contract 为准
- 本实验的**同 backbone 目标效果**，以 Qwen 官方模型卡 / blog 的 `35.6` 为辅助公开目标

### 3.4 立项版公开盘面

为了让后续项目汇报更稳，这里把当前公开盘面按“是否与官方主线直接可比”拆开列出。

| 线别 | 来源 | 日期 | 指标 / 口径 | 结果 | 与官方 cross-scenario 主线是否直接可比 |
| --- | --- | --- | --- | --- | --- |
| 官方 benchmark 主线 | VitaBench leaderboard | 2026-01-22 | cross-scenario success rate summary | `Gemini-3-Flash (high) = 32.5` | 是 |
| 官方 benchmark 主线 | VitaBench leaderboard | 2026-01-22 | cross-scenario success rate summary | `LongCat-Flash-Thinking-2601 = 29.3` | 是 |
| 官方 benchmark 主线 | VitaBench leaderboard | 2026-01-22 | cross-scenario success rate summary | `Qwen3-235B-A22B-Thinking-2507 = 14.5` | 是 |
| 官方 benchmark 主线 | VitaBench leaderboard | 2026-01-22 | cross-scenario success rate summary | `Qwen3-235B-A22B-Instruct-2507 = 12.3` | 是 |
| 作者方技术报告线 | LongCat-Flash-Thinking README | 2026-02 左右公开 | `VitaBench = 29.3` | `29.3` | 大体对齐，但最终仍以官网 leaderboard 为准 |
| 同 backbone 自报线 | Qwen3.6-35B-A3B model card / blog | 2026-04-15 | `Avg subdomain scores`, judge updated to `Seed2.0` | `35.6` | 否，不能直接当官网 leaderboard 数字 |

这张表的用途不是做论文式综述，而是明确一件事：

- 本实验后续所有“涨点”主叙事，必须锚在官方 benchmark 主线
- 但同 backbone 目标效果线可以额外参考 Qwen 官方自报值

---

## 4. reproduction target method

当前 requirement 将 `reproduction target method` 固定为：

- `Qwen3.6-35B-A3B` 在 VitaBench 上的公开 agent 能力线

更具体地说：

- 我们不是要复现 `Gemini-3-Flash`
- 也不是先追 `LongCat-Flash-Thinking-2601`
- 更不是泛泛地“做一个 VitaBench baseline”

而是要做一条更聚焦、更可执行的线：

> 使用 `Qwen/Qwen3.6-35B-A3B` 作为固定 backbone，在官方 VitaBench contract 上建立本地可执行 benchmark 路径，并通过自有数据训练，把本地成绩尽量推向或超过该模型公开披露的 VitaBench 效果线。

这样选的原因如下：

1. 它和你的明确需求完全一致
   - 用户已经指定 `tinker Qwen3.6-35B-A3B`
2. 它是开源权重
   - 相比 Gemini / Claude / o3 一类 proprietary 模型，更适合本仓库做可审计训练
3. 它自带公开的 tool-use / serving 指南
   - Qwen 模型卡给出了 SGLang / vLLM 的 tool use 启动参数
4. 它有同模型 family 的公开 VitaBench 成绩
   - 虽然不等同于官方 leaderboard 线，但足以构成“同 backbone 目标效果”
5. 它允许把“模型训练涨点”和“agent scaffold 改进”分开管理
   - 便于后续做 clean ablation

本 requirement 同时明确一个边界：

- 当前目标不是声称“完整复现 Qwen 官方内部 VitaBench 评测栈”
- 当前目标是构造**本仓库自己的官方 VitaBench 可比执行线**，再对这条线做训练优化

---

## 5. comparison baselines 与 execution baselines

### 5.1 comparison baselines

当前 requirement 建议保留以下公开 comparison baselines：

- VitaBench 官方 leaderboard `2026-01-22`
  - `Gemini-3-Flash (high)` cross-scenario `32.5`
  - `LongCat-Flash-Thinking-2601` cross-scenario `29.3`
  - `Qwen3-235B-A22B-Thinking-2507` cross-scenario `14.5`
  - `Qwen3-235B-A22B-Instruct-2507` cross-scenario `12.3`
- Qwen 官方模型卡 / `2026-04-15` blog
  - `Qwen3.6-35B-A3B` VITA-Bench `35.6`

这些 comparison baselines 的作用不同：

- 官方 leaderboard 数字：提供公开 benchmark 上下文
- Qwen blog 数字：提供同 backbone 的目标效果线

当前 requirement 进一步建议把 comparison baselines 分成三级：

- `Tier 1`
  - 官方 VitaBench leaderboard 上与本实验最相关的 cross-scenario 主线
- `Tier 2`
  - 作者方 LongCat 系公开技术报告 / README 中的 VitaBench 结果
- `Tier 3`
  - 厂商模型卡或 blog 自报结果，例如 Qwen3.6 的 `35.6`

这个分级的意义是：

- `Tier 1` 用来做 benchmark 可比叙事
- `Tier 2` 用来理解 benchmark 作者方自己的方法上限
- `Tier 3` 用来设定同 backbone 或同家族的现实目标

### 5.2 primary execution baseline

本实验的 primary execution baseline 固定为：

- model: `Qwen/Qwen3.6-35B-A3B`
- runtime: `mint` 命名的本地单实验 `train.py`
- backend: MinT / Tinker-compatible backend
- benchmark evaluator: VitaBench 官方 evaluator contract

首期 primary execution baseline 要求：

- 不做任何训练
- 先跑通 eval-only
- 固定 prompt / tool / retry / clarification policy
- 保存完整 simulation logs
- 产出可复验的本地 baseline 指标

### 5.3 optional secondary execution baselines

可以保留两个可选 secondary baselines，但不是 phase 1 必须项：

- `Qwen/Qwen3-32B`
  - 用于对比“Qwen3.6 这代 backbone 带来的提升”
- `Qwen3-235B-A22B-Instruct` 或 `Qwen3-235B-A22B-Thinking`
  - 仅当你的运行资源允许时，作为同家族更大模型参考

这两个 secondary baselines 的价值是：

- 判断涨点到底来自训练，还是来自 backbone 更换
- 给后续 reward / data scaling 提供规模参考

但 phase 1 不建议同时做多个 runnable baselines，因为这会稀释主线。

### 5.4 thinking / tool use 的固定要求

由于 Qwen3.6 模型卡明确给出了 tool-use 部署方式，phase 1 需要把以下内容视为 contract 变量：

- 是否启用 thinking
- 是否保留 thinking 历史
- tool call parser 设定
- max context length
- sampling 参数
- `user-llm` 与 `agent-llm` 是否共用同一模型
- `evaluator-llm` 是否沿用官方默认或本地替代

其中：

- Qwen 官方建议 thinking mode 默认开启
- 对 tool use，SGLang / vLLM 都给了明确启动参数
- 对 agent 任务，`preserve_thinking` 是值得保留的候选项

但本 requirement 的态度是：

- phase 1 可以探索这些选项
- 一旦得到本地基线，必须冻结
- 训练前不要继续漂移 agent 配置

### 5.5 两条涨点线必须分开

当前 requirement 额外强调：VitaBench 涨点至少有两种来源，后续实现与汇报必须分开。

- `model-improvement line`
  - 通过 SFT / DPO / RL 改模型参数
- `agent-scaffold line`
  - 通过 prompt、tool policy、clarification policy、thinking policy、context folding、retry policy 改系统行为

这两条线都可能带来涨点，但不能混着报。最低要求是：

- 先冻结一个 `M1 baseline`
- 每次只改一类主要变量
- 把“模型训练带来的提升”和“agent scaffold 带来的提升”拆开做 ablation

---

## 6. 算法路线选择

当前 requirement 对 `SFT / DPO / GRPO` 的推荐顺序非常明确：

### 6.1 phase 1：先做 SFT

默认首选 `SFT`，原因如下：

- 你已经明确要“用自己的数据集训练”
- VitaBench 的失败通常不仅仅是最终答案错，更常见的是：
  - 不会澄清用户意图
  - 工具调用格式不稳定
  - 多轮上下文中丢约束
  - 跨域计划顺序错误
  - 过早下结论或循环调用工具
- 对这些问题，自有 demonstration 数据最直接的第一条路线就是 SFT

因此，本 requirement 的首条训练路由是：

- `自有 agent trajectories / demonstrations -> SFT -> official VitaBench eval`

### 6.2 phase 2：再做 preference tuning

如果你能构造 chosen / rejected 轨迹对，则第二阶段推荐 `DPO` 或同类 preference tuning，而不是直接上 RL。

适合做 pairwise preference 的对比维度包括：

- 澄清 vs 不澄清
- 正确工具链 vs 绕远路 / 死循环
- 保留关键约束 vs 遗漏关键约束
- 成功完成任务 vs 最终失败
- 较短且稳定的成功轨迹 vs 冗长且脆弱的成功轨迹

这一阶段的作用是：

- 把“只是会做”进一步变成“更稳地做”
- 在不引入高噪声 RL 的前提下，塑造 agent 行为偏好

### 6.3 phase 3：最后才考虑 GRPO / RL

只有在以下条件满足后，才建议进入 `GRPO` 或其他 RL 路线：

- official benchmark eval 已稳定
- base baseline 已固定
- SFT / DPO 已建立清晰起点
- 你有一个**独立于 benchmark test set** 的训练环境
- 你能定义可审计的 reward

不建议一开始就直接用官方 VitaBench evaluator 当 RL reward，原因如下：

- reward 太稀疏
- evaluator 成本高
- 多 trial 聚合口径不适合直接做 step-level reward
- 可能被 agent scaffold 细节放大噪声

此外，VitaBench 官方评测本身把 `user-llm`、`agent-llm`、`evaluator-llm` 解耦，这进一步说明：

- benchmark evaluator 更适合做最终评测
- 不适合直接无改造地作为训练 reward

因此，phase 3 若做 RL，建议 reward 分层：

- terminal reward
  - 最终任务成功 / 失败
- process reward
  - tool schema 正确性
  - 关键实体抽取正确性
  - 澄清行为是否及时
  - 计划长度与无效步惩罚
  - 约束覆盖率

本 requirement 的默认结论是：

- `SFT first`
- `DPO second`
- `GRPO / RL last`

---

## 7. 训练数据要求与泄漏约束

这是本实验最重要的部分之一。因为你要“在自己的数据集训练，追求在 VitaBench 涨点”，所以必须把**自有训练数据**与**benchmark test** 分开管理。

### 7.1 允许的数据来源

允许作为训练源的自有数据包括：

- 你自己的真实 agent 交互日志
- 你自己的相似业务任务数据
- 基于自有数据库 / 自有 schema 生成的 synthetic tasks
- 强 teacher model 生成的成功轨迹
- 人工标注或半自动筛选的 preference pairs
- 专门为多轮澄清 / 工具调用 / 长上下文保留而构造的训练样本

### 7.2 不允许直接作为训练源的内容

下列内容默认**不得直接进入训练集**：

- VitaBench 官方 `100` 个 cross-scenario test tasks
- VitaBench 官方 `300` 个 single-scenario test tasks
- 从 benchmark eval 跑出来的成功日志直接回灌训练
- benchmark task ids 的近似重写版
- 直接围绕 benchmark gold behavior 写死的模板

如果确实需要用 VitaBench 官方内容做调试，也只能用于：

- smoke 测试
- prompt 契约调试
- tool schema 验证

并且：

- 不能作为正式训练数据
- 不能基于这些样本宣称 benchmark 涨点

### 7.3 推荐的数据组织

本实验建议保持显式 split：

- `data/eval/`
  - 官方 benchmark 相关 manifest、snapshot、replay 文件
- `data/train/`
  - 自有训练数据、synthetic data、preference pairs、reward 构造中间件

`data/sources.yaml` 至少记录：

- `eval_sources`
- `train_sources`
- 官方 VitaBench repo / dataset 版本
- `vitabench-view` 参考来源
- 自有训练数据来源
- 合成数据生成规则
- train / eval 解耦规则
- 泄漏风险说明
- tool schema 版本
- prompt contract 版本

### 7.4 必须做的泄漏检查

至少要做以下检查：

- task id overlap
- 数据库实体 overlap
- 用户请求模板 overlap
- 任务目标模板 overlap
- prompt contract 是否直接编码 benchmark answer path
- 训练轨迹是否来自 benchmark eval log 回放

如果你的训练数据本身就是同业务域数据，尤其要警惕：

- benchmark 中出现的商家 / 商品 / 酒店 / 行程模式被近似复用
- 同一任务意图只换表述、但语义仍等价

### 7.5 数据形态建议

若 phase 1 走 SFT，推荐训练样本以 agent 轨迹形式保存，而不是普通问答对。每条样本最好可恢复以下信息：

- source_id
- domain_tags
- tool_schema_version
- system prompt 版本
- user / assistant / tool 多轮消息
- 成功 / 失败标签
- 轨迹质量标签
- 是否包含澄清回合

若 phase 2 做 preference tuning，推荐每条 pair 保留：

- prompt / initial state
- chosen trajectory
- rejected trajectory
- preference reason
- 是否同一任务不同采样得到

---

## 8. `train.py` 与实验目录要求

### 8.1 实验目录

本 requirement 对应的新实验目录固定为：

- `experiments/vitabench/`

该目录至少应包含：

- `pyproject.toml`
- `README.md`
- `AGENTS.md`
- `train.py`
- `autoresearch.sh`
- `autoresearch.md`
- `data/`

### 8.2 `train.py` 的职责

`train.py` 需要同时承接三类能力：

- local dry-run 校验
- official VitaBench eval-only 路径
- 后续训练入口

首期必须支持：

- `--eval-only`
- `--dry-run`
- `--eval-data`

建议早期就保留但不必一次做完的能力：

- `--base-model`
- `--language`
- `--num-trials`
- `--max-steps`
- `--max-concurrency`
- `--enable-think`
- `--evaluator-model`
- `--output-dir`

但 phase 1 不应把所有 `vita run` 参数都平铺到 CLI。更好的做法是：

- 由 `--eval-data` 指向本地 manifest
- manifest 里冻结 domain / task ids / evaluator / trial / think 等 contract
- `train.py` 只暴露少量高层入口参数

### 8.3 对官方 evaluator 的接入方式

本实验的 benchmark path 可以通过两种方式接入 VitaBench：

1. 直接调用官方 `vita run`
2. 本地封装官方 evaluator / replay 逻辑

无论采取哪种方式，都必须满足：

- 本仓库的 canonical 入口仍是 `uv run train.py --eval-only --eval-data <full_eval_path>`
- 评测结果可回溯到官方 VitaBench contract
- 保存原始 simulation 文件与日志
- 支持重新评估或至少支持 replay 分析

根据官方 README，首期至少要保留以下 artifact 能力：

- `data/simulations/` 下的 simulation 输出
- `data/logs/` 下的 JSONL event logs
- 在需要时支持 `--re-evaluate-file <simulation file>`
- 支持 `vita view`
- 支持 `vita log-view` 或等价的本地日志查看入口

这部分也是 `vitabench-view` 最有价值的地方：

- 它强化了运行便利性
- 它强化了日志观测能力
- 它没有改变 benchmark 的根定义

### 8.4 运行时与服务约束

由于 `Qwen/Qwen3.6-35B-A3B` 官方模型卡给出了 OpenAI-compatible 调用方式，本实验应优先遵守本仓库已有运行时风格：

- `.env` 使用 `MINT_BASE_URL` / `MINT_API_KEY`
- 新实验代码默认写 `mint` 术语
- 若必须兼容旧 `tinker` SDK surface，采用最窄桥接

如果后端实际自托管 `Qwen3.6-35B-A3B`，需要在实验文档中冻结：

- 推理框架：`vLLM` 或 `SGLang`
- tool-call parser
- context length
- 是否 text-only
- 是否 preserve thinking
- sampling 参数
- 是否让 `user-llm` 与 `agent-llm` 共用同一 endpoint
- evaluator 是否调用外部 judge model

### 8.5 dry-run 的最低要求

`--dry-run` 不要求真的调用 MinT，但至少要验证：

- eval manifest 可读
- train manifest 可读
- tool schema 可加载
- prompt contract 可渲染
- metric names 会按预期输出
- train / eval overlap 检查能跑

---

## 9. 指标与验收里程碑

### 9.1 主指标

本实验的主指标应以 VitaBench 官方口径为核心。由于官网 leaderboard 使用了 `Avg@4 / Pass@4 / Pass^4` 一类聚合指标，phase 1 需要先把**本地指标命名**与**官方聚合实现**对应起来。

在本地 `train.py` 中，推荐至少输出：

- `METRIC eval_cross_avg_at_4=...`
- `METRIC eval_cross_pass_at_4=...`
- `METRIC eval_cross_pass_pow4=...`

若 phase 1 还没完全接好 `@4` 聚合，也至少要输出单次运行指标：

- `METRIC eval_cross_success_rate=...`
- `METRIC eval_cross_success_count=...`
- `METRIC eval_cross_total_tasks=...`

并且清楚写明：

- 这是 single-trial 指标
- 还不是官方 leaderboard 风格聚合指标

### 9.2 辅助指标

推荐同时输出：

- `METRIC eval_delivery_success_rate=...`
- `METRIC eval_instore_success_rate=...`
- `METRIC eval_ota_success_rate=...`
- `METRIC eval_avg_steps=...`
- `METRIC eval_tool_error_rate=...`
- `METRIC eval_clarification_rate=...`

这些指标用于解释涨点来源，而不是替代主指标。

### 9.3 里程碑

建议按以下里程碑推进：

#### M0：benchmark 路径打通

满足以下条件：

- `experiments/vitabench/` 目录结构齐全
- `uv sync` 可成功
- `uv run train.py --dry-run --eval-data <smoke_eval_path>` 可跑
- 能输出至少一组 `METRIC ...`
- 能保存 simulation / log artifact

#### M1：本地 base baseline 冻结

满足以下条件：

- `Qwen/Qwen3.6-35B-A3B` 的 eval-only 路径跑通
- cross-scenario 主 benchmark 有一组固定基线
- prompt / tool / think / evaluator / trial contract 冻结
- README / AGENTS / data/sources.yaml 写清 benchmark 版本与运行方式

#### M2：第一条可报告的训练涨点

满足以下条件：

- 训练数据来源可审计
- train / eval 解耦已写清
- 在**相同 benchmark contract** 下，相比 M1 基线出现可复验的正向提升
- 能解释提升来自什么数据 / 路线，而不是偶然配置漂移

#### M3：稳定涨点

建议把“稳定涨点”的最低标准设成：

- cross-scenario 主指标相对 M1 有明确正向提升
- 至少两次复验方向一致
- 不出现单域灾难性回退
- 文档中能清楚回答“为什么涨”

若需要一个更强的阶段性目标，可以把它设为：

- cross-scenario 主指标取得 `+2` 绝对点以上提升

但这个数字是**建议里程碑**，不是当前 requirement 的硬门槛。

---

## 10. 参考方法与工程参考

本实验除了 benchmark 本身，还应明确参考哪些外部方法，但要区分它们的用途。

### 10.1 benchmark / evaluator 参考

- 官方 `VitaBench` repo
- `vitabench-view`

用途：

- benchmark contract
- evaluator / replay / log view 参考
- 任务组织与运行参数参考

### 10.2 同 backbone 模型部署参考

- `Qwen/Qwen3.6-35B-A3B` Hugging Face model card
- `Qwen3.6-35B-A3B` 官方 blog

用途：

- 服务部署
- tool-use 参数
- thinking / preserve thinking 选项
- 同模型公开结果锚点

### 10.3 训练与 agent 改进参考

如果后续要超越“仅用 prompt 调整”的阶段，值得关注以下工作：

- `ScaleEnv`
  - 用于参考如何通过更丰富的环境合成训练 generalist tool-use agent
- `AutoForge`
  - 用于参考如何自动合成 agent RL 环境
- `U-Fold`
  - 用于参考长上下文、多轮工具历史压缩与 intent-aware context folding

这些方法当前不应直接写死进 phase 1 需求，但值得作为 phase 2 / phase 3 的研究入口。

同时，若后续要研究“不是训练权重，而是改 agent scaffold 也能涨点”，优先值得跟踪的方向是：

- clarification policy
- dynamic context folding
- tool routing / retry policy
- plan decomposition
- long-horizon memory compaction

### 10.4 当前公开方法的项目化解读

把当前公开线放回你的项目目标里，最有价值的解读不是“谁分最高”，而是“哪些方向值得学”：

- `LongCat-Flash-Thinking`
  - 说明 thinking + 更强 agent 模板，确实可能把 VitaBench 做到接近 `30`
- `Qwen3.6-35B-A3B`
  - 说明中等规模开源 backbone 也能把 VitaBench 做到很强，但它当前公开数字与官方 leaderboard 不是同一口径
- `ScaleEnv / AutoForge`
  - 说明如果后续要做 RL 或 environment synthesis，重点不只是 reward，而是怎样构造足够丰富且不泄漏的训练环境
- `U-Fold`
  - 说明多轮 agent 任务里，上下文管理本身就是显著变量，不只是模型参数问题

因此，对本实验最实际的研究顺序应当是：

1. 先稳定 benchmark contract
2. 再判断当前瓶颈主要在模型参数，还是在 scaffold
3. 若瓶颈在知识 / 行为 imitation，先走 SFT / preference
4. 若瓶颈在长程多轮控制，再补 context / memory / retry / clarify 类 scaffold 研究

---

## 11. 当前 requirement 的明确建议

如果只考虑首期最稳妥、最有产出的路线，当前 requirement 的建议可以压缩成以下几条：

1. 先把官方 VitaBench cross-scenario `100` tasks 打通，冻结 benchmark contract。
2. 首个可执行基线只做 `Qwen/Qwen3.6-35B-A3B`，不要同时展开太多模型。
3. 训练上先走 `自有 agent trajectory -> SFT`，不要一开始就直接做 RL。
4. 若 SFT 后仍主要卡在行为稳定性，再进入 preference tuning。
5. 只有在拥有独立训练环境与可审计 dense reward 后，才进入 GRPO / RL。
6. 主汇报指标始终以官方 VitaBench cross-scenario 主线为准；单域指标只做诊断。
7. 任何涨点声明都必须基于同一 benchmark contract；不能把 evaluator、trial、prompt、tool 配置漂移混成训练效果。
8. 训练涨点与 scaffold 涨点必须拆开记录，不要混成一条“综合优化”结论。

---

## 12. Sources

1. VitaBench official repo  
   `https://github.com/meituan-longcat/vitabench`
2. VitaBench official website and leaderboard summary  
   `https://vitabench.github.io/`
3. VitaBench paper  
   `https://arxiv.org/abs/2509.26490`
4. `vitabench-view` reference repo  
   `https://github.com/Ori-Replication/vitabench-view`
5. `Qwen/Qwen3.6-35B-A3B` model card  
   `https://huggingface.co/Qwen/Qwen3.6-35B-A3B`
6. Qwen official blog for `Qwen3.6-35B-A3B`  
   `https://qwen.ai/blog?id=qwen3.6-35b-a3b`
7. ScaleEnv  
   `https://arxiv.org/abs/2602.06820`
8. AutoForge  
   `https://arxiv.org/abs/2512.22857`
9. U-Fold  
   `https://arxiv.org/abs/2601.18285`
