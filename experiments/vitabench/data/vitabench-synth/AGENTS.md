# AGENTS.md — VitaBench Synth

Agent-facing contract for this workspace. Human-facing overview is in `README.md`.
Per-domain deep detail lives in `docs/` (see pointers below); keep this file to the cross-cutting contract.

## What this workspace does

生成 VitaBench 合成任务 → teacher eval → 提取 reward=1 SFT 轨迹。统一多域管线（delivery / instore / ota 共享 `core/` runtime，CLI 按 `--domain` 直接分发到各域 `run_*_synthesis`）。delivery 目标 **200 条 reward=1 teacher 轨迹**，按操作骨架配比对齐 benchmark 真实分布。

## Workspace structure

```
configs/                 配置（recipe_*.json、teacher_models.yaml、teacher_agent_prompt[_<domain>].txt）
vitabench_synth/         核心包：通用 runtime 在 core/，各域实现在 domains/<domain>/（synthesis/ + quality/）
  cli/run_synth.py         统一合成 CLI（--domain delivery|instore|ota）
scripts/
  run_recipe_pipeline.sh   统一多域端到端编排（DOMAIN= 切域）：生成 → feasibility gate →（可选）teacher eval
  domain_conf/             per-domain config（recipe 解析 / gen 参数 / feasibility）
  eval_sft_checkpoint.sh   在官方 task 集上评测训练出的 SFT/served checkpoint（下游，不属生成管线）
  smoke_e2e_<domain>.sh    单 sub_type 全链路冒烟自检
build_sft_from_eval.py   建 SFT：从各版本 eval_runs 直接构建（多输入自动聚合）
user_profiles/           用户画像模块（make_user_profile 官方加权采样）
data/                    所有数据（gitignored），版本目录 v<N>_<desc>/
docs/                    设计文档 + changelog + 版本管理
```

### data/<VERSION>/ 子结构

```
synth_tasks/   生成的原始 task（legacy v1–v4 用 generated/）
eval_input/    feasibility gate 后的可评测子集 feasible_tasks.json
eval_runs/     teacher eval 结果 teacher_<VERSION>_<ts>.json (+ logs/)
reward_1/      本版本 reward==1 提取
```
`sft_outputs/` 与 `eval_runs/<RUN_NAME>/`（checkpoint 评测）挂在 `data/` 根，不挂在 version 下。

数据量级逐层收窄：recipe `_total` →（生成失败/world-grounding 丢弃）→ `synth_tasks/` →（feasibility gate）→ `eval_input/`。teacher eval 跑的是 feasible 子集，不是 synth_tasks 全量。

## Hard rules

1. **不要修改 reference 代码**。`experiments/vitabench/reference/` 只读，脚本只经 `PYTHONPATH` 引用，不写入/删除。注入 task 跑 eval 后须 restore。
2. **data/ 和 generated/ 是 gitignored**，不要把大 JSON 加入 git。
3. **文件名全英文 snake_case**，版本目录用 `v<N>_<描述>`（如 `v1_early_295`）。
4. **脚本注释 Usage 必须和实际文件名一致**。
5. **代码统一在 `vitabench_synth/` 包内**：新 domain 逻辑放 `domains/<domain>/`，通用 runtime 放 `core/`。不要再用 `from delivery_synth ...`（旧包已删）。
6. **LLM 调用全程 hard-reject，不走 fallback**。`core.http_clients.LLMClient.complete_json` 在缺 key / 预算耗尽 / 重试后失败时直接 `raise`，无 `allow_fallback`/`fallback=` 参数。orchestrator 在 `except` 里吃异常、把该 task 计 skipped，绝不让 fallback 模板进数据集。要"宽容"只能"该 task 跳过"。
7. **世界锚定是硬性前提**：orchestrator 入口预检 `gaode.enabled`，缺 key fail-fast；底层 POI/地址采集无 key 抛错而非静默降级。

## SFT 数据约定

- **保留「犯错再纠正」轨迹**：reward==1 但中途调错工具、收到 `error=true`、自我纠正后仍满分的轨迹，**不是脏数据**——它们教模型从工具报错恢复，是 agentic SFT 想要的。`build_sft_from_eval.py` 按整条 `reward==1` 收录，已自然保留。判定口径：轨迹含纠错 = `messages` 里存在 `role==tool` 且 `error==true` 的回复（按轨迹计，不按单条消息计）。
- **健康占比**：delivery v5_skeleton 实测约 3%，官方 delivery 约 12%——这个量级健康。若明显偏高（>25%）说明 teacher 普遍挣扎或工具有坑，回查 teacher prompt / 工具 schema，**不要靠过滤掩盖**。
- **type/sub_type 元数据**：每条 SFT 记录带 `task_category`/`sub_type`，供按骨架统计/筛选，**不用回 `feasible_tasks.json` 反查**（历史反查易错，曾致 modify 计数 3 vs 15 矛盾）。这俩字段不是 vita `Task` schema 字段，注入 eval 时被 Pydantic 丢弃（eval JSON 里恒 None），`build_sft_from_eval.py` 从同批次 `<VERSION>/eval_input/feasible_tasks.json` 按 `task_id` 反查补回。映射源**只用 feasible_tasks.json**，找不到则置 `null` 优雅降级。这俩是纯旁路元数据，不进 `messages`/`tools`/`tool_choice`，对训练零影响。
- reward=1 判定：ALL NL assertions 满足 + ALL rubrics 满足；NL_ASSERTION=0.8 也是 reward=0。

## Generation pipeline

```
profile → enrich → blueprint → service_db → task_synthesizer → quality_gate → world_grounding → postprocess → feasibility_gate
```

- **Profile（三域共享）**：`make_user_profile()` 官方加权采样 → `enrich_profile()`（`domains/delivery/quality/profile.py`）经 Gaode + LLM 补齐家庭/工作地址+坐标+地理/消费画像；Gaode 不可用抛 `ProfileEnrichError`。enriched profile 是**权威事实**，task-synthesis LLM 不得 override 用户身份/家庭位置/天气城市。
- **World-grounding gate**（`domains/delivery/world_grounding.py`，postprocess 后/validation 前）：丢弃带伪造痕迹的 task（id 含 `fallback`、地址含 `合成路`/`示例路`、坐标落硬编码上海默认点 `121.4737,31.2304`、超中国 bbox 或距真实锚点 >60km），计入 manifest。

## Delivery 关键常量

```
delivery_minutes = 25.0 + distance_m × 0.006510   # 最小 25min，deadline 下限 26min
```
近距离 POI 保证：idx=0 ±0.002 (~200m)，idx=1 ±0.005 (~500m)。

### Delivery 操作分布（recipe_v5，对齐官方 100 条）

| 大类 | Benchmark | recipe_v5 | sub_type |
|---|---|---|---|
| single | 18% | 25% | single_standard, single_third_party |
| multi | 35% | 60% | same_address_multi_store（2或3单 weights=[73,27]）, multi_address_multi_store |
| cancel | 41% | 15% | cancel_reorder, cancel_reorder_multi(patched), simple_cancel |
| modify | 6% | 0%→patched | modify_reorder（修改旧单+新下单） |

`recipe_v5` 保持不改；用 `configs/recipe_v5_patched.json` 追加 `cancel_reorder_multi`(16条)+`modify_reorder`(8条) 后与 v5_skeleton 合并。三件套强制（single/multi 含配送地址+时间约束+商品内容）；正交隐含度注入（地址指代 80% / 语义时间 35% / 历史依赖 30% / 商家约束 30%）。骨架定义在 `domains/delivery/synthesis/blueprint.py`，分布细节见 `docs/benchmark-distribution-analysis.md`。

## Teacher eval

- 模型 GLM-5.1（via Novita），配置 `configs/teacher_models.yaml`。
- guided prompt `configs/teacher_agent_prompt[_<domain>].txt`：eval 时注入，SFT 提取时自动剥离；按操作骨架 + 正交维度组织，须与 `blueprint.py` 骨架体系同步。
- 结果写到 `data/<VERSION>/eval_runs/`。

## Multi-domain（instore / ota）

三域共享 `core/` runtime、enriched profile 管线、hard-reject 策略、并发隔离；各域差异在 sub_type 配比、phrasing 轴、feasibility 规则数。**深度细节见专门文档，不在此重复**：

- 架构分层 / ADR / 共存问题 → `docs/multi-domain-architecture.md`
- **instore**（9 sub_type，5 phrasing 轴，5 条 feasibility）→ `docs/instore-implementation-report.md`
- **ota**（10 sub_type，6 phrasing 轴，15 条 feasibility）→ `docs/ota-implementation-report.md`、修复进展 `docs/ota-fix-results-v3-v6.md`
- 已知问题 / 修复记录 → `docs/known_problems.md`
- 版本历史 → `docs/data_versioning.md`、`docs/changelog.md`

### 并发隔离（`--concurrency > 1`，三域一致）

每个 worker 必须自带隔离状态，绝不共享 run-level client：

- **per-task `LLMClient`**（`max_calls` 按 task 计，不是整 batch 共享）。共享会让 `max_calls` 成全 batch 上限、很快触顶后续 task 全失败。
- **per-worker `GaodeClient`**，独立 cache 文件 `gaode_cache_worker_<idx>.json`（无锁整文件重写，共用会丢条目/写坏）。
- **per-worker rng** `random.Random(config.seed + idx*10007)`。
- 串行路径（默认 `concurrency=1`）与并行共用单任务生成函数，逻辑一致。orchestrator selftest 断言并行确实按 task 新建 LLMClient + 每 worker 独立 cache。

### OTA 关键不变式

required_orders 是**唯一权威事实**，所有 rubric 的日期/座位/房型/数量/支付状态必须与之一致（prompt rule 12.7）；改签建模为 **cancel(旧单)+create(新单)** 配对而非单条 modify；`transport_quantity` feasibility **跳过 cancelled 旧单**（cancelled 是历史单人预订，1 张票合理，不参与本次出行人数校验，2026-06-08 修复）。

## Environment

`.env` 需要（模板见 repo 根 `.env.example`）：
- `NOVITA_API_KEY` — LLM（GLM-5.1 via Novita）
- `GAODE_WEB_SERVICE_API_KEY` — 高德单 key（地理编码+POI），或拆 `GAODE_GEOCODE_API_KEY` + `GAODE_SEARCH_API_KEY` 提高 QPS

## Common commands

```bash
# 端到端 smoke（单 sub_type 全链路）
SUB_TYPE=fresh_complex COUNT=4 SEED=42 bash scripts/smoke_e2e_instore.sh

# 完整 pipeline（DOMAIN= 切域；RUN_TEACHER_EVAL=1 顺带跑 teacher eval，贵）
DOMAIN=delivery RECIPE=configs/recipe_v5.json VERSION=v5_skeleton SEED=20260530 CONCURRENCY=8 bash scripts/run_recipe_pipeline.sh
RUN_TEACHER_EVAL=1 DOMAIN=ota RECIPE=configs/recipe_ota_v1.json VERSION=ota_v1 bash scripts/run_recipe_pipeline.sh

# 跳过生成，只在已有 feasible_tasks.json 上跑 teacher eval
DOMAIN=ota SKIP_GENERATION=1 VERSION=ota_v1_full bash scripts/run_recipe_pipeline.sh

# 单 sub_type 调试（不过闸门）
uv run python -m vitabench_synth.cli.run_synth --domain delivery --count 2 --task-category single --sub-type single_standard

# 构建 SFT 训练数据（多输入自动聚合 reward==1；no-reasoning 加 --strip-reasoning）
python build_sft_from_eval.py --inputs data/v5_skeleton/eval_runs/*.json \
  --output-sft-with-tools data/sft_outputs/delivery_synth.with_system_tools.jsonl \
  --sft-source-label delivery_synth_v5 --language chinese
```
