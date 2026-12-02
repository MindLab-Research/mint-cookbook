# VitaBench Delivery Synth

Standalone workspace for delivery-domain synthetic task generation, teacher eval, and SFT data production for VitaBench.

## Pipeline

```
user_profiles/       profile generation (user demographics, preferences)
       |
vitabench_synth/domains/delivery/   core synthesis pipeline:
  synthesis/context.py         profile -> delivery context (time, location, constraints)
  synthesis/blueprint.py       context -> blueprint (skeleton, sub-type, operations, injections)
  synthesis/service_db.py      blueprint -> service_db (stores, products, attributes)
  synthesis/task.py            blueprint + service_db -> task (LLM-grounded task assembly)
  quality/task_review.py       task -> reviewed task (LLM repair pass)
  synthesis/postprocess.py     task -> postprocessed task (cleanup, normalization)
  quality/checks.py            task -> schema validation + world-grounding filtering
  quality/feasibility.py       task -> pass/fail (time, price, attribute, rubric checks)
  pipeline.py                  parallel generation with checkpointing + emergency flush
  orchestrator.py              end-to-end orchestration
       |
scripts/             end-to-end generation + feasibility gate + teacher eval, and downstream checkpoint eval
```

## Directory layout

```
configs/                         configuration files
  recipe_v1.json .. recipe_v5.json generation recipes (counts per sub-type; v5 = operation-skeleton mix)
  teacher_models.yaml              LLM model config for teacher eval
  teacher_agent_prompt.txt         teacher agent guided prompt
vitabench_synth/                       primary Python package: domain-neutral runtime in `core/`, delivery implementation in `domains/delivery/`
  cli/run_synth.py                  unified CLI module (`--domain delivery|ota|instore`)
  domains/delivery/synthesis/       blueprint/context/service_db/task/postprocess layers
  domains/delivery/quality/         validation, world-grounding, feasibility, task review
  domains/delivery/pipeline.py      parallel generation pipeline
scripts/                         all shell scripts
  run_recipe_pipeline.sh           unified pipeline: DOMAIN=delivery|instore|ota
  domain_conf/                     per-domain config (recipe parsing, gen args, feasibility)
    delivery.conf
    instore.conf
    ota.conf
  eval_sft_checkpoint.sh           eval a served/SFT checkpoint on official task sets
  smoke_e2e_delivery.sh            single-task end-to-end smoke check (delivery)
user_profiles/                   user profile generation module
docs/                            data recipe, versioning docs, changelog
data/                            all versioned data (gitignored)
  v1_early_295/                    early synthesis (295 tasks, 124 reward=1)
  v2_recipe_350/                   recipe-based A-F generation (350 tasks, 37 reward=1)
  v3_gap_252/                      gap-fill (252 tasks, 53 reward=1)
  v4_weak_fill/                    weak sub-type targeted fill (completed)
  v5_skeleton/                     operation-skeleton recipe_v5 (200 tasks, 159 feasible, 59 reward=1)
  sft_outputs/                     extracted SFT JSONL (directly from version eval_runs)
vitabench_synth/cli/run_synth.py  unified CLI module (`--domain delivery|ota|instore`)
```

## Quick start

所有域使用统一入口 `scripts/run_recipe_pipeline.sh`，通过 `DOMAIN=` 切换域。

### 完整 pipeline（生成 + feasibility + teacher eval）

```bash
# delivery: 生成 200 条 + feasibility 过滤（不跑 teacher eval）
DOMAIN=delivery RECIPE=configs/recipe_v5.json VERSION=v5_skeleton \
  bash scripts/run_recipe_pipeline.sh

# instore: 生成 + feasibility + teacher eval
DOMAIN=instore RECIPE=configs/recipe_instore_v1.json VERSION=instore_v1 \
  RUN_TEACHER_EVAL=1 bash scripts/run_recipe_pipeline.sh

# ota: 生成 + feasibility + teacher eval
DOMAIN=ota RECIPE=configs/recipe_ota_v1.json VERSION=ota_v2_fix_addr \
  RUN_TEACHER_EVAL=1 bash scripts/run_recipe_pipeline.sh
```

### 跳过生成，只跑 teacher eval（复用已有 feasible_tasks.json）

```bash
DOMAIN=ota SKIP_GENERATION=1 VERSION=ota_v1_full_20260605_015404 \
  bash scripts/run_recipe_pipeline.sh
```

`SKIP_GENERATION=1` 会自动启用 `RUN_TEACHER_EVAL=1`，直接在已有的
`data/<VERSION>/eval_input/feasible_tasks.json` 上跑 teacher eval。

### 单个 sub_type 调试（不走 pipeline）

```bash
# delivery
uv run python -m vitabench_synth.cli.run_synth \
  --domain delivery --count 5 --task-category single --sub-type single_standard

# instore
uv run python -m vitabench_synth.cli.run_synth \
  --domain instore --sub-type fresh_complex --count 4 --seed 42 --env-path .env

# ota
uv run python -m vitabench_synth.cli.run_synth \
  --domain ota --sub-type fresh_standard --count 4 --seed 42 \
  --env-path .env --gaode-cache-path data/.gaode_cache_ota.json
```

### 构建 SFT 训练数据

```bash
python build_sft_from_eval.py \
  --inputs data/v5_skeleton/eval_runs/*.json \
  --output-sft-with-tools data/sft_outputs/delivery_synth_all.with_system_tools.jsonl \
  --sft-source-label delivery_synth_v5 \
  --language chinese
```

> no-reasoning 数据加 `--strip-reasoning`（剥离每条 assistant 的 `reasoning_content`，
> `has_assistant_reasoning` 记为 false）。

## Pipeline 环境变量

| 变量 | 说明 | 默认值 |
|------|------|--------|
| `DOMAIN` | 必须，`delivery` / `instore` / `ota` | — |
| `RECIPE` | recipe JSON 路径（`SKIP_GENERATION` 时可省略） | — |
| `VERSION` | 输出版本名，决定 `data/<VERSION>/` 路径 | — |
| `SEED` | 随机种子 | `42` |
| `CONCURRENCY` | 生成并发数 | `8` |
| `RUN_TEACHER_EVAL` | 是否跑 teacher eval | `0` |
| `SKIP_GENERATION` | 跳过生成直接跑 teacher eval | `0` |
| `TEACHER_CONCURRENCY` | teacher eval 并发数 | `8` |
| `STORES_PER_TASK` | delivery 专用：每任务商店数 | `6` |
| `LLM_MAX_CALLS` | delivery 专用：每任务最大 LLM 调用数 | `30` |

## Pipeline 输出结构

```
data/<VERSION>/
├── raw/                         # Step 1: 按 sub_type 分批生成的原始结果
│   └── <category>_<sub_type>/
├── all_tasks.json               # Step 1: 合并 + 重编号后的全部任务
├── feasibility_report.json      # Step 1: feasibility 检查报告
├── eval_input/
│   └── feasible_tasks.json      # Step 1: 通过 feasibility 的任务子集
└── eval_runs/                   # Step 2: teacher eval 结果
    ├── teacher_<VERSION>_<STAMP>.json
    └── logs/
```

## Data versioning

All data lives under `data/` (gitignored). Each dataset version is a self-contained directory:

- `v1_early_295` — early synthesis 295 tasks, 124 reward=1
- `v2_recipe_350` — recipe-based A-F generation 350 tasks, 37 reward=1
- `v3_gap_252` — gap-fill 252 tasks, 53 reward=1
- `v4_weak_fill` — weak sub-type targeted fill (completed)
- `v5_skeleton` — operation-skeleton recipe_v5, 200 tasks, 159 feasible, 59 reward=1

Each version contains the synth-task set, `eval_input/`, `eval_runs/`, and `reward_1/` subdirectories. The synth-task dir is named `synth_tasks/` from `v5_skeleton` onward (legacy `v1`–`v4` use `generated/`).

SFT training data is built directly from the per-version `eval_runs/` via
`build_sft_from_eval.py` (which accepts multiple result files and aggregates
their reward==1 trajectories). There is no separate cross-version pool; the
builder's multi-input aggregation makes one unnecessary, and routing through a
raw simulation pool previously caused schema drift (uncleaned `raw_data`,
dropped top-level reasoning). Outputs land in `sft_outputs/`.

See `docs/data_versioning.md` for full details.

## Status

`delivery` is the primary fully validated domain. `instore` and `ota` are fully
integrated alongside it and share the `core/` runtime; each is invoked via
`--domain instore` / `--domain ota` (the CLI dispatches by domain directly).

- **delivery**: Gaode 重型 POI (8km radius multi-keyword) + 外卖配送 schema
- **instore**: 共享 enriched profile (make_user_profile + enrich_profile) + Gaode 真实 POI (围绕用户家庭坐标 8km 锚定) + 到店服务 schema (到综/到餐)
- **ota**: Gaode 真实 POI 锚定 (酒店/景点/机场/高铁站) + 完整 vita Task schema，可注入 reference `ota_synth` domain 跑 teacher eval

New domains should align to the current delivery layering:

- `orchestrator.py`
- `pipeline.py`
- `synthesis/*`
- `quality/*`

Older plan terms such as `task_blueprint.py`, `task_synthesizer.py`, and `feasibility_gate.py` are historical and should not be used as the implementation target for new domains.

## Instore quick start

`instore` synthesises in-store service tasks (到综 / 到餐 with reservation +
package purchase). User profiles come from the shared enriched pipeline
(`make_user_profile` weighted sampling → `enrich_profile` for real Gaode
home/work POIs + coordinates + geo/spending profile, same as delivery/ota).
Shops are anchored on the user's real home coordinates (real Gaode POIs:
shop_name + address + lng/lat) with LLM-generated product catalogs — same shop
world as the reference benchmark. The enriched profile is authoritative: the
task-synthesis LLM does not override user identity / home location / weather
city, so the user, their home, and the shops always share one city.

```bash
# Single sub_type live smoke (real Novita LLM)
SUB_TYPE=fresh_complex COUNT=4 SEED=42 bash scripts/smoke_e2e_instore.sh

# Direct CLI invocation
uv run python -m vitabench_synth.cli.run_synth \
  --domain instore --sub-type fresh_complex --count 4 --seed 42 --env-path .env

# Recipe 200 pipeline (teacher eval optional via RUN_TEACHER_EVAL=1)
DOMAIN=instore RECIPE=configs/recipe_instore_v1.json VERSION=instore_v1 SEED=42 \
  bash scripts/run_recipe_pipeline.sh
```

9 sub_types covering 4 skeletons (`fresh_all_paid` / `fresh_with_history` /
`cancel_then_create` / `create_no_pay`) and 4 phrasing axes targeting GLM5.1
base failure modes (买券+预约双账本, 修改预约保留人数, 时间推理无 buffer,
人数容量账本). See `AGENTS.md` → "Instore workspace" and
`docs/instore-implementation-report.md` for the full contract and validation results.

## Task categories (operation skeletons, recipe_v5)

`recipe_v5` replaces the legacy A–F single-ability taxonomy with operation
skeletons whose mix is aligned to the benchmark distribution. The `modify`
shape was removed (the benchmark has no standalone modify skeleton — the 6%
of tasks that involve post-order modification are all modify+multi or
modify+cancel composites; note-on-create is covered via the `note` field in
`create_delivery_order`).

| Skeleton | Share | Sub-types |
|----------|-------|-----------|
| single | 25% | single_standard, single_third_party |
| multi | 60% | same_address_multi_store (48% of total), multi_address_multi_store (12%) |
| cancel | 15% | simple_cancel, cancel_reorder, cancel_reorder_time |

`recipe_v5` is kept stable for compatibility with existing `v5_skeleton` data.
Use `recipe_v5_patched.json` only as a supplementary recipe to add missing
benchmark shapes (`cancel_reorder_multi`, and extra
`cancel_reorder_time`) before merging with existing v5 teacher-eval data.

Every single/multi task enforces the three-piece constraint pack (address +
time + product). Implicitness and store constraints are injected orthogonally
per task at benchmark-aligned rates (address-reference 80%, semantic-time 35%,
history-dependency 30%, store-constraint 30%); existing-orders cover cancel
100% and multi 30%. See `AGENTS.md` → "Task categories" for the full contract.

## Prerequisites

World anchoring requires Gaode (AMap) Web Service keys. Copy the repo-root
`.env.example` to a local `.env` and set `NOVITA_API_KEY` plus either
`GAODE_WEB_SERVICE_API_KEY` or the split `GAODE_GEOCODE_API_KEY` +
`GAODE_SEARCH_API_KEY`. Generation fails fast without a Gaode key — it never
falls back to a fabricated store world.
