# VitaBench Delivery Synth 数据合成系统报告

## 一、项目背景

本项目（`vitabench-delivery-synth`）是对 `reference/vitabench-synth-data` 中 delivery 域数据合成管线的**专项重写与增强**。目标是生成高质量、物理自洽、难度可控的外卖场景 SFT 训练数据，用于提升 agent 在 VitaBench delivery 域的表现。

---

## 二、Reference 系统已有能力（基线）

Reference（`reference/vitabench-synth-data/vita_synth/`）是一个完整的多领域数据合成系统，已经建立了相当成熟的生成管线。以下详细说明它已经做到的事情。

### 2.1 LangGraph 状态机编排

Reference 使用 LangGraph StateGraph 构建了一个 17 节点的 DAG 流程：

```
prepare_runtime → mine_schema_patterns → make_base_profiles → review_profiles
    → enrich_profiles → [parallel/sequential] → validate_tasks
    → load_reference_tasks → assemble_bundle → export_graph → write_outputs
```

核心设计：
- **状态传递**：通过 `SynthState` TypedDict 在节点间传递所有中间产物（profiles、tasks、traces、errors）
- **条件路由**：`route_generation_mode` 根据 concurrency 决定并行/顺序；`route_domain` 根据 domain 分发到不同子流程
- **可视化**：自动导出 Mermaid 流程图和 PNG，便于理解和调试
- **SIGUSR1 紧急 dump**：长时间并行生成时可发信号写出已完成的部分结果，防止中断丢失

### 2.2 多领域支持

Reference 支持三个领域的数据合成：

**Delivery（外卖）**— 已完整实现：
- 5 种任务形态：`single_create`（53%）、`multi_create`（18%）、`cancel_then_create`（14%）、`third_party_create`（12%）、`modify_existing`（3%）
- 完整的 blueprint → service_db → task → review 子流程

**Instore（到店消费）**— 已完整实现：
- 6 大场景：运动健身（羽毛球/游泳/瑜伽/台球/射箭）、养生按摩（足浴/全身按摩/SPA/汗蒸）、丽人美容（美甲/美发/美容/美睫）、休闲娱乐（KTV/密室/剧本杀/桌游/棋牌）、宠物服务（洗护/美容/猫咖/寄养）、手工 DIY（烘焙/陶艺/Tufting/蛋糕）
- 每个场景有预设的商品模板（名称、价格、标签）
- 10 个锚点城市（上海/北京/广州/深圳/杭州/成都/南京/武汉/长沙/厦门）

**OTA（酒旅）**— 已完整实现：
- 8 组短途城市对（上海↔杭州、北京↔西安、广州↔阳江等）+ 8 组长途城市对（哈尔滨↔大理、北京↔张家界等）
- 26 个城市坐标库
- 住宿偏好、交通偏好、景点兴趣、预订紧迫度等维度的随机组合
- 酒店额外需求（含早餐/可寄存行李/停车方便/隔音好等）

### 2.3 用户画像生成与质量门控

**画像生成（`generate_user_profiles.py`）**：
- 基于 `user_profile_expand.json` 的字段选项和概率表
- 覆盖维度：职业、性别、年龄段、常住地、家庭情况、饮食禁忌、性格、消费画像等

**画像质量门控（`profile_quality_gate.py`）**：
- LLM 审核每个画像的合理性
- 三种决策：`pass`（通过）、`repair`（修复）、`reject`（拒绝并重采样）
- 最多重试 `max_attempts` 次，超限后做规则化修复兜底
- 确保画像字段值在合法选项范围内

**画像丰富（`profile_enricher.py`）**：
- 根据职业匹配工作地点关键词（医生→医院、工程师→软件园、教师→学校等）
- 调用高德 API 获取真实地理坐标（家庭地址、工作地址）
- LLM 辅助选择最合理的锚点位置
- 不同领域有不同的丰富策略：delivery 用高德+LLM，OTA 附加旅行画像，instore 附加到店画像

### 2.4 外卖场景设计（`delivery_context.py`）

**7 种生活场景类型**（按概率采样）：
- `workday_lunch_at_work`（32%）— 工作日午餐，送到公司
- `overtime_dinner_at_work`（16%）— 加班晚餐，送到公司
- `home_family_dinner`（14-20%）— 家庭晚餐，有娃家庭权重更高
- `home_personal_dinner`（13%）— 个人晚餐，送到家
- `weekend_home_meal`（11%）— 周末在家
- `breakfast_at_home`（3-5%）— 早餐
- `late_snack_at_home`（4%）— 夜宵

**场景一致性保障**：
- 工作场景自动过滤孩子/伴侣参与者
- 家庭场景才允许孩子出现（且需画像确实"有娃"）
- 配送地址与场景锚点（work/home）强绑定
- 时间窗口与场景类型匹配（午餐 10-12 点、夜宵 21-22 点等）
- LLM 设计场景时有 `style_reference` 示例引导

### 2.5 任务蓝图设计（`task_blueprint.py`）

**5 种任务形态**：
- `single_create`：单次下单（最常见）
- `multi_create`：多次下单（给自己+给别人）
- `cancel_then_create`：取消旧单后重新下单
- `third_party_create`：帮别人点到第三方地址
- `modify_existing`：修改已有订单

**5 种地址锚点**：`home`、`work`、`third_party_place`、`third_party_home`、`hotel`

**蓝图规范化**：
- 强制 shape 约束：`single_create` 只允许 1 个 `create_order`
- 操作类型过滤：非 cancel/modify shape 不允许出现取消/修改操作
- 地址 ID 一致性：operation 引用的 address_id 必须在 address_targets 中存在
- 产品数量限制：每个 operation 最多 3 个商品
- deadline 范围：20-360 分钟

**地址解析（`_resolve_blueprint_addresses`）**：
- 调用高德 geocode API 将地址文本转为经纬度
- 第三方地址通过高德 POI 搜索获取真实坐标

### 2.6 商家数据库合成（`service_db_synthesizer.py`）

- 根据场景中心点调用高德 POI 搜索获取真实餐饮商家
- LLM 基于真实 POI 信息生成商品目录（名称、价格、标签、属性）
- 支持多地址蓝图：为每个 address_target 分别搜索附近商家
- 商品设计考虑场景：工作午餐→快速正餐，家庭晚餐→多人份/孩子不辣
- 保留干扰项：不是所有商品都满足用户约束

### 2.7 任务合成（`task_synthesizer.py`）

**两阶段 LLM 生成**：
1. `_build_vague_intent`：生成模糊化用户需求（像真实用户临时提出的请求）
2. `_select_goal_with_full_catalog`：基于全部候选商品选择最合理的目标

**多操作任务**：
- `_build_initial_orders_from_blueprint`：为 cancel/modify 操作构建已有订单
- `_select_operations_with_catalog`：为每个 operation 选择目标商家和商品
- `_orders_from_operation_plan`：生成 expected_orders 列表

**输出结构**（对齐 VitaBench 原版格式）：
- `environment`：时间、天气、位置、历史行为、商家数据库
- `user_scenario`：用户画像
- `user_goal`：模糊意图 + 明确意图
- `instructions`：第二人称自然语言指令
- `evaluation_criteria`：expected_states + rubrics

### 2.8 任务质量门控（`task_quality_gate.py`）

LLM 审核生成的任务：
- 检查场景与配送地址/时间是否一致
- 检查工作场景是否错误引入孩子/伴侣
- 检查 instructions 是否像真实用户口吻（而非规则清单）
- 检查 expected order、rubrics、instructions 是否指向同一个可下单答案
- 检查是否机械复述用户画像或过度表演职业/性格
- 支持 `repair` 决策：修复 instructions、user_goal、rubrics

### 2.9 后处理与校验

**`delivery_task_postprocess.py`**：
- 归一化 `product.attributes`：dict → list[str]（VitaBench 要求 str | list）
- 归一化 `store.tags` 和 `product.tags`：确保为 list[str]
- 可选的 DeliveryDB model_validate 校验

**`validator.py`**：
- 基础 schema 校验（必需字段存在性）

### 2.10 Schema 挖掘（`schema_miner.py`）

从 VitaBench 原版数据中挖掘模式：
- 统计 history 各 section 出现频率
- 统计 store/product 数量分布
- 统计 rubric 数量和 instruction 长度分布
- 收集常见 store_tags 和 product_tags
- 用于指导合成数据的结构对齐

### 2.11 外部服务集成

**高德 API（`gaode_client.py`）**：
- Geocode API：地址文本 → 经纬度
- Around Search API：中心点 + 关键词 → 附近 POI 列表
- 支持双 key 配置（geocode_key + search_key）
- 本地 JSON 缓存，避免重复请求

**LLM Client（`llm_client.py`）**：
- 统一的 `complete_json` 接口（system_prompt + user_payload → JSON）
- 调用预算控制（max_calls）
- 超时控制（timeout_sec）
- 指数退避重试（max_retries + retry_backoff_sec）
- 完整的 trace 记录（每次调用的输入输出）

### 2.12 辅助产物

- **Review UI**：HTML 可视化界面，用于人工审查合成数据
- **Reference tasks 加载**：自动加载 VitaBench 原版数据作为对比参考
- **Task index**：按 domain/source 分类的任务索引，支持快速浏览
- **文档**：8 篇中文文档覆盖 pipeline 说明、GLM5.1 观察、bad case 审计、prompt 策略等

---

## 三、Reference 的不足之处

尽管 Reference 系统已经相当完整，但在 delivery 域的数据质量上存在以下问题：

| 问题 | 具体表现 | 影响 |
|------|---------|------|
| 属性泄露整个菜单 | `_attributes_text(list)` 用 `",".join(...)` 拼接 | expected_order 中 attributes 可能是 `"不辣,微辣,中辣,特辣"`，评测无法判定对错 |
| 时间物理不可行 | 无配送时间估算和验证 | 可能生成 deadline 30 分钟但最近商家配送要 40 分钟的不可能任务 |
| rubric 可能泄露店名 | LLM prompt 无禁止约束 | rubric 直接写"应选择 XX 奶茶店"，变成答案泄露 |
| rubric 与 instructions 矛盾 | 无一致性检查 | instructions 说"少冰"但 rubric 要求"去冰" |
| rubric 与用户禁忌冲突 | 无冲突检测 | 用户"忌辣"但 rubric 写"中辣" |
| 价格 rubric 偏差 | 无价格校验 | rubric 写"总价 50 元"但实际商品 15 元 |
| modify 操作粗糙 | 不区分修改目标 | 改备注和改商品走同一逻辑，rubric 无针对性 |
| 难度不可控 | 5 种 shape 按固定权重随机 | 无法精确控制各类型数据配比 |
| 无生成后质量检查 | 直接输出 | 不可能任务和自相矛盾的任务混在数据中 |
| rubric 数量不稳定 | 无分类指导和数量约束 | 可能只有 2-3 条泛泛的 rubric，区分度不够 |

---

## 四、本项目的架构改进

| 维度 | Reference (`vita_synth/`) | Delivery-Synth (`delivery_synth/`) |
|------|--------------------------|-------------------------------------|
| 编排方式 | LangGraph StateGraph（显式 DAG） | 过程式 orchestrator（线性调用） |
| 领域范围 | 多领域（delivery / instore / ota） | 仅 delivery（专项深耕） |
| 依赖 | 需要 `langgraph` 包 | 无额外框架依赖 |
| 并行模式 | LangGraph 节点内 ThreadPool | 独立 `pipeline.py` 模块 |
| 配置方式 | 代码内硬编码路径 | CLI 参数 + recipe JSON 配置文件 |
| 质量保障 | schema 校验 + task quality gate | feasibility gate + postprocess 修复 + 分类 rubric 控制 |
| 难度控制 | 5 种 shape 固定权重 | 6 类 × 22 子类型 × recipe 配方 |

---

## 三、核心新增能力

### 3.1 六大任务类别体系（A-F）

Reference 只有一个 `blueprint_shape` 维度（5 种 shape 按固定权重随机）。本项目建立了**二级分类体系**，每个类别有明确的考察目标、rubric 要求和子类型：

#### A 类：时间优先推荐（考察时间推理能力）

| 子类型 | 难度 | 说明 |
|--------|------|------|
| `simple_time` | 简单 | 明确时间点："X 点前送到""半小时内" |
| `semantic_time` | 中等 | 语义时间推理："午休前吃上""课前必须到" |
| `infeasible_reselect` | 较难 | 时间窗口偏紧（26-30 分钟），近距离商家刚好能送到，远距离来不及 |
| `multi_order_time` | 难 | 多订单各有独立时间窗口（午餐 12 点前 + 下午茶 3 点前） |

- rubric 数量：4-6 条
- 必含 rubric 类别：时间约束、配送地址

#### B 类：属性优先于备注（考察规格选择和数量判断）

| 子类型 | 难度 | 说明 |
|--------|------|------|
| `spice_temp_sweet` | 简单 | 明确规格偏好："不辣的""去冰""少糖" |
| `implicit_quantity` | 中等 | 通过人数暗示数量："和闺蜜一起喝" → quantity=2 |
| `dietary_exclusion` | 中等 | 忌口/过敏排除："乳糖不耐受""海鲜过敏" |
| `base_size_cup` | 简单 | 主食/杯型/大小："要粿条不要面""大杯" |

- rubric 数量：6-9 条
- 必含 rubric 类别：产品规格、商品内容
- 特殊要求：service_db 中必须有不同规格商品作为干扰项

#### C 类：多订单逐单建账（考察多单管理能力）

| 子类型 | 难度 | 说明 |
|--------|------|------|
| `dual_diff_store` | 中等 | 两个订单来自不同商家（正餐 + 饮品分别下单） |
| `dual_same_store` | 较难 | 同一商家两个订单但不同规格（自己不辣 + 同事中辣） |
| `triple_plus` | 难 | 3 个及以上订单 |
| `multi_person_isolation` | 难 | 多人有不同忌口/偏好，约束必须独立不串 |

- rubric 数量：7-11 条
- 必含 rubric 类别：配送地址、商品内容、数量

#### D 类：取消与重下单（考察取消流程）

| 子类型 | 难度 | 说明 |
|--------|------|------|
| `simple_cancel` | 简单 | 只取消旧单，不重新下单 |
| `cancel_reorder` | 中等 | 取消旧单后重新点不同商品 |
| `cancel_reorder_time` | 较难 | 取消 + 重下且有时间约束（"旧的面会坨了，换一个能在 X 前送到的"） |

- rubric 数量：5-9 条
- 必含 rubric 类别：取消/修改

#### E 类：修改已有订单（考察修改流程）

| 子类型 | 难度 | 说明 |
|--------|------|------|
| `modify_note` | 简单 | 修改订单备注（"把不放香菜改成不放葱"） |
| `modify_product` | 中等 | 换一个商品（需取消原单 + 重下） |
| `modify_quantity` | 中等 | 加减数量（"再加一份""减到 2 份"） |
| `modify_address` | 中等 | 改地址（"地址填错了，改到 X"） |
| `modify_attribute` | 中等 | 改规格（"口味选错了，改成微辣"） |

- rubric 数量：5-8 条
- 必含 rubric 类别：取消/修改
- 特殊逻辑：改备注走 `modify_delivery_order`；改商品/数量/地址/属性走取消+重下

#### F 类：第三方地址配送（考察非自有地址处理）

| 子类型 | 难度 | 说明 |
|--------|------|------|
| `friend_home` | 简单 | 帮朋友/闺蜜点到他们家地址 |
| `hotel` | 中等 | 出差/旅游送到酒店 |
| `client_colleague` | 中等 | 商务场景送到客户/同事处 |
| `other_location` | 较难 | 送到医院/学校/4S 店等特殊地点 |

- rubric 数量：6-10 条
- 必含 rubric 类别：配送地址

---

### 3.2 难度分级总结

| 难度等级 | 对应子类型 | 特征 |
|----------|-----------|------|
| **简单** | A.simple_time, B.spice_temp_sweet, B.base_size_cup, D.simple_cancel, E.modify_note, F.friend_home | 单一明确约束，单操作，无干扰 |
| **中等** | A.semantic_time, B.implicit_quantity, B.dietary_exclusion, C.dual_diff_store, D.cancel_reorder, E.modify_product/quantity/address/attribute, F.hotel/client_colleague | 需要推理或多步操作，有干扰项 |
| **较难** | A.infeasible_reselect, C.dual_same_store, D.cancel_reorder_time, F.other_location | 约束冲突需要权衡，时间窗口紧 |
| **难** | A.multi_order_time, C.triple_plus, C.multi_person_isolation | 多订单独立约束，组合爆炸 |

---

### 3.3 时间可达性全链路保护

Reference 的核心缺陷：生成的 task 可能物理上不可能完成（deadline 30 分钟但最近商家配送要 40 分钟）。

本项目新增的保护机制：

```
配送时间估算公式：delivery_minutes = 25.0 + distance_m × 0.006510
```

| 保护点 | 函数 | 作用 |
|--------|------|------|
| 单任务 deadline | `_ensure_delivery_time_reaches_some_store` | 自动延长 deadline 到可达 |
| 多操作 deadline | `_ensure_blueprint_deadlines_reach_stores` | 逐 operation 修正 |
| 目标商家选择 | `_reachable_stores_for_deadline` | 只从可达商家中选 |
| 多操作商家选择 | `_stores_reachable_for_blueprint` | 按 operation 过滤 |
| Fallback 商家 | `_best_reachable_store_for_operation` | 兜底也优先可达 |
| LLM 信息暴露 | `_catalog_for_llm` 含 `delivery_minutes` | LLM 设计 rubric 有物理依据 |

---

### 3.4 Feasibility Gate（可行性检查）

生成后对每条 task 执行 11 项自动检查：

| 检查项 | 类型 | 说明 |
|--------|------|------|
| `store_missing` | 数据完整性 | expected store_id 必须在 environment.stores 中 |
| `time_infeasible` | 物理可行性 | delivery_time 必须晚于 current_time 且物理可达 |
| `delivery_time_too_tight` | 物理可行性 | 配送时间不能比最快商家还短 |
| `delivery_time_unrealistic` | 评测可行性 | 配送时间不能比实际多 60 分钟（否则 teacher 会提前送到） |
| `attribute_format` | 格式正确性 | product.attributes 必须是 string |
| `attribute_menu_leak` | 数据泄露 | attributes 不能是整个菜单列表 |
| `attribute_not_available` | 逻辑一致性 | 选中的属性值必须在商品菜单中存在 |
| `price_sum_mismatch` | 数值一致性 | 商品价格之和必须与 total_price 一致（5% 容差） |
| `rubric_list_format` | rubric 格式 | rubric 不能包含 `[...]` 列表格式 |
| `rubric_has_store_name` | 信息泄露 | rubric 不能出现具体商家名称 |
| `rubric_instruction_spec_conflict` | 逻辑一致性 | rubric 规格不能与 instructions 矛盾 |

输出 `feasibility_report.json`，包含每条 task 的检查结果和整体 pass_rate。

---

### 3.5 Postprocess 自动修复

Reference 的 postprocess 只做 `dict → list[str]` 格式转换。本项目新增三层内容修复：

**1. 规格-指令冲突修复 (`_fix_spec_rubric_instruction_conflict`)**
- 场景：instructions 说"不辣"但 LLM 生成的 rubric 写"微辣"
- 修复：自动对齐 rubric 为"不辣"，同步修改 expected_order.products.attributes

**2. 规格-画像冲突修复 (`_fix_spec_rubric_profile_conflict`)**
- 场景：用户画像"忌辣"但 rubric 写"中辣"
- 修复：自动替换为该 group 的安全值（如"不辣"）
- 覆盖冲突表：忌辣→{中辣,特辣,重辣}，忌生冷→{冰,去冰,少冰}

**3. 价格一致性修复 (`_fix_rubric_price_consistency`)**
- 偏差 >50%：直接删除该价格 rubric
- 偏差 10%-50%：修正为实际 total_price
- 单商品订单：删除所有价格 rubric（选对商品价格就自然正确）

---

### 3.6 属性单值化

| 维度 | Reference | Delivery-Synth |
|------|-----------|----------------|
| `_attributes_text(list)` | `",".join(...)` → 输出整个菜单 | `value[0]` → 取第一个值 |
| LLM prompt | 无 `selected_attributes` 要求 | 要求从菜单中选一个具体值 |
| expected_order | 可能是 `"不辣,微辣,中辣,特辣"` | 确定是 `"不辣"` |
| 评测影响 | 无法判定 agent 选择是否正确 | 有明确正确答案 |

---

### 3.7 Rubric 质量控制

**Prompt 层面增强：**
- 8 类 rubric 分类指导（时间/地址/商家/商品/规格/数量/备注/饮食限制）
- `_rubric_range_prompt` 根据 category 动态注入数量范围和必含类别
- 禁止 rubric 出现店名（应描述约束条件而非指定商家）
- 备注类 rubric 必须在 instructions 中有对应（agent 看不到 rubric）
- 时间约束必须基于 `delivery_minutes` 字段
- 单商品不生成价格 rubric

**后处理层面：**
- `_clean_rubric_list_format`：`"应选择[不辣,微辣,中辣]"` → `"应选择不辣"`
- rubric 最低数量从 3 条提升到 4 条
- 不足时有兜底补充逻辑（最多 10 条）

---

## 四、生产流水线

### 4.1 数据配方（Recipe）驱动

通过 JSON 配方文件控制每个子类型的生成数量，无需改代码：

| 版本 | 总量 | 策略 |
|------|------|------|
| `recipe_v1.json` | 300 | 初始均匀分布 |
| `recipe_v2.json` | 350 | 按缺口反推，假设 50% reward=1 率 |
| `recipe_v3.json` | 252 | gap-fill，假设 40% pass rate |
| `recipe_v4.json` | 230 | 精确补齐，基于 ~20% 端到端通过率 |

### 4.2 端到端流水线

```
Step 0: smoke test (验证各子类型能跑通)
   ↓
Step 1: generate_tasks_by_recipe (按配方批量生成)
   ↓
Step 2: run_teacher_eval (GLM5.1 teacher 执行 + 评分)
   ↓
Step 3: extract_sft (提取 reward==1 轨迹为 SFT JSONL)
```

### 4.3 Teacher Agent 引导

配置了专项 teacher prompt（`teacher_agent_prompt.txt`），包含 6 大专项策略：
- 策略一：时间优先推荐（A 类）
- 策略二：属性优先于备注（B 类）
- 策略三：多订单逐单建账（C 类）
- 策略四：取消与重下单（D 类）
- 策略五：修改已有订单（E 类）
- 策略六：店铺条件有证据（贯穿所有类别）

---

## 五、Reference 未覆盖的问题（本项目解决）

| 问题 | Reference 表现 | 本项目解决方案 |
|------|---------------|---------------|
| 属性泄露整个菜单 | `attributes = "不辣,微辣,中辣,特辣"` | 单值化 + feasibility gate 检查 |
| 时间物理不可行 | 无验证，可能生成不可能任务 | 全链路时间可达性保护 |
| rubric 泄露店名 | 无约束 | prompt 禁止 + gate 检查 |
| rubric 与 instructions 矛盾 | 无检查 | postprocess 自动修复 + gate 检查 |
| rubric 与用户禁忌冲突 | 无检查 | postprocess 自动修复 |
| 价格 rubric 偏差 | 无检查 | postprocess 修正/删除 |
| modify 操作粗糙 | 不区分改什么 | 5 种 modify_target 分支处理 |
| 难度不可控 | 随机 shape 权重 | 6 类 × 22 子类型精确控制 |
| 生成后无质量检查 | 直接输出 | 11 项 feasibility gate |
| 数据配比不可调 | 代码内权重 | recipe JSON 配置文件 |

---

## 六、数据版本演进

| 版本 | 数据量 | 特点 |
|------|--------|------|
| v1 (early) | 295 条 | 初始生成，均匀分布 |
| v2 (recipe) | 350 条 | 引入 recipe 配方，按缺口补齐 |
| v3 (gap) | 252 条 | gap-fill 策略，提高 pass rate |
| v4 (weak_fill) | 230 条 | 精确补齐到 200 条 reward=1 目标 |

---

## 七、总结

本项目相比 Reference 的核心价值：

1. **数据质量**：从"能生成"到"生成的每条都物理可行、逻辑自洽、评测有区分度"
2. **难度可控**：从"随机 shape"到"6 类 × 22 子类型 × 4 级难度"精确控制
3. **评测有效性**：属性单值化 + rubric 质量控制确保评测结果反映真实能力
4. **生产效率**：recipe 驱动 + 端到端流水线 + 自动质量检查，支持迭代补数据
5. **训练效果**：teacher prompt 引导 + reward=1 筛选，确保 SFT 数据质量
