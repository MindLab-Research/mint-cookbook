# MinT 渲染器设计

本目录是 MinT 对 Tinker Cookbook 的模型族适配层。训练、校验、推理采样都应当调用这里的 renderer，不要在训练或数据集脚本里手拼 `<think>`、角色标记或工具 XML。

改渲染或 mask 行为时，**先改本文再改代码**。本文与实现冲突时，以本文为准并开同一 PR 把实现拉齐。模块 docstring 只复述本文，不另立契约。

GLM JSONL 校验是本目录的消费者，不是第二份渲染规范。

## 注册名

### Kimi K3 与 Inkling 2 Small 文本 SFT

`moonshotai/Kimi-K3` 和 `thinkingmachines/Inkling-2-Small` 使用各自的渲染器。训练和预览共用锁定的本地数据，不执行远端分词代码。旧 Inkling Small 的 `tml_v0` 保持独立。

按原消息选择全部回复、末条回复或指定 loss_mask。K3 的思考强度默认为 max，assistant 开头到 think 起始符为提示，消息结束后的分隔符不计入回复监督。Inkling 2 使用 0.9 思考强度，模型角色标记随回复一起监督。显式关闭思考监督只改变权重，不改变 token。自动生成的工具声明和思考强度不计入消息监督。按文本处理正文中的保留符号，拒绝多媒体输入。

### Muse Glimmer 30B 文本 SFT

`meta-models/Muse-Glimmer-30B` 使用 `muse_glimmer` 适配。以锁定的 ATEM 模板为准。模板生成系统提示、工具定义和消息正文，渲染器按消息边界交给共用监督逻辑。训练和预览共用本地渲染器。

每个样本只有一个 BOS。assistant 头止于 `<|start|>assistant`，从收件人到结束符计入所选回复的监督。关闭推理监督时，把 `to=self` 段及回到 assistant 的头移入无监督前缀。普通多轮保留完整历史，按原消息的 all、last 或 loss_mask 选择目标，不重复计算历史。连续工具调用在同一个 assistant 回合内遵循模板的 EOM/EOT 边界。按消息自定义监督时，自动补的 system 不计入目标。拒绝非文本内容。

### 注册表

| Cookbook 名 | 类 | 用途 |
|---|---|---|
| `kimi_k3` | `KimiK3Renderer` | Kimi K3 文本 SFT 与预览 |
| `inkling2` | `Inkling2Renderer` | Inkling 2 Small 文本 SFT 与预览 |
| `muse_glimmer` | `MuseGlimmerRenderer` | Muse Glimmer 30B 文本 SFT 与预览 |
| `MindLab/glm52` | `GLM52Renderer` | GLM-5.2 文本；thinking 开，effort 只有 high / max，默认 max |
| `MindLab/glm53` | `GLM53Renderer` | GLM-5.3 文本；effort 为 low / high / max，默认 max |
| `MindLab/glm52_disable_thinking` | `GLM52DisableThinkingRenderer` | thinking 关，header 预填 `<think></think>`，不写 effort 行 |
| `MindLab/glm53_flash` | `GLM53FlashRenderer` | GLM-5.3 文本 + Flash 图片 + 视频抽帧 |
| `MindLab/deepseek_v4_1_flash` | `DeepSeekV41FlashRenderer` | DeepSeek-V4.1-Flash 文本；思考开，预算默认 high（75） |
| `MindLab/deepseek_v4_1_flash_disable_thinking` | `DeepSeekV41FlashDisableThinkingRenderer` | 官方 `thinking_mode=chat`，不写预算行 |
| `MindLab/qwen35` | `Qwen35ReasoningRenderer` | Qwen3.5 格式；也覆盖 Qwen3.6 |
| `MindLab/qwen38` | `Qwen38ReasoningRenderer` | Qwen3.8；thinking 开，effort 默认 xhigh |
| `MindLab/qwen38_disable_thinking` | `Qwen38DisableThinkingRenderer` | Qwen3.8 thinking 关，不写 effort 句 |
| `MindLab/qwen4` | `Qwen4Renderer` | Qwen4 分段编码；thinking 开，effort 默认 high |
| `MindLab/qwen4_disable_thinking` | `Qwen4DisableThinkingRenderer` | Qwen4 `reasoning_effort=off`，仍写 off 句，预填紧凑空思考块 |

`import mint_render` 时完成注册。Qwen3.5 / 3.8 工厂固定 `strip_thinking_from_history=False`，历史轮的 think 块留在序列里，与 GLM 一致。这不是 CLI 开关。Qwen4 不用这个开关，默认 `preserve_thinking=True`。`MindLab/glm52_high_reasoning` 仍注册，只是旧别名，不要再为 effort 加名字。

`reasoning_effort` **只改一行 system 文案**。官方 GLM-5.3 / 5.3-Flash：值在 `{low, high}` 时用该档，否则 `max`。thinking 开启时写 `<|system|>Reasoning Effort: {Max|High|Low}`。线格式、think 块、工具 XML、mask 不变。不要为 low/high 再注册 Cookbook 名；`get_renderer` 传不进构造参数。一条记录用下面任一写法，校验渲染收成同一个档位；写了多处则必须相同：

- 顶层 `"reasoning_effort": "high"`（OpenAI Chat Completions、Hugging Face Inference、vLLM、智谱）
- `"reasoning": {"effort": "high"}`（OpenAI Responses；这个对象只收 `effort`）
- `"chat_template_kwargs": {"reasoning_effort": "high"}`（Hugging Face `apply_chat_template`）

也可以直接构造对应的 renderer。官方 jinja 会把未知值静默当成 `max`；我们不跟。GLM-5.2 只收 `high` / `max`。GLM-5.3 和 Flash 收 `low` / `high` / `max`。一个实例在构造时编好每一档前缀。`reasoning_effort_scope` 只覆盖这一次渲染，结束后回到构造时的默认档。训练按类上的 `reasoning_efforts` 校验每一行。

## 共用契约

### 推理从哪里来

一条 assistant 消息最多一种结构化推理。按这个顺序认：

1. 字段 `reasoning_content: str`（遗留）
2. `content` 里的 `ThinkingPart`（`{"type":"thinking","thinking":"..."}`）
3. 否则，若 string `content` 是 **serving 残片**（见下），先拆成 `reasoning_content` + 剩余 `content`，再走第 1 条
4. 上面三种都不是：没有结构化推理，`content` 整段是可见答案。写在答案里的完整 `<think>...</think>` 也是答案，不拆成推理。

这条只认 assistant。user、system、tool 的 `content` 必须已经是字符串，或每个元素都带 `type` 的 part。裸字符串和没有 `type` 的 `{"text":"..."}` 不是这些角色的合法输入，renderer 不补 `type`。

assistant 的 list 只按下面的残片表接受。表里写出的裸字符串会先收成 `{"type":"text","text":"..."}` 再判断，不扫描标签，所以 `["REASON</think>ANSWER"]` 仍是残片。没有 `type` 的对象不在本契约里。

1 和 2 同时出现必须报错。新数据用 ThinkingPart。

**Serving 残片**（只在 1、2 都缺时才拆）：生成 prompt 已经预填了 `<think>`，模型接着吐 `REASON</think>ANSWER`。有人把这段原样塞进 `content`，没有开标签。判定：

- `content` 是字符串，或只含裸字符串 / `{"type":"text","text":"..."}` 的 list（可见文本拼起来再判）
- 含 `</think>`，且**第一个** `</think>` 之前没有完整 `<think>`
- 左边可以为空：`</think>ANSWER` 就是模型不思考、直接闭合
- 右边可以为空：`REASON</think>` 仍是残片（答案丢了）；右边只剩空白（`REASON</think>\n`）同样算空答案。校验器打 warning，renderer 不拒绝

拆法：按第一个 `</think>` 切开，左边 → `reasoning_content`，右边 → 新的 `content`，然后走字段分支。不要另写一套 mask。

| 输入 `content`（无字段、无 ThinkingPart） | 结果 |
|---|---|
| `REASON</think>COMMONCONTENT` | 推理 `REASON`，答案 `COMMONCONTENT` |
| `[{"type":"text","text":"REASON</think>COMMONCONTENT"}]` | 同上（单个 text part） |
| `["REASON</think>COMMONCONTENT"]` | 同上（list 里的裸字符串） |
| `REASON\n</think>\n\nANSWER` | 推理 `REASON\n`，答案 `\n\nANSWER`（换行跟着切开） |
| `REASON</think>see <think>x</think>` | 残片：推理 `REASON`，答案是 `see <think>x</think>`。False 监督的是这段答案，不是 REASON。不要把它当成下一行的「提到标签」 |
| `see <think>x</think> please` | 第一个 `</think>` 前已有完整 `<think>`（`see <think>x`），整段当答案 |
| `<think>\nREASON\n</think>\n\nANSWER` | 同上，整段当答案（完整块抄进 content，不是残片） |
| `<think></think>ANSWER` | 同上（抄来的空块 + 答案，不提升） |
| `</think>ANSWER` | 推理空，答案 `ANSWER`（不思考直接闭合） |
| `REASON</think>` / `REASON</think>\n` | 推理 `REASON`，答案空或只剩空白（数据质量差，校验器 warning） |
| text part + image 等混装 | 不提升（拼不出一段 serving dump）。若 text 里已有 `<think>` / `</think>`，Qwen False 也不叠官方空块 |
| image 上另带 `text` 键 | 不提升（那是媒体信封，不是 serving dump；提升会丢掉图） |
| `ANSWER` | 无 `</think>`，无结构 |

已经有 `reasoning_content` 或 ThinkingPart 时，**不再**扫描 `content` 里的标签；那里的 `<think>` / `</think>` 是可见答案。

字段或 ThinkingPart **载荷内部**的 `</think>` 对 renderer 是惰性字符串，会原样包进结构化 think 块。校验器可以在这些位置判 fatal；那是数据闸门，renderer 不替它做。

### 两个正交开关

| 开关 | 改什么 | 不改什么 |
|---|---|---|
| `supervise_reasoning` | SFT 的 header/output 切分，从而改 loss | 生成 prompt；结构化 CoT 是否出现在序列里 |
| GLM `enable_thinking` / `reasoning_effort` | 模板是否写 think 段、system 里的 effort 文案 | loss 切分 |
| Cookbook `TrainOnWhat` | 哪些角色的 header/output 进 loss | think 块怎么切 |

`build_generation_prompt` 把已有消息编成采样时模型会看到的 token 前缀（GLM thinking 开时，末尾是预填的 `<|assistant|><think>`）。它不返回权重。SFT 不把这个返回值发给采样器。`build_supervised_example` 在组装训练 datum 时调用它，用这段前缀的长度把对应 loss 权重写成 0。前缀 token 留在序列里，loss 从这之后的答案开始。

默认 `supervise_reasoning=True`：监督 think 体、`</think>`、可见答案（以及 GLM 的工具调用）。开标签 `<think>`（及 GLM 的 `<|assistant|>`）在 header 里；常用的 assistant-only `TrainOnWhat` 不给 header 加 loss——推理时生成 prompt 已经预填。`TrainOnWhat.ALL_TOKENS` 仍会监督 header。

`supervise_reasoning=False`：think 块仍留在序列里当上下文，整段（含 `</think>`）挪进 header。常用的 assistant-only `TrainOnWhat` 于是只监督可见答案 / 工具 / 结束边界。`TrainOnWhat.ALL_TOKENS` 仍会给 header（含 CoT）加 loss。

### 无结构时 True 仍监督空 `</think>`

Serving 时生成 prompt 已经以 `<think>` 结尾，模型即使「没有想法」也会先吐一个 `</think>` 再写答案。SFT 要让模型学会这个闭合，所以 **True + 无结构** 必须把空闭合放进 output 并给 loss。**False** 不需要教这个，不要为此再插入空 ThinkingPart（否则会为了对齐 token 序列而改线格式）。

以 `{"role":"assistant","content":"ANSWER"}` 为例（GLM；Qwen 只是空块多换行）：

```
序列:  …<|assistant|><think></think>ANSWER…

True  header:  …<|assistant|><think>          ← 预填，不监督
True  output:  </think>ANSWER…               ← 空闭合 + 答案，都监督

False header:  …<|assistant|><think></think>  ← 空块整段进 header
False output:  ANSWER…                       ← 只监督答案
```

有结构（字段 / ThinkingPart / 残片提升，含空推理）时走结构路径；True 监督「正文 + 闭合 + 答案」，False 只监督答案。不需要再注入空块。

### 禁止事项

- 不要把 `see <think>x</think> please` 这类「答案里提到标签」当成 CoT 去 split。
- 不要把 `REASON</think>see <think>x</think>` 当成上一行。那是残片：`REASON` 是推理，mention 在答案里。
- 已有字段或 ThinkingPart 时，不要再扫一遍 `content` 做提升。
- 不要为了让 True/False 的 `to_ints()` 相等，在 False 路径注入空 ThinkingPart。
- 不要在 Qwen False、无结构、且答案已含 `<think>` **或** `</think>` 时再叠官方空脚手架（字符串、text part、以及残片拒绝后的混装 text 同一判定）。`</think>` 并不包含子串 `<think>`。
- 不要静默丢弃 `reasoning_content`。上游 renderer 不认该字段时，训练侧必须报错。

---

## GLM-5.2

自研 `Renderer`。线格式对齐历史仓库 `MindLab-Research/agent-model-training-mono` 里的 GLM-5.2 SFT Jinja 模板（`tests/renderers/test_glm52_sft_parity.py` 对拍；默认跳过，需本地 checkout，仓库内未钉 SHA）。那是旧训练流水线的模板真值，不是运行时依赖，也不走 cookbook 的 Qwen 模板。

### 线格式

```
[gMASK]<sop>
[<|system|>Reasoning Effort: Max|High|Low]      # 仅 enable_thinking
<|user|>…<|assistant|><think>
  {reasoning}</think>{visible}{tool_calls}{next_boundary}
```

- thinking 开：header = `<|assistant|><think>`
- thinking 关：header = `<|assistant|><think></think>`；消息若仍带结构化推理则报错
- `visible` 写入前会 `strip()`（官方模板 `visible_text` 同样 strip）
- 下一条若是 user / tool，本轮 output 末尾分别跟 `<|user|>` / `<|observation|>`
- `build_supervised_example` 在最后一条 assistant 后再追加一枚 `<|user|>` 边界 token（权重随 `TrainOnWhat`）
- 工具调用是 GLM XML：`<tool_call>name<arg_key>…</arg_key><arg_value>…</arg_value></tool_call>`
- 工具声明的唯一真值是 `create_conversation_prefix_with_tools`（system 文案 + `_mint_glm52_tools`）

输入先按「共用契约」归一：字段 / ThinkingPart / 残片提升 / 纯答案。提升之后与手写 `reasoning_content` 同一条拼接路径。

### Mask

切分在拼字符串时完成，不二次扫描 token。

| | header（通常不监督） | output（通常监督） |
|---|---|---|
| True | `<|assistant|><think>` | `{reasoning}</think>{visible}{tools}{boundary}` |
| False | `<|assistant|><think>{reasoning}</think>` | `{visible}{tools}{boundary}` |

同一条消息上 True/False 的 token 序列必须相同，只改切分。无结构化推理时 `reasoning == ""`，True 的 output 以 `</think>` 开头（空闭合仍受监督）。

`parse_response`（thinking 开）解析的是生成 prompt 之后的采样结果：去掉可选的前缀 `<think>`，再按第一个 `</think>` 切开。推理正文里再写 `</think>` 会截断——这是解析语义，也是校验器对 `reasoning_content` 判 fatal 的原因。thinking 关时只剥恰好漏进采样串的 `<think></think>` 脚手架；裸 `</think>ANSWER` 当可见答案，不当空推理。

残片提升是训练数据启发式，**不是**同一条规则：第一个 `</think>` 之前只要出现过完整 `<think>` 就不拆。因此抄进来的完整块、以及 `see <think>x</think> please`，渲染时整段当答案；不要用 `parse_response` 的行为去改提升。

媒体 part（`image` / `image_url` / video / audio）写成无法处理的 `<reminder>…</reminder>` 字符串。不要改这条去迁就 Flash。

---

## DeepSeek-V4.1-Flash

自研 `Renderer`。已发布的 `deepseek-ai/DeepSeek-V4.1-Flash-1017` 没有 `chat_template.jinja`，主分支也不能 `apply_chat_template`。线格式对齐该仓库 `encoding/encoding.py` 的 `encode_messages`，金样是 `encoding/tests/`。不要把未合入讨论里的 `none` / `minimal` / `medium` / `xhigh` 加进来，也不要因为参数是 JSON 字符串就抛错。

### 线格式

```
<｜begin▁of▁sentence｜>
<｜System｜>Reasoning Effort: {50|75|100} (range 1-100, ...)

{system}
<｜User｜>{user}<｜Assistant｜><think>{reasoning}</think>{answer}{dsml}<｜end▁of▁sentence｜>
```

- 思考开（默认）：第一条消息前写预算行。字符串只收 `low` / `high` / `max`（50 / 75 / 100），默认 `high`。1 到 100 的整数直接当预算。`True` / `False`、小数、越界和未知字符串报错，不静默改档。`reasoning_effort_scope` 只覆盖这一次渲染。`reasoning_effort="none"` 只在这个 scope 里表示这一次走对话模式：不写预算行，assistant 头以 `</think>` 结束。构造时不收 `none`。这一行如果还有 `reasoning_content` 或 thinking part，校验直接拒绝。
- `MindLab/deepseek_v4_1_flash_disable_thinking` 等于官方 `thinking_mode="chat"`。官方没有 `disable_thinking` 这个字段。对话模式不写预算行，assistant 头是 `<｜Assistant｜></think>`。消息里的 `reasoning_content` 不进入序列，也不因此报错。
- 思考开、且这一轮保留推理时，header 预填 `<｜Assistant｜><think>`。无结构化推理时 True 仍把空的 `</think>` 放进 output。False 把 `{reasoning}</think>` 放进 header。token 序列相同。
- 历史轮默认丢掉推理（`strip_thinking_from_history=True`），该轮头变成 `<｜Assistant｜></think>`，推理正文不在序列里。任一消息带了 `tools` 就不丢。构造参数可以关掉丢弃。注册名 `deepseekv4_1_preserve_thinking` 就是 `DeepSeekV41FlashRenderer(strip_thinking_from_history=False)`，历史轮的推理留在序列里。`MindLab/deepseek_v4_1_flash` 仍默认丢掉。默认丢掉时没有序列扩展性质。
- 只含 tool 结果的 user 轮不算「最后一个 user」。它后面的 assistant 仍保留推理。
- 工具声明写在 system 正文后面。没有 system 时插入空的 `<｜System｜>`。`create_conversation_prefix_with_tools` 把 schema 放在这条 system 上。也接受紧跟第一条 system 的 `tool_declare`。
- 工具参数是 JSON 字符串时先解析（含双层编码），每个 key 一个 DSML `parameter`。解析不成对象时，整段成为一个名为 `arguments` 的 parameter，不抛错。
- 连续的 tool / user 合成一轮，中间用 `\n\n` 连接，tool 结果按上一轮调用顺序排列。
- `latest_reminder`、非 action 的 task 标记、action 任务的 `<｜action｜>` 按编码器原样写。图片在字符串里仍是一个 `<｜deepseek_image｜>`，和 `encode_messages` 一致。`image_chunks=False`（默认）把占位符展开成文本 id，对齐 `inference/image_processor.py` 的 `prepare_vl_inputs`。展开后的 id 留在文本 chunk 里，`renderer.image_inputs` 按出现顺序记下 `start`、`patches`、`n_vit_h`、`n_vit_w`、`types`。这一路不产生 `ImageChunk`。`image_chunks=True` 是训练线格式：占位符留成一个 token，再换成 `ImageChunk`。只收用户消息里的 PNG / JPEG data URI。图片 span 的权重是 0。
- 整段 prompt 一次 BPE。added token 只在正文以外匹配，所以预算行、空行、工具声明和相邻消息之间的合并与官方整段 `encode` 一致。角色标记、思考脚手架、EOS、图片占位符、工具声明和外壳上的 `｜DSML｜` 仍是一个 id。用户正文、system 正文、`reasoning_content`、tool 结果、工具名、参数名和参数值不匹配 added token。词表里 `special: false` 的 added token（`<think>`、`</think>`、`<｜User｜>`、`<｜Assistant｜>`、EOS、`｜DSML｜` 等）出现在这些字段里时都拆开。这些字面量所在的那一段 token id 不和整段 encode 对拍。

### Mask

| | header（通常不监督） | output（通常监督） |
|---|---|---|
| 思考开，True，保留推理 | `<｜Assistant｜><think>` | `{reasoning}</think>{answer}{tools}<｜end▁of▁sentence｜>` |
| 思考开，False，保留推理 | `<｜Assistant｜><think>{reasoning}</think>` | `{answer}{tools}<｜end▁of▁sentence｜>` |
| 对话模式，或历史推理已丢 | `<｜Assistant｜></think>` | `{answer}{tools}<｜end▁of▁sentence｜>` |

`build_generation_prompt` 在需要续写 assistant 时带上同一段预填头。它不随 `supervise_reasoning` 改变。SFT 只用它把前缀 loss 写成 0。

---

## GLM-5.3-Flash

`GLM53FlashRenderer` **继承** `GLM52Renderer`。文本 / think / 工具 / effort / mask 走父类，无图时 token 序列必须与 `GLM52Renderer` 相同。

媒体分两步，都钉官方 `zai-org/GLM-5.3-Flash`，不要走 Cookbook / Qwen：

1. **模板**（`chat_template.jinja` `emit_*`）：先留下占位。
2. **Processor**（Transformers `Glm5NextImageProcessor`）：和 GLM tokenizer 一样，不把文件打进这个包。默认 `Glm5NextImageProcessor.from_pretrained("zai-org/GLM-5.3-Flash")`，走 Hugging Face 缓存。调用方可以传 repo id 或本地目录；环境变量 `GLM53_FLASH_PROCESSOR` 只覆盖默认值。按图尺寸 `smart_resize` 后算 patch 数，`patches` 必须能被 `merge_size²` 整除，再把中间那枚 `<|image|>` 扩成 `N` 个。官方 `get_number_of_image_patches(height, width)` 的参数顺序是高、宽。这就是官方 `Glm5NextProcessor.replace_image_token`。

| part | 交给 mint 的 token |
|---|---|
| `image` / `image_url` | `<|begin_of_image|>` + `<|image|>` × N + `<|end_of_image|>` |
| `video` / `video_url` | 均匀抽样后输出多个 Tinker `ImageChunk(format="jpeg")` |
| `audio` / `audio_url` / `input_audio` | `<|begin_of_audio|><|end_of_audio|>` |

有图或视频必须传入官方 image processor（构造器 `image_processor=`，或 `load_glm53_flash_image_processor()`）。缺省报错，不要退回 5.2 reminder，也不要只写一枚 `<|image|>` 假装扩过。图数据收 PIL、本地路径、data URI 或 HTTP(S) URL。PIL 原样交给 processor，透明通道由它的 `convert_to_rgb` 处理，这一路不转 EXIF。路径、data URI 和 HTTP 用 Transformers `load_image_as_tensor`（RGB 解码并转 EXIF），再把得到的张量交给 processor。图片 HTTP 超时 120 秒，跟随重定向，没有单独的字节上限。下载或解码失败是 `RendererError`：不重试，不换地址，这次渲染已写入的 `mm_inputs` 会清空。视频收 bytes、本地路径、data URI、`video_url.url` 或 HTTP(S) URL。`image` / `image_url` 只用来取像素，占位仍只看 `type`。

每次出现一张图就在 `renderer.mm_inputs` 追加一条，顺序与 token 里的图片一致，并带 `message_index`。同一张 PIL 在这一次渲染里只 preprocess 一次，后面的出现复用那份 `pixel_values` / `image_grid_thw`。`image_grid_thw` 必须是一行 `[t, h, w]`，乘积等于 `get_number_of_image_patches`。视频不写入 `mm_inputs`；每个抽样帧直接成为一个带 `expected_tokens` 的 `ImageChunk`，顺序就是视频时间顺序。渲染中途失败会清空 `mm_inputs`。

视频默认最多抽取 8 帧，可在直接构造 `GLM53FlashRenderer` 时用 `video_max_frames` 调整；`video_jpeg_quality` 控制 JPEG 编码质量。HTTP(S) 视频 URL 使用 30 秒超时和 100 MiB 响应上限。图片 HTTP 只有 120 秒超时。SDK 只负责解码、均匀抽帧、RGB 转换和 JPEG 编码，不做模型特定的 resize、normalize 或 patch embedding；Server/Worker 仍用官方 processor 处理每个 `ImageChunk`。安装视频支持：`python -m pip install 'mint-render[video]'`。

---

## Qwen3.5

`Qwen3_5Renderer` 子类。上游只认 ThinkingPart，且默认监督整个 think 块。本类先按「共用契约」归一（字段和残片都折成 ThinkingPart），再在已编码的 `header` / `output` 之间搬 token。

### 线格式

生成 prompt 预填 `<think>\n`。有 ThinkingPart 时上游写出：

```
…<|im_start|>assistant\n<think>\n{reasoning}\n</think>\n\n{visible}<|im_end|>
```

空推理（True 注入的空 ThinkingPart，或残片 `</think>ANSWER` 提升后的空载荷）写成 serving 形态 `<think>\n</think>\n\n`，与预填的 `<think>\n` 对齐。官方「已完成的空 CoT」是 `<think>\n\n</think>\n\n`（token 271），只出现在 False + 无结构、且这是最后一条 user 之后的 assistant 轮、可见答案不含 `<think>` / `</think>`（字符串、text part，或残片拒绝后的混装 text）时。这条空块由 **本类覆写的** `_assistant_header_suffix` 放进 header；上游 cookbook 默认只要没有 ThinkingPart 就会写官方空块，带字面标签的答案会被叠第二块。这两种空块有意不对称，不要为了对齐 `to_ints()` 去抹平。

残片提升和 suffix 是两条谓词：提升看「第一个 `</think>` 前有没有完整 `<think>`」；suffix 看「可见文本里有没有任一 think 标签」。`</think>` 并不包含子串 `<think>`。`</think>ANSWER` 先被提升，suffix 不会跑；只有残片拒绝（例如带 image）时，suffix 的 `</think>` 检查才挡住叠块。

- 历史轮 think 块保留（`strip_thinking_from_history=False`）
- 可见文本与思考正文按官方模板 `|trim` 做 `strip()`（对齐官方 `content|trim` 与 `reasoning_content|trim`）
- 畸形 ThinkingPart（`thinking` 非字符串）在渲染路径上抛 `RendererError`。`_assistant_header_suffix` 只看「有没有 thinking part」，不校验载荷

### Mask

有结构时先渲染，再搬 token。无结构的 False 不注入、不搬，只靠 suffix。

| | header（通常不监督） | output（通常监督） |
|---|---|---|
| True（非空推理） | 角色头 + `<think>\n` | `{reasoning}\n</think>\n\n{visible}` |
| True（空推理 / 注入空块） | 角色头 + `<think>\n` | `</think>\n\n{visible}` |
| False + 有结构 | 角色头 + 整个 `<think>…</think>\n\n` | `{visible}` |
| False + 无结构 + 答案无 `<think>` / `</think>` | 角色头 + `<think>\n\n</think>\n\n` | `{visible}` |
| False + 无结构 + 答案已含 `<think>` 或 `</think>` | 角色头（无空块） | `{visible}`（标签在答案里） |

有结构时 True/False 的 token 序列相同，只改切分。无结构时两者 **允许不同**。

True：`_mask_think_open` 只把 output 开头的 `<think>\n` 挪进 header。False + 有结构：`_mask_think_span` 按刚渲染出的完整 think **文本**找 mask 边界，reasoning 体内的 `</think>` 不算块结束。不要假设单独 `encode(think_block)` 一定是完整 output 的 token 前缀：残片切开后答案若以换行开头，会和 `_format_thinking_text` 自带的 `\n\n` 在真实 BPE 下并成更长的换行 token（Qwen3.5 上 `271` 两个换行 vs `987` 四个换行）。此时用已经合并过的 output，取 decode 后覆盖该 think 文本的最短 token 前缀；合并进 think 跨度的那一枚 token 可能带上答案侧几个换行，False 也不监督它们。字符级 tokenizer 复现不了这条，要用真实 tokenizer 或等价的合并假 tokenizer。

## Qwen3.8

`Qwen38ReasoningRenderer` 继承上一节。思考块、残片拆分和 `supervise_reasoning` 的切分不变。只补官方 Qwen3.8 模板相对 3.5 的三处，外加 nonthink 注册名。

- `MindLab/qwen38`：思考开，默认 `reasoning_effort="xhigh"`。只收 `xhigh` / `medium` / `low`。`xhigh` 和 `low` 把官方说明句加在第一条 system 最前；没有 system 就插入一条。`medium` 不加。`reasoning_effort_scope` 只覆盖这一次渲染。未知档报错，不静默改档。
- `MindLab/qwen38_disable_thinking`：思考关。不写 effort 句。生成前缀是整段 `<think>\n\n</think>\n\n`。历史轮的 think 仍保留。
- 空 system（strip 之后没有正文，也没有 effort 句）不输出 `<|im_start|>system`。有 effort 句时，空 system 只留下那一句。已经以同一句开头的 system 不再加第二次。
- 工具参数：字符串原样；其余用 JSON。`True` / `None` 写成 `true` / `null`。`MindLab/qwen35` 仍是 Python 的 `True` / `None`。

`xhigh` 的说明句是：`Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.`

`low` 的说明句是：`Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.`

## Qwen4

`Qwen4Renderer` 不继承 3.5 / 3.8。官方训练 id 来自分段编码：协议片段 `allow_special=True`，正文 `allow_special=False`，BPE 不跨段。整串 `tokenizer.encode` 对不上这些 id。正文段必须走 `tokenize_segment(text, allow_special=False)`；没有这个接口就报错，不要退回 Hugging Face `encode`。协议片段可以在没有该接口时用 `encode`。

- `MindLab/qwen4`：默认 `reasoning_effort="high"`，`enable_thinking=None`。
- `MindLab/qwen4_disable_thinking`：`reasoning_effort="off"`。仍然写入 `Reasoning effort is set to off.`，生成前缀是紧凑的 `<think></think>`，中间没有换行。这不是 3.8 的「不写 effort 句」。
- 档位只有 `xhigh` / `high` / `low` / `off`。四档都插入一条独立的首条 system：`Reasoning effort is set to {level}.`。原来已有 system 时变成两条，不并进第一条，也不用 3.8 的长说明。`enable_thinking` 与 effort 冲突时报错，不静默改档。`reasoning_effort_scope` 只覆盖这一次渲染，并与构造时的 `enable_thinking` 重新校验。`developer` 渲染成 `system`。
- 每个历史 assistant 恰好一对协议 think 控制 token：`<think>` + `strip()` 后的推理 + `</think>`。两侧不加 3.5 的换行。空推理就是 `<think></think>`。生成前缀是 `<|im_start|>assistant\n<think>`；`off` 时紧接着 `</think>`。`preserve_thinking=False` 时，最后一条 user 之前的 assistant 仍留这对空控制 token，只清空推理。默认 `True`，因此满足 extension。抄进答案的 `<think>` 是正文 data，不会变成控制 id `248068`。
- 共用契约里的 `reasoning_content`、ThinkingPart、serving 残片仍然适用。残片先拆开，再按上面的紧凑块渲染。两种推理来源同时出现，或 ThinkingPart 的 `thinking` 不是字符串，在 `build_supervised_example` 上报错。
- 工具是独立的 `<|im_start|>tool` 轮，不包 `<tool_response>`，不折进 user。连续 tool 轮只有每条都能用 `tool_call_id` 对上前面 assistant 的 `tool_calls[].id` 时才按调用顺序重排；缺 id 或对不上就保持原序。`<tool_call>` 与 `</tool_call>` 是控制 token，中间的 `<function=...><parameter=...>` 必须是一整段 data。字符串参数原样；其余 `json.dumps`。`True` / `None` 写成 `true` / `null`。工具说明句里保留字面量 `<tools></tools>`，下一行才是真正的 `<tools>` 起始标签。
- `supervise_reasoning=True` 沿用官方 trainable：推理正文、think 结束、可见正文、工具调用、assistant 的 `<|im_end|>` 可监督。think 开始、角色头、vision/audio 占位、assistant 的 `<|im_end|>` 后面那个换行不可监督。`off` 且推理为空时，think 结束也不可监督。`False` 不改 id，只把推理正文和 think 结束的权重置 0。一条消息的权重是「该段官方 trainable」与 `TrainOnWhat` 选出的消息取交；`ALL_TOKENS` 也不把官方不可监督的协议 token 变成 1。生成 prompt 不随 `supervise_reasoning` 变化，并且是同一前缀监督序列的前缀。`prefill` 按 data 段编码。
- 解析按控制 token id 切 `<think>`、`</think>`、`<tool_call>`、`</tool_call>`、`<|im_end|>`。每个必须是一个 id。不完整的 think / tool 块报错。正文里的 `<think>` 字面量不是边界。不要把 decode 出来的字符串再 encode。

多模态：

- 图片不把 N 个 `<|image_pad|>` 写进文本。顺序是前文 data 段、`<|vision_start|>`、`ImageChunk`、`<|vision_end|>`、后文 data 段。`expected_tokens = get_number_of_image_patches(h, w) // merge_size**2`。没有 image processor 就报错，不退回一枚 pad。system 可以带图。占位和 `ImageChunk` 权重都是 0。和官方展开 id 对拍时，把每个 `ImageChunk` 换成 N 个 image pad id；`to_ints()` 本身不含这些 pad。
- 视频不抽成 JPEG，也不做成 `ImageChunk`。没有几何信息时写出 `<|vision_start|><|video_pad|><|vision_end|>` 三个控制 id，并按阅读顺序把引用记在 `renderer.mm_inputs`。给出 `video_grid_thw` 时在 token 空间展开：外侧 vision 分隔符保留，只替换中间那一枚 `video_pad`。每帧是 `<{t:.1f} seconds>`、内层 vision 分隔符、`frame_seqlen` 个 `video_pad`。时间戳和前后正文不在同一段。像素张量不进 datum。
- 音频是 `<|audio_start|><|audio_pad|><|audio_end|>` 三个控制 id，不展开，权重 0。未知 part 类型报错。

---

## 对照

以 `content="ANSWER"`（无结构）和 `reasoning_content="REASON"` + `content="ANSWER"` 为例。残片 `content="REASON</think>ANSWER"` 提升后与第二行相同。`content="</think>ANSWER"` 提升后与 `reasoning_content=""` + `content="ANSWER"` 相同。下面的 Qwen 列是 3.5 / 3.8。Qwen4 的有结构序列是 `<think>REASON</think>ANSWER`，无结构也是紧凑的 `<think></think>`，True/False 的 id 相同。

**无结构**

| | GLM True | GLM False | Qwen True | Qwen False |
|---|---|---|---|---|
| 序列里的 think | `<think>` + `</think>` | 同左 | `<think>\n</think>\n\n` | `<think>\n\n</think>\n\n` |
| 监督 `</think>` | 是 | 否 | 是 | 否 |
| True/False ids | 相同 | 相同 | **不同** | **不同** |

**有结构 REASON**

| | GLM | Qwen |
|---|---|---|
| 序列 | `<think>REASON</think>ANSWER` | `<think>\nREASON\n</think>\n\nANSWER` |
| True 监督 | `REASON</think>ANSWER` | `REASON\n</think>\n\nANSWER` |
| False 监督 | `ANSWER` | `ANSWER` |
| True/False ids | 相同 | 相同 |

（GLM 可见答案会 `strip()`；Qwen 可见文本与思考正文同样按官方模板 `|trim` 做 `strip()`。GLM 无结构时空块是 `<think></think>`，中间没有换行。）

---

## 改动检查单

1. 更新本文对应小节（先写契约，再动代码）。
2. 断言完整序列（header+output），不要只数某一种脚手架字面量，也不要只看被监督切片。
3. True/False 各走一遍：无结构、有结构、残片 `REASON</think>ANSWER`、带换行的残片（`REASON\n</think>\n\nANSWER` 等，False 不得因 BPE 抛错）、答案含 `see <think>x</think>`、完整块的 list 裸字符串和带 `type` 的 text part。
4. 畸形 ThinkingPart 必须在 `build_supervised_example` 上失败。
5. 生成 prompt 不得随 `supervise_reasoning` 变化。
6. GLM 工具路径若有改动，与校验器对拍。
7. Flash 无图序列必须与同输入的 `GLM52Renderer` 一致；有图用官方 `Glm5NextImageProcessor` 写出 `<|begin_of_image|>` + N 个 `<|image|>` + `<|end_of_image|>`，视频则断言有序的 `ImageChunk`，且 5.2 仍是 reminder。
8. DeepSeek-V4.1-Flash 字符串占位符对齐 `encode_messages`。token 展开、类型和 patch 对齐 `prepare_vl_inputs`。无图时，除正文区间里的 added-token 字面量外，token 序列与官方整段 `encode` 一致。
9. Qwen4 的 id 金样是钉住的官方 tokenizer（`Qwen/Qwen4-35B-A3B` @ `c93e56b88723044caa5fb44d752795e41f7a0cc8`）分段编码，覆盖多种消息。不要把整串 `encode` 的 id 当成金样。假分段 tokenizer 只锁边界、报错，以及官方 label 表达不了的权重。用户正文里的 `<think>` 不得是控制 id。图片未展开时把 `ImageChunk` 换成一枚 image pad 再对拍；展开后换成 `expected_tokens` 个 pad，对 processor 的 `input_ids`。视频未展开是三个控制 id，展开后外侧 vision 分隔符仍在。


## Model binding

`resolve_model` maps a render name or alias to a tokenizer and renderer. `RenderModel.adapt_messages` adapts reasoning fields for that template. `load_model_tokenizer` and `get_model_renderer` construct the corresponding objects. Callers supply supervision settings and enforce context limits.
