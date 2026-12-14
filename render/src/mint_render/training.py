"""训练与预览共用的消息、工具声明、监督掩码和逐行渲染策略。"""
from __future__ import annotations

import json
import uuid
from typing import Any

from mint_render.base import ToolCall, TrainOnWhat

FOLLOW_LOSS_MASK = "follow_loss_mask"
_FOLLOW_LOSS_MASK_BASE = "all_assistant_messages"

class _RenderTypes:
    @staticmethod
    def is_tool_call(value: Any) -> bool:
        return isinstance(value, ToolCall)

    @staticmethod
    def tool_call(value: dict[str, Any]) -> ToolCall:
        return ToolCall.model_validate(value)

    @staticmethod
    def train_on_what(value: str) -> TrainOnWhat:
        return TrainOnWhat(value)

    @staticmethod
    def conversation_to_datum(messages, renderer, max_length, mode):
        from mint_render.supervised import conversation_to_datum
        return conversation_to_datum(messages, renderer, max_length or None, mode, reduction="none")

RENDER_TYPES = _RenderTypes()

def normalize_content(content: Any) -> str | list[dict[str, Any]]:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return str(content) if content else ""
    parts: list[dict[str, Any]] = []
    for part in content:
        if isinstance(part, str):
            parts.append({"type": "text", "text": part})
        elif isinstance(part, dict):
            if part.get("type") == "image_url":
                # OpenAI 形式归一成 image part,下游(渲染器 / 各 compute)只认 image
                part = {"type": "image", "image": part["image_url"]["url"]}
            if part.get("type") in ("image", "audio"):
                kind = part["type"]
                if kind == "image":
                    from mint_render.media import normalize_image
                    parts.append(normalize_image(part))
                    continue
                header, _, payload = part[kind].partition(",")
                parts.append({**part, kind: header + "," + payload.replace("\r", "").replace("\n", "")})
            elif part.get("type") == "thinking" or "thinking" in part:
                thinking = part.get("thinking", "")
                if not isinstance(thinking, str):
                    raise ValueError("thinking part must carry a string 'thinking'")
                parts.append({"type": "thinking", "thinking": thinking})
            else:
                parts.append({"type": "text", "text": str(part.get("text", ""))})
        else:
            parts.append({"type": "text", "text": str(part)})
    return parts


def normalize_tool_calls(tool_calls: Any, compute: Any = RENDER_TYPES) -> list[Any] | None:
    if not tool_calls:
        return None
    normalized: list[Any] = []
    for tc in tool_calls:
        if compute.is_tool_call(tc):
            normalized.append(tc)
            continue
        if not isinstance(tc, dict):
            continue
        func = dict(tc.get("function") or {})
        arguments = func.get("arguments")
        if not isinstance(arguments, str):
            arguments = json.dumps(arguments or {}, ensure_ascii=False)
        normalized.append(
            compute.tool_call({
                "type": tc.get("type") or "function",
                "id": tc.get("id") or f"call_{uuid.uuid4().hex[:8]}",
                "function": {
                    "name": func.get("name") or "",
                    "arguments": arguments,
                },
            })
        )
    return normalized or None


def normalize_messages(
    messages: list[dict[str, Any]], row_label: str, compute: Any = RENDER_TYPES
) -> list[dict[str, Any]]:
    if not messages:
        raise ValueError(f"{row_label}: messages must not be empty")
    normalized: list[dict[str, Any]] = []
    for i, msg in enumerate(messages, start=1):
        role = str(msg.get("role", "")).strip()
        if role not in ("system", "user", "assistant", "tool"):
            raise ValueError(f"{row_label} msg {i}: unsupported role '{role}'")
        out: dict[str, Any] = {
            "role": role,
            "content": normalize_content(msg.get("content", "")),
        }
        if "reasoning_content" in msg:
            out["reasoning_content"] = msg["reasoning_content"]
        tc = normalize_tool_calls(msg.get("tool_calls"), compute)
        if tc:
            out["tool_calls"] = tc
        for key in ("tool_call_id", "name"):
            if msg.get(key) is not None:
                out[key] = msg[key]
        if "is_copied_context" in msg:
            copied = msg["is_copied_context"]
            if copied is True:
                out["is_copied_context"] = True
            elif copied is not False:
                raise ValueError(f"{row_label} msg {i}: is_copied_context must be a boolean")
        normalized.append(out)
    if not any(m["role"] == "assistant" for m in normalized):
        raise ValueError(f"{row_label}: must contain at least one assistant message")
    return normalized


def normalize_tools(tools: Any, row_label: str) -> list[dict[str, Any]]:
    """校验顶层 ``tools``,返回渲染器吃的内层 function 描述。

    数据集里是 OpenAI 的 ``{"type": "function", "function": {...}}`` 包装,而 cookbook
    渲染器的 ``create_conversation_prefix_with_tools`` 吃内层 function,所以在这里剥一层。
    ``None`` / 缺省表示没有工具;声明了就必须是非空数组(与上传契约一致)。
    """
    if tools is None:
        return []
    if not isinstance(tools, list) or not tools:
        raise ValueError(f"{row_label}: tools must be a non-empty array when present")
    specs: list[dict[str, Any]] = []
    for i, tool in enumerate(tools):
        if not isinstance(tool, dict):
            raise ValueError(f"{row_label} tools[{i}]: must be a JSON object")
        if tool.get("type", "function") != "function":
            raise ValueError(f"{row_label} tools[{i}]: type must be 'function'")
        function = tool.get("function")
        if not isinstance(function, dict):
            raise ValueError(f"{row_label} tools[{i}]: function must be a JSON object")
        name = function.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError(f"{row_label} tools[{i}].function.name must be a non-empty string")
        specs.append(function)
    return specs


def _system_prompt_text(content: Any, row_label: str) -> str:
    """有工具声明时,首条 system 消息并进前缀;只接受文本。"""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts: list[str] = []
        for i, part in enumerate(content):
            if not isinstance(part, dict) or part.get("type") != "text":
                raise ValueError(
                    f"{row_label} system content[{i}]: only text parts are supported with tools"
                )
            texts.append(str(part.get("text", "")))
        return "".join(texts)
    raise ValueError(f"{row_label}: system content must be text when tools are declared")


def loss_mask_bits(loss_mask: Any, count: int) -> list[bool] | None:
    """和 ``messages`` 等长的 0/1 列表。对不齐、或出现 0/1 以外的值时返回 None。

    ``True`` / ``1`` 参与 loss，``False`` / ``0`` 不参与。缺字段和 JSON ``null``
    由调用方当成没有掩码，不要传进这里。
    """
    if not isinstance(loss_mask, list) or len(loss_mask) != count:
        return None
    bits: list[bool] = []
    for bit in loss_mask:
        if bit is True or bit == 1:
            bits.append(True)
        elif bit is False or bit == 0:
            bits.append(False)
        else:
            return None
    return bits


def base_supervision_policy(train_on_what: str) -> str:
    """把平台级 ``follow_loss_mask`` 收成渲染器认的基准策略;其余值原样返回。"""
    return _FOLLOW_LOSS_MASK_BASE if train_on_what == FOLLOW_LOSS_MASK else train_on_what


def require_loss_mask(
    loss_mask: Any, count: int, row_label: str, *, required: bool = False
) -> list[bool] | None:
    """没有掩码时返回 None(``required`` 时改为报错)。有掩码但对不齐时直接报错,不退回 ``train_on_what``。

    ``required`` 对应 ``train_on_what=follow_loss_mask``:整份数据按行掩码决定监督范围,
    缺掩码的行没有任何按行策略可依,直接让预检失败,不静默回落到任务级策略。
    """
    if loss_mask is None:
        if required:
            raise ValueError(
                f"{row_label}: train_on_what=follow_loss_mask requires a loss_mask on every row"
            )
        return None
    bits = loss_mask_bits(loss_mask, count)
    if bits is None:
        raise ValueError(
            f"{row_label}: loss_mask must be a list of 0/1 the same length as messages"
        )
    return bits


def _message_supervised(idx: int, message: dict[str, Any], messages: list[dict[str, Any]], train_on_what: str) -> bool:
    """任务级 ``train_on_what`` 会不会监督这条消息的输出。只覆盖本包暴露的三种。"""
    role = message.get("role")
    is_assistant = role == "assistant"
    is_last = idx == len(messages) - 1
    if train_on_what == "last_assistant_message":
        return is_last and is_assistant
    if train_on_what == "all_assistant_messages":
        return is_assistant
    if train_on_what == "all_messages":
        return True
    raise ValueError(f"unsupported train_on_what: {train_on_what}")


def stamp_message_supervision(
    messages: list[dict[str, Any]],
    original: list[dict[str, Any]],
    bits: list[bool] | None,
    train_on_what: str,
) -> None:
    """给渲染用的每条消息写 ``trainable``，整行改走 ``customized``。

    ``bits`` 来自 ``loss_mask`` 时，它是这一行对话消息的全部决定，不再看
    ``is_copied_context``。没有掩码时，任务级 ``train_on_what`` 照常生效，但
    ``is_copied_context`` 为 true 的消息整段权重为 0，包括 ``reasoning_content``。
    渲染器另加的工具声明不在这两份标记里，仍按任务级策略。首条 system 被并进
    工具前缀时，它的掩码位或拷贝标记落在前缀里的 system 消息上。
    """
    absorbed = messages is not original and bool(original) and original[0].get("role") == "system"
    rest = len(original) - (1 if absorbed else 0)
    prefix_len = len(messages) - rest
    if prefix_len < 0 or (bits is not None and len(bits) != len(original)):
        raise ValueError("loss_mask must be a list of 0/1 the same length as messages")

    def supervised(src: int, idx: int) -> bool:
        if bits is not None:
            return bits[src]
        copied = original[src].get("is_copied_context") is True
        return _message_supervised(idx, messages[idx], messages, train_on_what) and not copied

    for idx, message in enumerate(messages):
        if idx >= prefix_len:
            message["trainable"] = supervised((1 if absorbed else 0) + (idx - prefix_len), idx)
        elif absorbed and idx == 0 and message.get("role") == "system":
            message["trainable"] = supervised(0, idx)
        else:
            message["trainable"] = _message_supervised(idx, message, messages, train_on_what)


def apply_tool_prefix(
    renderer: Any, messages: list[dict[str, Any]], tools: Any, *, row_label: str
) -> list[dict[str, Any]]:
    """把顶层 ``tools`` 变成渲染器的 tool_declare 前缀;没有 tools 原样返回。

    首条 system 消息并进前缀——渲染器把 system + 工具声明渲染成同一个 ``<｜System｜>`` 轮。
    渲染器不支持工具声明时抛 ValueError:预检把它报成这一行的错误,训练里不会静默退化成
    "没有工具"(那正是训练/推理分布不一致的来源)。
    """
    specs = normalize_tools(tools, row_label)
    if not specs:
        return messages
    if messages and messages[0].get("role") == "system":
        system_prompt = _system_prompt_text(messages[0].get("content"), row_label)
        rest = messages[1:]
    else:
        system_prompt = ""
        rest = messages
    create_prefix = getattr(renderer, "create_conversation_prefix_with_tools", None)
    if create_prefix is None:
        raise ValueError(f"{row_label}: this model's renderer does not support tools")
    try:
        prefix = create_prefix(specs, system_prompt=system_prompt)
    except NotImplementedError as exc:
        raise ValueError(f"{row_label}: this model's renderer does not support tools") from exc
    return [*prefix, *rest]


class ReasoningEffortError(Exception):
    """预检已经放过的行,训练时档位和消息对不上。

    数据问题只在预检里以 ``preflight_failed`` 结束。走到这里说明文件或归一化结果和
    预检看到的不一致,是不变量被破坏,调用方按 ``internal_error`` 停任务。
    """


def build_datum(
    example: dict[str, Any],
    renderer: Any,
    max_length: int,
    train_on_what: Any,
    compute: Any = RENDER_TYPES,
) -> Any:
    """经 compute(tinker-cookbook 的 conversation_to_datum)构造一个 Datum。

    行上有 ``reasoning_effort`` 且渲染器能按行切换时,只在这一次渲染里改预算。
    行上有 ``loss_mask`` 时,这一条改走 ``customized``:掩码为 1 的消息整段计 loss,
    为 0 的整段不计。没有掩码但有 ``is_copied_context: true`` 时也改走 ``customized``,
    被标记的消息从任务级 ``train_on_what`` 里剔除。两者同时存在时只认掩码。
    校验的消息已经加上工具声明前缀,和预检交给渲染器的是同一份。
    """
    row = example.get("example_id", "row")
    original = example["messages"]
    messages = apply_tool_prefix(
        renderer,
        original,
        example.get("tools"),
        row_label=row,
    )
    job_mode = example.get("train_on_what")
    if not isinstance(job_mode, str):
        job_mode = getattr(train_on_what, "value", None)
    if not isinstance(job_mode, str):
        job_mode = "all_assistant_messages"
    # loss_mask 只在 train_on_what=follow_loss_mask 下生效:该模式要求每行都带掩码,
    # 基准策略(只管渲染器注入的前缀)收成 all_assistant_messages。其余三种模式一律忽略
    # 行上的 loss_mask(预检会按行计数并告警),避免"写了掩码却按别的策略训"这种半生效状态。
    follow = job_mode == FOLLOW_LOSS_MASK
    job_mode = base_supervision_policy(job_mode)
    bits = require_loss_mask(example.get("loss_mask"), len(original), row, required=True) if follow else None
    copied = any(message.get("is_copied_context") is True for message in original)
    if bits is not None or copied:
        stamp_message_supervision(messages, original, bits, job_mode)
        train_on_what = compute.train_on_what("customized")
    effort = example.get("reasoning_effort")
    check = getattr(renderer, "check_row_reasoning_effort", None)
    scope = getattr(renderer, "reasoning_effort_scope", None)
    applies_row_effort = callable(scope)
    if effort is not None and callable(check):
        try:
            check(effort, messages)
        except ValueError as exc:
            raise ReasoningEffortError(f"{row}: {exc}") from exc
    if effort is not None and applies_row_effort:
        with scope(effort):
            return compute.conversation_to_datum(messages, renderer, max_length, train_on_what)
    return compute.conversation_to_datum(messages, renderer, max_length, train_on_what)


_EFFORT_BUDGETS = {50: "low", 75: "high", 100: "max"}

def reasoning_effort_label(value: str | int) -> str:
    """具名预算统一使用该渲染库的档位名，其他预算保留十进制。"""
    return _EFFORT_BUDGETS.get(value, str(value)) if type(value) is int else value


def renderer_reasoning_effort(renderer: Any) -> str | None:
    """返回渲染器的默认思考档位；没有该能力时返回 None。"""
    if getattr(renderer, "enable_thinking", True) is False:
        return "none"
    if not hasattr(renderer, "reasoning_effort"):
        return None
    effort = renderer.reasoning_effort
    if effort is None:
        return "none"
    return str(reasoning_effort_label(effort)).strip().lower()


def supports_row_reasoning_effort(renderer: Any) -> bool:
    return callable(getattr(renderer, "reasoning_effort_scope", None))


def declared_reasoning_effort(row: dict[str, Any]) -> str | int | None:
    """解析行与模板参数中的思考档位，拒绝冲突声明。"""
    values: list[Any] = [row.get("reasoning_effort")]
    kwargs = row.get("chat_template_kwargs")
    if isinstance(kwargs, dict):
        values.append(kwargs.get("reasoning_effort"))
        mode = kwargs.get("thinking_mode")
        if mode is not None:
            if not isinstance(mode, str) or mode.strip().lower() not in ("chat", "thinking"):
                raise ValueError(f"thinking_mode must be chat or thinking, got {mode!r}")
            if mode.strip().lower() == "chat":
                values.append("none")
    seen: list[str | int] = []
    for v in values:
        if v is None:
            continue
        if type(v) is int:
            parsed = _EFFORT_BUDGETS.get(v, v)
        elif isinstance(v, str) and v.strip():
            parsed = v.strip().lower()
        else:
            raise ValueError(f"reasoning_effort must be a non-empty string, got {v!r}")
        if parsed not in seen:
            seen.append(parsed)
    if len(seen) > 1:
        raise ValueError(f"reasoning_effort is inconsistent across the row: {seen}")
    return seen[0] if seen else None

class RowInvalidError(ValueError):
    """这一行数据本身不合法（结构、字段类型）：422 row_invalid，原因给用户看。"""

def reasoning_effort_scope(renderer: Any, effort: str | int | None, messages: list[dict[str, Any]]) -> Any:
    """行上声明的 reasoning_effort：渲染器能按行切换就切换；不能切换时只接受与渲染器默认档一致的值。

    与训练包 preflight 同口径：固定档位的渲染器遇到不一致的声明，训练会拒绝这一行，预览也拒绝，
    不静默忽略。返回 reasoning_effort_scope 的上下文管理器（或 nullcontext）。
    """
    from contextlib import nullcontext

    if effort is None:
        return nullcontext()
    check = getattr(renderer, "check_row_reasoning_effort", None)
    if callable(check):
        check(effort, messages)
    scope = getattr(renderer, "reasoning_effort_scope", None)
    if callable(scope):
        return scope(effort)
    if not isinstance(effort, str):
        raise RowInvalidError(f"reasoning_effort must be a non-empty string, got {effort!r}")
    fixed = renderer_reasoning_effort(renderer)
    if fixed is not None and fixed != effort:
        raise RowInvalidError(f"reasoning_effort={effort} does not match the effort {fixed} this model trains with")
    return nullcontext()
