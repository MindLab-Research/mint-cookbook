#!/usr/bin/env python3
"""
从 VitaBench 评测结果 JSON（Results）中导出 reward==1 的轨迹为 SFT 训练数据。

用法：
  uv run python build_sft_from_eval.py \\
    --inputs data/v5_skeleton/eval_runs/*.json \\
    --output-sft-with-tools data/sft_outputs/v5.with_system_tools_v1.jsonl \\
    --sft-source-label delivery_synth_v5 \\
    --language chinese

多版本合并（多输入自动聚合 reward==1）：
  uv run python build_sft_from_eval.py \\
    --inputs \\
      data/v1_early_295/eval_runs/*.json \\
      data/v2_recipe_350/eval_runs/*.json \\
      data/v3_gap_252/eval_runs/*.json \\
    --output-sft-with-tools data/sft_outputs/delivery_synth_all.with_system_tools_v1.jsonl \\
    --sft-source-label delivery_synth_all \\
    --language chinese

no-reasoning 数据（剥离 reasoning_content；可与 --require-reasoning 同用：先按有无
CoT 筛选，再剥离）：
  uv run python build_sft_from_eval.py \\
    --inputs data/ota_v5/eval_runs/*.json \\
    --output-sft-with-tools data/sft_outputs/ota_v5_no_reasoning.with_system_tools.jsonl \\
    --sft-source-label ota_synth_v5_no_reasoning \\
    --strip-reasoning --language chinese

输出格式：vitabench_sft_assistant_view_with_system_tools_v1
  含 system prompt（agent policy + 任务时间）、tools（从 task.environment 动态重建）、
  tool_choice、sft_source_label、sft_rejection_sampling，与旧版训练数据格式完全对齐。
  顶层有 messages(list) + tools，可被 GLM5.1 SFT 训练脚本直接读取。

注意：需在 experiments/vitabench/data/vitabench-synth/ 目录下执行。
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Optional

from vita.data_model.message import (
    AssistantMessage,
    MultiToolMessage,
    SystemMessage,
    ToolMessage,
    UserMessage,
)
from vita.data_model.simulation import Results, SimulationRun
from vita.data_model.tasks import Task
from vita.metrics.agent_metrics import is_successful
from vita.registry import registry
from vita.utils.utils import get_weekday

def _extract_reasoning(raw_data: Optional[dict]) -> Optional[str]:
    """从 LLM 原始响应中提取思维链（助手与用户模拟器共用同一套字段约定）。

    内联自 vita.utils.simulation_timeline._extract_reasoning：该模块只存在于某个
    vita 魔改副本，当前锁定的官方上游 vita（pyproject 钉死的 commit）里没有它。
    函数本身是纯字段提取，无外部依赖，内联可让脚本在锁定环境下直接 uv run。
    """
    if not isinstance(raw_data, dict):
        return None
    msg = raw_data.get("message")
    for key in ("reasoning_content", "reasoning"):
        v = raw_data.get(key)
        if isinstance(v, str) and v.strip():
            return v
        if isinstance(msg, dict):
            v2 = msg.get(key)
            if isinstance(v2, str) and v2.strip():
                return v2
    return None


def _expand_inputs(paths: list[str]) -> list[Path]:
    out: list[Path] = []
    for p in paths:
        path = Path(p)
        if any(ch in p for ch in "*?[]"):
            from glob import glob

            out.extend(Path(x) for x in sorted(glob(p, recursive=True)))
        elif path.is_dir():
            out.extend(sorted(path.rglob("*.json")))
        elif path.is_file():
            out.append(path)
    # 去重保持顺序
    seen: set[str] = set()
    uniq: list[Path] = []
    for f in out:
        s = str(f.resolve())
        if s not in seen:
            seen.add(s)
            uniq.append(f)
    return uniq


# task_category / sub_type are NOT part of the vita Task schema, so they are
# stripped when a synth task is injected into the benchmark and never survive in
# the eval result JSON. Recover them from the generation-stage sidecar that sits
# next to the eval file (<VERSION>/eval_input/feasible_tasks.json), keyed by
# task_id. Used only to annotate SFT metadata — never touches messages/tools.
_SUBTYPE_SIDECAR_CACHE: dict[str, dict[str, tuple[Optional[str], Optional[str]]]] = {}


def _subtype_map_for_eval(eval_path: Path) -> dict[str, tuple[Optional[str], Optional[str]]]:
    key = str(eval_path.resolve())
    if key in _SUBTYPE_SIDECAR_CACHE:
        return _SUBTYPE_SIDECAR_CACHE[key]
    merged: dict[str, tuple[Optional[str], Optional[str]]] = {}
    version_dir = eval_path.parent.parent  # <VERSION>/eval_runs/x.json -> <VERSION>
    sidecar = version_dir / "eval_input" / "feasible_tasks.json"
    if sidecar.exists():
        try:
            tasks = json.loads(sidecar.read_text(encoding="utf-8"))
        except Exception:
            tasks = []
        for t in tasks if isinstance(tasks, list) else []:
            if isinstance(t, dict) and t.get("id"):
                merged[t["id"]] = (t.get("task_category"), t.get("sub_type"))
    _SUBTYPE_SIDECAR_CACHE[key] = merged
    return merged


def _stable_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _hash_dict(obj: Any) -> str:
    return hashlib.sha1(_stable_json(obj).encode("utf-8")).hexdigest()


def _task_domain(results: Results, task: Optional[Task]) -> str:
    if task is not None:
        return task.domain
    return results.info.environment_info.domain_name


def _environment_for_task(results: Results, task: Optional[Task], language: str):
    domain = _task_domain(results, task)
    environment = task.environment if task is not None else {}
    if "," in domain:
        from vita.environment.environment import get_cross_environment

        return get_cross_environment(domain, environment, language)
    env_ctor = registry.get_env_constructor(domain)
    return env_ctor(environment, language)


def _system_prompt_for_task(results: Results, task: Optional[Task], language: str) -> str:
    with _without_policy_append_file():
        env = _environment_for_task(results, task, language)
    time = getattr(getattr(env, "tools", None), "db", None).time
    rendered_time = f"{time} {get_weekday(time, language)}" if time is not None else None
    if rendered_time is None:
        from vita.utils.utils import get_now

        rendered_time = get_now("%Y-%m-%d %H:%M:%S")
    return env.get_policy().format(time=rendered_time)


@contextlib.contextmanager
def _without_policy_append_file():
    """导出 SFT 时屏蔽合成期注入的 specialty/guided prompt 追加文件。

    合成评测跑批常设 VITA_AGENT_POLICY_APPEND_FILE 把 specialty action ledger
    追加进 agent policy（见 sft_data_version_registry_cn.md 的 v5 生成记录）。
    若导出 system prompt 时仍带这个 append，训练数据的 system 就和干净基线
    policy 不一致，造成 train/eval prompt 漂移。这里临时摘掉该环境变量，确保
    导出的 system prompt 始终是干净基线 policy，结束后恢复。
    """
    append_file = os.environ.pop("VITA_AGENT_POLICY_APPEND_FILE", None)
    try:
        yield
    finally:
        if append_file is not None:
            os.environ["VITA_AGENT_POLICY_APPEND_FILE"] = append_file


def _tool_call_openai(tc: Any, arguments_as_json_string: bool) -> dict[str, Any]:
    arguments: Any = tc.arguments
    if arguments_as_json_string:
        arguments = json.dumps(arguments, ensure_ascii=False)
    return {
        "id": tc.id,
        "type": "function",
        "function": {
            "name": tc.name,
            "arguments": arguments,
        },
    }


def _message_has_reasoning(message: AssistantMessage) -> bool:
    return bool(_extract_reasoning(message.raw_data if isinstance(message.raw_data, dict) else None))


def _assistant_reasoning(message: AssistantMessage) -> str:
    return _extract_reasoning(message.raw_data if isinstance(message.raw_data, dict) else None) or ""


def assistant_messages_openai_style(
    simulation: SimulationRun,
    include_reasoning: bool = True,
    strip_raw: bool = True,
) -> list[dict[str, Any]]:
    """
    将 SimulationRun.messages 转为 assistant 在环境中可见的对话序列（OpenAI Chat 兼容字段）。
    User/Tool/System 原样保留顺序；Assistant 附加 reasoning_content（若存在且 include_reasoning）。
    """
    rows: list[dict[str, Any]] = []
    for msg in simulation.messages:
        if isinstance(msg, SystemMessage):
            rows.append({"role": "system", "content": msg.content})
        elif isinstance(msg, UserMessage):
            u: dict[str, Any] = {"role": "user", "content": msg.content}
            if msg.tool_calls:
                u["tool_calls"] = [tc.model_dump() for tc in msg.tool_calls]
            if not strip_raw and msg.raw_data is not None:
                u["raw_data"] = msg.raw_data
            rows.append(u)
        elif isinstance(msg, AssistantMessage):
            a: dict[str, Any] = {"role": "assistant", "content": msg.content}
            if msg.tool_calls:
                a["tool_calls"] = [_tool_call_openai(tc, arguments_as_json_string=True) for tc in msg.tool_calls]
            if include_reasoning:
                r = _assistant_reasoning(msg)
                if r:
                    a["reasoning_content"] = r
            if not strip_raw and msg.raw_data is not None:
                a["raw_data"] = msg.raw_data
            rows.append(a)
        elif isinstance(msg, ToolMessage):
            rows.append(
                {
                    "role": "tool",
                    "tool_call_id": msg.id,
                    "name": msg.name,
                    "content": msg.content,
                    "error": msg.error,
                }
            )
        elif isinstance(msg, MultiToolMessage):
            for tm in msg.tool_messages:
                rows.append(
                    {
                        "role": "tool",
                        "tool_call_id": tm.id,
                        "name": tm.name,
                        "content": tm.content,
                        "error": tm.error,
                    }
                )
    return rows


def simulation_has_assistant_reasoning(sim: SimulationRun) -> bool:
    for msg in sim.messages:
        if isinstance(msg, AssistantMessage):
            if _message_has_reasoning(msg):
                return True
    return False


def _tools_for_task(results: Results, task: Optional[Task], language: str) -> list[dict[str, Any]]:
    if task is None:
        return []
    try:
        env = _environment_for_task(results, task, language)
        return [tool.openai_schema for tool in sorted(env.get_tools(), key=lambda t: t.name)]
    except Exception as e:
        print(f"[warn] 无法为 task_id={getattr(task, 'id', None)} 构建 tools schema: {e}", file=sys.stderr)
        return []


def process_files(
    files: Iterable[Path],
    output_sft_with_tools: Optional[Path],
    print_report: bool,
    require_reasoning: bool,
    include_tools: bool,
    language: str,
    sft_source_label: str = "",
    strip_reasoning: bool = False,
) -> None:
    # model -> [total, success, success_with_reasoning]
    stats: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])

    out_sft_tools_fp = open(output_sft_with_tools, "w", encoding="utf-8") if output_sft_with_tools else None
    try:
        for fp in files:
            try:
                text = fp.read_text(encoding="utf-8")
                results = Results.model_validate_json(text)
            except Exception as e:
                print(f"[skip] 无法解析 {fp}: {e}", file=sys.stderr)
                continue

            agent_llm = results.info.agent_info.llm or ""
            tasks_by_id = {task.id: task for task in results.tasks}
            subtype_map = _subtype_map_for_eval(fp)
            tools_cache: dict[tuple[str, str], list[dict[str, Any]]] = {}
            for sim in results.simulations:
                stats[agent_llm][0] += 1
                reward = sim.reward_info.reward if sim.reward_info else -1.0
                ok = is_successful(reward)
                if ok:
                    stats[agent_llm][1] += 1
                    if simulation_has_assistant_reasoning(sim):
                        stats[agent_llm][2] += 1

                if not ok:
                    continue
                if require_reasoning and not simulation_has_assistant_reasoning(sim):
                    continue

                base_record = {
                    "source_file": str(fp.resolve()),
                    "simulation_id": sim.id,
                    "task_id": sim.task_id,
                    "trial": sim.trial,
                    "seed": sim.seed,
                    "agent_llm": agent_llm,
                    "reward": reward,
                    "termination_reason": str(sim.termination_reason),
                    "has_assistant_reasoning": False if strip_reasoning else simulation_has_assistant_reasoning(sim),
                    "task_category": subtype_map.get(sim.task_id, (None, None))[0],
                    "sub_type": subtype_map.get(sim.task_id, (None, None))[1],
                }
                if out_sft_tools_fp:
                    task = tasks_by_id.get(sim.task_id)
                    tools: list[dict[str, Any]] = []
                    if include_tools and task is not None:
                        cache_key = (task.domain, _hash_dict(task.environment))
                        if cache_key not in tools_cache:
                            tools_cache[cache_key] = _tools_for_task(results, task, language)
                        tools = tools_cache[cache_key]
                    sft_messages = assistant_messages_openai_style(sim, include_reasoning=not strip_reasoning)
                    sys_content = _system_prompt_for_task(results, task, language)
                    msgs = [{"role": "system", "content": sys_content}, *sft_messages]
                    tc_count = sum(1 for m in msgs if m.get("role") == "assistant" and m.get("tool_calls"))
                    record = {
                        **base_record,
                        "schema_version": "vitabench_sft_assistant_view_with_system_tools_v1",
                        "tools": tools,
                        "tool_choice": "auto" if tools else None,
                        "sft_source_label": sft_source_label,
                        "sft_rejection_sampling": {
                            "accepted": True,
                            "reward_filter": "reward == 1",
                            "max_step_filter": None,
                            "length_filter": None,
                            "original_message_count": len(msgs),
                            "original_tool_call_count": tc_count,
                            "original_termination_reason": str(sim.termination_reason).replace("TerminationReason.", "").lower(),
                        },
                        "messages": msgs,
                    }
                    out_sft_tools_fp.write(json.dumps(record, ensure_ascii=False) + "\n")
    finally:
        if out_sft_tools_fp:
            out_sft_tools_fp.close()

    if not print_report:
        return

    def rate(num: int, den: int) -> float:
        return float(num) / den if den else 0.0

    print("=== 按 agent 模型：总条数 / 成功(reward==1) / 成功率 / 成功样本中带助手思维链条数 ===")
    for model in sorted(stats.keys()):
        t, s, swr = stats[model]
        print(f"  {model!r}: total={t} success={s} acc={rate(s, t):.4f} with_reasoning={swr}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        help="评测结果 JSON 路径，支持 glob 与目录（递归 *.json）。多输入会聚合 reward==1。",
    )
    parser.add_argument(
        "--output-sft-with-tools",
        type=str,
        default=None,
        help="输出 with_system_tools_v1 格式 JSONL；含 system prompt、tools、tool_choice、"
        "sft_rejection_sampling，顶层 messages(list)+tools 可被 GLM5.1 SFT 训练脚本直接读取。",
    )
    parser.add_argument(
        "--sft-source-label",
        type=str,
        default="",
        help="写入 sft_source_label 字段的标签（如 delivery_synth_v5），用于多数据源混合时区分来源",
    )
    parser.add_argument(
        "--require-reasoning",
        action="store_true",
        help="仅导出至少含一条助手 reasoning 的成功轨迹（用于只要「有思维链」的 SFT）",
    )
    parser.add_argument(
        "--strip-reasoning",
        action="store_true",
        help="导出时剔除每条 assistant 的 reasoning_content，产出 no-reasoning SFT 数据"
        "（与 sft_data_version_registry_cn.md v5 配方一致；可与 --require-reasoning 同用：先按有无 CoT 筛选，再剥离）。"
        "剥离后 has_assistant_reasoning 记为 false。",
    )
    parser.add_argument(
        "--no-tools",
        action="store_true",
        help="不构建/写入工具 schema（默认从 task.environment 动态重建并写入 tools）",
    )
    parser.add_argument(
        "--language",
        choices=["chinese", "english"],
        default="chinese",
        help="用于重建 VitaBench 运行时 system prompt 和工具 schema 的语言。默认 chinese。",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="不打印统计报表（仍会按 --output-sft-with-tools 写出轨迹）",
    )
    args = parser.parse_args()

    files = _expand_inputs(args.inputs)
    if not files:
        print("未找到任何 JSON 文件。", file=sys.stderr)
        sys.exit(1)

    out_sft_with_tools_path = Path(args.output_sft_with_tools) if args.output_sft_with_tools else None

    process_files(
        files,
        output_sft_with_tools=out_sft_with_tools_path,
        print_report=not args.quiet,
        require_reasoning=args.require_reasoning,
        include_tools=not args.no_tools,
        language=args.language,
        sft_source_label=args.sft_source_label,
        strip_reasoning=args.strip_reasoning,
    )


if __name__ == "__main__":
    main()

