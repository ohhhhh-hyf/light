"""待办绝对时间转换 Agent（Fast-Path + LLM + 确定性工具）。

1. fast_extract：基于 fast_path 规则库，毫秒级解析 85%+ 高频表达；
2. llm_extract_pending：仅对未命中项批量调用 LLM 提取 IR；
3. resolve_deadlines：确定性工具根据 meeting_start_time 计算绝对时间。

不依赖 LangGraph；运行时入口为 ``run_deadline_agent``。
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, List, Optional, Protocol, Sequence

from .config import DEFAULT_TIMEZONE
from .fast_path import try_fast_extract
from .llm import CalendarLLM
from .models import DeadlineIR, ExtractionResponse, ResolvedDeadline
from .prompts import build_extraction_user_prompt, select_extraction_system_prompt
from .tool import resolve_deadlines

logger = logging.getLogger("agentflow")


class CalendarLLMProtocol(Protocol):
    """calendar 只需要一个批量 JSON 调用接口。"""

    async def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> Dict[str, Any]: ...


def _ambiguous_ir(index: int, raw: str, reason: str) -> DeadlineIR:
    return DeadlineIR(
        index=index,
        raw=raw,
        status="ambiguous",
        reason=reason,
    )


async def _llm_extract_pending(
    pending_items: List[Dict[str, Any]],
    client: Optional[CalendarLLMProtocol] = None,
    lang: str = "zh",
) -> Dict[int, DeadlineIR]:
    """仅向 LLM 提交未命中规则的项进行批提取（lang 选择中/英文 System Prompt）。"""
    if not pending_items:
        return {}

    llm = client or CalendarLLM()
    last_error = ""
    is_en = (lang or "zh").strip().lower().startswith("en")

    for attempt in range(2):
        user_prompt = build_extraction_user_prompt(pending_items, lang=lang)
        if attempt:
            if is_en:
                user_prompt += (
                    f"\n\nNote: the previous parse failed validation: {last_error}\n"
                    "Output strictly valid JSON; items' index must match the input."
                )
            else:
                user_prompt += (
                    f"\n\n注意：上一次解析未通过校验：{last_error}\n"
                    "请严格输出合法 JSON，items 的 index 必须与输入一致。"
                )
        try:
            payload = await llm.chat_json(
                select_extraction_system_prompt(lang),
                user_prompt,
            )
            resp = ExtractionResponse.model_validate(payload)
            by_index: Dict[int, DeadlineIR] = {}
            for ir in resp.items:
                by_index[ir.index] = ir

            missing = [item["index"] for item in pending_items if item["index"] not in by_index]
            if missing:
                raise ValueError(f"缺少输入项对应的 index：{missing}")

            # 纠正 raw 为原始文本（防止模型篡改原文）
            for item in pending_items:
                idx = item["index"]
                by_index[idx] = by_index[idx].model_copy(update={"raw": item["text"]})
            return by_index

        except Exception as exc:  # noqa: BLE001
            last_error = str(exc)

    # 重试仍失败：逐条构建 ambiguous 兜底，防止中断批流程
    fallback_map: Dict[int, DeadlineIR] = {}
    for item in pending_items:
        idx = item["index"]
        fallback_map[idx] = _ambiguous_ir(
            index=idx,
            raw=item["text"],
            reason=f"deadline extraction failed: {last_error}",
        )
    return fallback_map


async def extract_irs(
    texts: Sequence[str],
    client: Optional[CalendarLLMProtocol] = None,
    use_fast_path: bool = True,
    lang: str = "zh",
) -> List[DeadlineIR]:
    """两阶段混合提取 IR：Fast-Path 快路径优先，复杂表达降级给 LLM（lang 选择双语 Prompt）。"""
    raw_texts = [str(t or "").strip() for t in texts]
    total_count = len(raw_texts)
    if total_count == 0:
        return []

    resolved_irs: Dict[int, DeadlineIR] = {}
    pending_items: List[Dict[str, Any]] = []

    for index, text in enumerate(raw_texts):
        if not text:
            resolved_irs[index] = DeadlineIR(index=index, raw=text, status="none")
            continue

        if use_fast_path:
            fast_ir = try_fast_extract(index, text)
            if fast_ir is not None:
                resolved_irs[index] = fast_ir
                continue

        pending_items.append({"index": index, "text": text})

    # 若存在需要 LLM 解析的复杂项
    if pending_items:
        llm_irs = await _llm_extract_pending(pending_items, client, lang=lang)
        resolved_irs.update(llm_irs)

    # 按照原本顺序组装结果
    return [resolved_irs[i] for i in range(total_count)]


async def run_deadline_agent(
    meeting_start_time: str,
    texts: Sequence[str],
    timezone: str = DEFAULT_TIMEZONE,
    client: Optional[CalendarLLMProtocol] = None,
    use_fast_path: bool = True,
    lang: str = "zh",
) -> Dict[str, Any]:
    """执行待办绝对时间推导，返回 results 与 error。"""
    try:
        irs = await extract_irs(texts=texts, client=client, use_fast_path=use_fast_path, lang=lang)
        resolved = resolve_deadlines(
            meeting_start=meeting_start_time,
            irs=irs,
            timezone=timezone,
        )
        return {
            "meeting_start_time": meeting_start_time,
            "timezone": timezone,
            "results": [r.model_dump() for r in resolved],
            "error": None,
        }
    except Exception as exc:
        logger.error(f"run_deadline_agent failed: {exc}", exc_info=True)
        return {
            "meeting_start_time": meeting_start_time,
            "timezone": timezone,
            "results": [],
            "error": str(exc),
        }


def run_deadline_agent_sync(
    meeting_start_time: str,
    texts: Sequence[str],
    timezone: str = DEFAULT_TIMEZONE,
    client: Optional[CalendarLLMProtocol] = None,
    use_fast_path: bool = True,
) -> Dict[str, Any]:
    """同步入口，方便 CLI 和业务同步服务直接调用。"""
    return asyncio.run(
        run_deadline_agent(
            meeting_start_time=meeting_start_time,
            texts=texts,
            timezone=timezone,
            client=client,
            use_fast_path=use_fast_path,
        )
    )


__all__ = [
    "CalendarLLMProtocol",
    "extract_irs",
    "run_deadline_agent",
    "run_deadline_agent_sync",
]
