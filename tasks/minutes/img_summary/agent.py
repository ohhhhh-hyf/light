"""tasks/minutes/img_summary/agent.py -- 图片纪要端到端编排 Agent.

流程 (2026-12 去 N 版, 纯文本流式输出协议, 无缓存):
解路径 → VLM 图片理解(一次调用产出 ocr + understanding; 无效图 0 次 LLM)
→ LLM 纯文本直出 (分点数量由 System 约束自主裁量, 代码不再传任何点数)
→ 代码解析 + 宽护栏验收(points[:10]) → done 帧/同步响应携带完整契约。

设计原则: 算术归代码、语义归模型 (点数裁量完全归模型);
所有失败路径都是降级而非报错中断; 失效图片与正常图片返回完全同 schema
(doc/status/summary/points); 与 minutes/actions 一致: 每次请求真实执行, 无进程内缓存。
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from pathlib import Path
from typing import Any, AsyncIterator

from infra.llm.client import LLMClient
from . import relevance
from .postprocess import enforce_output, fallback_parse, parse_model_output
from .prompts import build_user_message, select_system_prompt
from .textutil import count_context_chars, detect_lang, normalize_lang
from .vlm import understand_image

logger = logging.getLogger("img_summary")

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[3] / "data"

FALLBACK_SUMMARY = "无有效内容，未生成图片总结"
LLM_MAX_RETRIES = 1          # 写死: 不合格输出救一次
LLM_MAX_TOKENS = 800         # 写死: 覆盖总结+10点宽护栏的充足上界 (不再随 k 缩放)


def _fallback(doc: str) -> dict[str, Any]:
    """兜底固定返回 (与正常输出同 schema, 代码直出, 0 次 LLM)."""
    return {
        "doc": doc,
        "status": "no_valid_content",
        "summary": FALLBACK_SUMMARY,
        "points": [],
    }


def _item_to_model_text(item: dict[str, Any]) -> str:
    """兜底/异常路径的单帧 chunk 文本: 与模型纯文本协议同构 (总结行+编号行)."""
    lines = [item.get("summary", "")]
    for i, p in enumerate(item.get("points") or [], 1):
        lines.append(f"{i}. {p}")
    return "\n".join(lines)


def _resolve_lang(lang: str) -> str:
    """目标语种: 只认请求 lang, 非法/未传一律 zh (不再由上下文推断)."""
    return normalize_lang(lang)


def _final_item(doc: str, payload: dict[str, Any]) -> dict[str, Any]:
    """解析结果 → 宽护栏验收(仅极端点数) → 响应契约项."""
    final = enforce_output(payload)
    return {"doc": doc, "status": "success", "summary": final["summary"], "points": final["points"]}


# ── 共享准备段: 解路径 → VLM 理解 → 预算 ────────────────────────────────


async def _prepare(
    *,
    doc: str,
    user_id: str,
    request_id: str,
    context: str,
    lang: str,
    ) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """返回 (终止项 | None, 准备状态).

    终止项非 None: 流程到此为止 (doc_not_found / 兜底), 直接以该项为最终结果。
    """
    uid = user_id or "default"
    target_lang = _resolve_lang(lang)

    # [1] 解析图片路径 (与议题图片逻辑一致)
    from tasks.minutes.agent import resolve_image_doc_path

    image_path = resolve_image_doc_path(user_id=uid, name=doc)
    if not image_path or not image_path.is_file():
        return {
            "doc": doc,
            "status": "doc_not_found",
            "summary": "图片文件不存在，未生成图片总结",
            "points": [],
        }, {}

    # [2] VLM 图片理解 (同步请求放线程池, 避免阻塞事件循环)
    result = await asyncio.to_thread(understand_image, image_path, target_lang)
    if not result.ok:
        logger.info(
            "[IMG_SUMMARY] user=%s req=%s doc=%s status=no_valid_content "
            "fail_type=%s cost=%.2fs",
            uid, request_id, doc, result.fail_type, result.elapsed,
        )
        return _fallback(doc), {}

    # [3] 准备状态: 素材 + 记账字段 (O/C 仅日志与注入句厚度判定, 不进任何公式)
    prep = {
        "understanding": result.understanding,
        "ocr_text": result.ocr_text,
        "valid_chars": result.valid_chars,      # O (日志/验收用, 不进公式)
        "context_chars": count_context_chars(context),   # C (日志用)
        "target_lang": target_lang,
        "vlm_cost": result.elapsed,
    }
    return None, prep


# ── 同步路径: 一次性拿全文 → 解析 ────────────────────────────────────────


async def _call_llm_full(
    client: LLMClient,
    system_prompt: str,
    user_message: str,
    max_tokens: int = LLM_MAX_TOKENS,
) -> str:
    """单次 LLM 调用拿全文 (异常返回空串, 由上层重试/降级)."""
    try:
        raw = await client.text(
            system_prompt=system_prompt,
            user_prompt=user_message,
            max_tokens=max_tokens,
        )
        return raw if isinstance(raw, str) else str(raw)
    except Exception as exc:
        logger.warning("[IMG_SUMMARY] llm_call_error err=%s", exc)
        return ""


def _quality_ok(payload: dict[str, Any] | None, target_lang: str) -> bool:
    """解析质量判定: 非空 + 语种正确."""
    if not payload or not payload.get("summary"):
        return False
    return detect_lang(payload["summary"]) == target_lang


def _retry_feedback(user_message: str) -> str:
    return (
        user_message
        + "\n\n【重试反馈】上一次输出不合格（总结为空 / 语种与要求不符）。"
        "请严格按输出格式直接输出纯文本内容。"
    )


async def generate_image_summary(
    *,
    doc: str,
    transcript: str = "",
    lang: str = "zh",
    user_id: str = "default",
    request_id: str = "",
    llm_client: LLMClient | None = None,
) -> dict[str, Any]:
    """单张图片纪要生成 (同步路径), 返回 {doc, status, summary, points}."""
    start = time.perf_counter()
    uid = user_id or "default"
    req_id = request_id or "-"
    client = llm_client or LLMClient()
    context = (transcript or "").strip()

    terminal, prep = await _prepare(
        doc=doc, user_id=uid, request_id=req_id, context=context, lang=lang,
    )
    if terminal is not None:
        return terminal
    system_prompt = select_system_prompt(prep["target_lang"])

    # 相关性门控: 空上下文短路免 embed; 否则 judge (失败 fail-safe 落 no_context)
    if not context:
        branch, gate_sim = "no_context", None
    else:
        gate = await asyncio.to_thread(
            relevance.judge, prep["understanding"], prep["ocr_text"], context,
        )
        branch, gate_sim = gate.branch, gate.sim

    # 单次 LLM → 解析 (不合格重试 1 次 → 降级切分); 不传分支上下文物理隔离
    user_message = build_user_message(
        prep["understanding"], prep["ocr_text"],
        context if branch == "related" else "",
        prep["target_lang"], scope=branch,
    )
    raw_text = await _call_llm_full(client, system_prompt, user_message)
    payload = parse_model_output(raw_text) if raw_text else None

    if not _quality_ok(payload, prep["target_lang"]) and LLM_MAX_RETRIES > 0:
        raw_text = await _call_llm_full(client, system_prompt, _retry_feedback(user_message))
        payload = parse_model_output(raw_text) if raw_text else None

    if payload is None:
        if not raw_text.strip():
            raise RuntimeError("LLM 调用失败, 无法生成图片纪要")
        # 降级: 纯文本切分, 内容不丢失
        payload = fallback_parse(raw_text)
        logger.warning(
            "[IMG_SUMMARY] user=%s req=%s doc=%s degraded=text_fallback O=%d",
            uid, req_id, doc, prep["valid_chars"],
        )

    resp = _final_item(doc, payload)
    cost = round(time.perf_counter() - start, 2)
    logger.info(
        "[IMG_SUMMARY] user=%s req=%s doc=%s O=%d C=%d lang=%s "
        "summary_chars=%d points=%d status=success cost=%.2fs branch=%s gate_sim=%s",
        uid, req_id, doc, prep["valid_chars"], prep["context_chars"], prep["target_lang"],
        len(resp["summary"]), len(resp["points"]), cost, branch, gate_sim,
    )
    return resp


# ── 流式路径: 逐 token 真流式 ────────────────────────────────────────────


async def _stream_llm_tokens(
    client: LLMClient,
    system_prompt: str,
    user_message: str,
    max_tokens: int = LLM_MAX_TOKENS,
) -> AsyncIterator[str]:
    """LLM 真流式: 逐 token 产出 (异常时已产出部分照常下发, 由上层降级收尾)."""
    async for token in client.stream_text(
        system_prompt=system_prompt,
        user_prompt=user_message,
        max_tokens=max_tokens,
    ):
        yield token


async def stream_image_summary(
    *,
    doc: str,
    transcript: str = "",
    lang: str = "zh",
    user_id: str = "default",
    request_id: str = "",
    llm_client: LLMClient | None = None,
) -> AsyncIterator[tuple[str, dict[str, Any] | None]]:
    """单图流式生成: 逐 token 产出 (chunk_text, 最终契约项).

    - LLM 热路径: 每个 yield 的 chunk_text 是模型原始 token (真流式);
    - 终止路径 (doc_not_found / 兜底): 单帧 chunk_text 为同构纯文本;
    - 结束时 yield ("", item) 作为终结帧。
    """
    start = time.perf_counter()
    uid = user_id or "default"
    req_id = request_id or "-"
    client = llm_client or LLMClient()
    context = (transcript or "").strip()

    terminal, prep = await _prepare(
        doc=doc, user_id=uid, request_id=req_id, context=context, lang=lang,
    )
    if terminal is not None:
        yield _item_to_model_text(terminal), terminal
        return

    system_prompt = select_system_prompt(prep["target_lang"])

    # 相关性门控: 空上下文短路免 embed; 否则 judge (失败 fail-safe 落 no_context)
    if not context:
        branch, gate_sim = "no_context", None
    else:
        gate = await asyncio.to_thread(
            relevance.judge, prep["understanding"], prep["ocr_text"], context,
        )
        branch, gate_sim = gate.branch, gate.sim

    # 不传分支上下文物理隔离
    user_message = build_user_message(
        prep["understanding"], prep["ocr_text"],
        context if branch == "related" else "",
        prep["target_lang"], scope=branch,
    )

    # 真流式: token 到一个发一个, 全文累积
    parts: list[str] = []
    try:
        async for token in _stream_llm_tokens(client, system_prompt, user_message):
            parts.append(token)
            yield token, None
    except Exception as exc:
        logger.warning("[IMG_SUMMARY] user=%s req=%s doc=%s stream_error err=%s", uid, req_id, doc, exc)
        if not parts:
            raise RuntimeError(f"LLM 流式调用失败: {exc}") from exc
        # 已有部分内容: 尽力降级收尾

    raw_text = "".join(parts)
    payload = parse_model_output(raw_text) if raw_text else None

    if not _quality_ok(payload, prep["target_lang"]) and LLM_MAX_RETRIES > 0:
        parts2: list[str] = []
        try:
            async for token in _stream_llm_tokens(
                client, system_prompt, _retry_feedback(user_message)
            ):
                parts2.append(token)
                yield token, None
        except Exception as exc:
            logger.warning("[IMG_SUMMARY] user=%s req=%s doc=%s stream_retry_error err=%s", uid, req_id, doc, exc)
        raw_text = "".join(parts2) or raw_text
        payload = parse_model_output(raw_text) if raw_text else None

    if payload is None:
        if not raw_text.strip():
            raise RuntimeError("LLM 调用失败, 无法生成图片纪要")
        payload = fallback_parse(raw_text)
        logger.warning(
            "[IMG_SUMMARY] user=%s req=%s doc=%s degraded=text_fallback O=%d",
            uid, req_id, doc, prep["valid_chars"],
        )

    resp = _final_item(doc, payload)
    cost = round(time.perf_counter() - start, 2)
    logger.info(
        "[IMG_SUMMARY] user=%s req=%s doc=%s O=%d C=%d lang=%s "
        "summary_chars=%d points=%d status=success stream=True cost=%.2fs branch=%s gate_sim=%s",
        uid, req_id, doc, prep["valid_chars"], prep["context_chars"], prep["target_lang"],
        len(resp["summary"]), len(resp["points"]), cost, branch, gate_sim,
    )
    yield "", resp


# ── 对外编排入口 ─────────────────────────────────────────────────────────


async def _safe_generate(
    *,
    doc: str,
    transcript: str,
    lang: str,
    user_id: str,
    request_id: str,
    llm_client: LLMClient | None,
) -> dict[str, Any]:
    """单图生成 (同步路径) + 异常兜底 (单张异常不中断其他张)."""
    try:
        return await generate_image_summary(
            doc=doc, transcript=transcript, lang=lang,
            user_id=user_id, request_id=request_id, llm_client=llm_client,
        )
    except Exception as exc:
        logger.warning(
            "[IMG_SUMMARY] user=%s req=%s doc=%s error=%s",
            user_id, request_id, doc, exc, exc_info=True,
        )
        return _fallback(doc)


def _save_artifact(summaries: list[dict[str, Any]], user_id: str, request_id: str) -> None:
    """落盘 data/{user_id}/output/{request_id}/img_summary.json (对齐 minutes.md 惯例)."""
    try:
        target_dir = DEFAULT_DATA_DIR / (user_id or "default") / "output" / (request_id or "-")
        target_dir.mkdir(parents=True, exist_ok=True)
        target_path = target_dir / "img_summary.json"
        target_path.write_text(
            json.dumps({"summaries": summaries}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        logger.info("[IMG_SUMMARY] artifact_saved path=%s", target_path)
    except Exception as io_err:
        logger.warning("[IMG_SUMMARY] artifact_save_error err=%s", io_err)


async def stream_image_summaries(
    *,
    docs: list[str],
    transcript: str = "",
    lang: str = "zh",
    user_id: str = "default",
    request_id: str = "",
    llm_client: LLMClient | None = None,
) -> AsyncIterator[str]:
    """NDJSON 流式生成: 逐 token 真流式 chunk 帧, 全部完成后 done 帧.

    事件协议与 stream_minutes_agent 对齐:
    - {"type":"chunk","line":"img_summary","doc":...,"text":<模型原始token>} 逐 token
      (兜底时为单帧同构纯文本);
    - {"type":"done","code":0,"request_id":...,"message":"success",
       "monitor":{"cost_time":...},"data":{"summaries":[完整契约]}}。
    """
    start = time.perf_counter()
    req_id = request_id or "-"
    summaries: list[dict[str, Any]] = []

    for doc in docs:
        item: dict[str, Any] | None = None
        try:
            async for chunk_text, final in stream_image_summary(
                doc=doc, transcript=transcript, lang=lang,
                user_id=user_id, request_id=req_id, llm_client=llm_client,
            ):
                if chunk_text:
                    yield json.dumps(
                        {"type": "chunk", "line": "img_summary", "doc": doc, "text": chunk_text},
                        ensure_ascii=False,
                    ) + "\n"
                if final is not None:
                    item = final
        except Exception as exc:
            logger.warning(
                "[IMG_SUMMARY] user=%s req=%s doc=%s stream_flow_error err=%s",
                user_id, req_id, doc, exc, exc_info=True,
            )
            item = _fallback(doc)
            yield json.dumps(
                {"type": "chunk", "line": "img_summary", "doc": doc,
                 "text": _item_to_model_text(item)},
                ensure_ascii=False,
            ) + "\n"
        if item is not None:
            summaries.append(item)

    _save_artifact(summaries, user_id, req_id)

    cost = round(time.perf_counter() - start, 2)
    done_event = {
        "type": "done",
        "code": 0,
        "request_id": req_id,
        "message": "success",
        "monitor": {"cost_time": cost, "docs": len(docs)},
        "data": {"summaries": summaries},
    }
    yield json.dumps(done_event, ensure_ascii=False) + "\n"


async def generate_image_summaries(
    *,
    docs: list[str],
    transcript: str = "",
    lang: str = "zh",
    user_id: str = "default",
    request_id: str = "",
    llm_client: LLMClient | None = None,
    output_dir: Path | str | None = None,
) -> dict[str, Any]:
    """多图编排 + 用户隔离落盘 (同步路径), 返回 {"summaries": [...]}.

    落盘: data/{user_id}/output/{request_id}/img_summary.json
    """
    summaries: list[dict[str, Any]] = []
    for doc in docs:
        item = await _safe_generate(
            doc=doc, transcript=transcript, lang=lang,
            user_id=user_id, request_id=request_id, llm_client=llm_client,
        )
        summaries.append(item)

    if output_dir is not None:
        try:
            target_dir = Path(output_dir)
            target_dir.mkdir(parents=True, exist_ok=True)
            target_path = target_dir / "img_summary.json"
            target_path.write_text(
                json.dumps({"summaries": summaries}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            logger.info("[IMG_SUMMARY] artifact_saved path=%s", target_path)
        except Exception as io_err:
            logger.warning("[IMG_SUMMARY] artifact_save_error err=%s", io_err)
    else:
        _save_artifact(summaries, user_id, request_id)

    return {"summaries": summaries}
