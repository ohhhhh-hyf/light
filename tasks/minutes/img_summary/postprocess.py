"""tasks/minutes/img_summary/postprocess.py -- LLM 输出解析与确定性验收.

职责 (2026-12 去 N 版, 纯文本流式输出协议):
1. 主解析 parse_model_output: 纯文本协议 (首行总结 + 编号分点行) 为主;
   JSON 输出容错为辅 (模型不听话仍吐 JSON 时吃得下);
2. 宽护栏执法 (长度不执法——长度控制完全交给 Prompt; 点数完全交给模型
   自主裁量, System 约束「通常 2~4 点、不超过 6」): 仅当点数 > 10 (防极端跑飞) 截断尾部。
"""
from __future__ import annotations

import json
import re
from typing import Any

_BULLET_LINE_RE = re.compile(r"^\s*(?:[-•·*]|\d+[\.、）)])\s*(.+)$")
_LABEL_PREFIX_RE = re.compile(r"^\s*(?:总结|summary|纪要)\s*[:：]\s*", re.I)


def _coerce_str(v: Any) -> str:
    if isinstance(v, str):
        return v.strip()
    return str(v).strip() if v is not None else ""


def _coerce_points(v: Any) -> list[str]:
    """JSON 别名容错: points/items/bullets 互认, 统一为 str 列表."""
    if v is None:
        return []
    if isinstance(v, str):
        inner = v.strip()
        if not inner:
            return []
        if inner.startswith("["):
            try:
                v = json.loads(inner)
                return _coerce_points(v)
            except json.JSONDecodeError:
                pass
        return [inner]
    if isinstance(v, dict):
        return [_coerce_str(x) for x in v.values() if _coerce_str(x)]
    if isinstance(v, list):
        out: list[str] = []
        for item in v:
            s = _coerce_str(item)
            if s:
                out.append(s)
        return out
    return []


def _strip_fence(text: str) -> str:
    text = (text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json|text)?\s*", "", text, flags=re.I)
        text = re.sub(r"\s*```$", "", text).strip()
    return text


# ── 主路径: 纯文本协议解析 ───────────────────────────────────────────────


def parse_plain_output(raw: str) -> dict[str, Any] | None:
    """解析纯文本协议: 首个非空行 = 总结, 其后编号/短横行 = 分点.

    无法解析 (全空白) 返回 None。
    """
    text = _strip_fence(raw)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return None

    summary = _LABEL_PREFIX_RE.sub("", lines[0]) or lines[0]
    points: list[str] = []
    extra: list[str] = []
    for ln in lines[1:]:
        m = _BULLET_LINE_RE.match(ln)
        if m and m.group(1).strip():
            points.append(m.group(1).strip())
        else:
            # 非编号行: 并入总结 (内容不丢失)
            extra.append(ln)
    if extra:
        summary = " ".join([summary] + extra)
    return {"summary": summary, "points": points}


# ── 辅路径: JSON 输出容错 (模型不听话仍吐 JSON 时) ───────────────────────


def normalize_payload(payload: Any) -> dict[str, Any] | None:
    """把 LLM 返回 (dict / str) 归一为 {summary, points} dict; 失败返回 None."""
    if isinstance(payload, str):
        text = _strip_fence(payload)
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            m = re.search(r"(\{[\s\S]*\})", text)
            if not m:
                return None
            try:
                payload = json.loads(m.group(1))
            except json.JSONDecodeError:
                return None
    if not isinstance(payload, dict):
        return None

    summary = _coerce_str(
        payload.get("summary")
        if payload.get("summary") is not None
        else payload.get("text")
    )
    raw_points = payload.get("points")
    if raw_points is None:
        raw_points = payload.get("items", payload.get("bullets"))
    return {"summary": summary, "points": _coerce_points(raw_points)}


def parse_model_output(raw: str) -> dict[str, Any] | None:
    """统一入口: 纯文本协议为主, JSON 容错为辅, 谁出现解析谁."""
    text = _strip_fence(raw)
    if not text:
        return None
    if text.startswith("{"):
        parsed = normalize_payload(text)
        if parsed is not None:
            return parsed
    return parse_plain_output(raw)


# ── 降级: 纯文本正则切分 (生成彻底失败时内容仍不丢失) ─────────────────────


def fallback_parse(raw_text: str) -> dict[str, Any]:
    """降级: 与 parse_plain_output 同构, 但无编号行时整段当总结."""
    parsed = parse_plain_output(raw_text)
    if parsed is not None:
        return parsed
    return {"summary": (raw_text or "").strip(), "points": []}


# ── 确定性验收 ──────────────────────────────────────────────────────────

# 宽护栏 (D4): 防极端跑飞的兜底上限; 正常路径模型自主裁量, 不做 k 式精确执法
MAX_POINTS_HARD_CAP = 10


def enforce_output(payload: dict[str, Any]) -> dict[str, Any]:
    """确定性验收: 只留宽护栏 (点数 > 10 截尾部), 长度原样放行, 点数不强制."""
    summary = _coerce_str(payload.get("summary"))
    points = _coerce_points(payload.get("points"))
    return {"summary": summary, "points": points[:MAX_POINTS_HARD_CAP]}
