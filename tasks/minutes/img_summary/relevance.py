# -*- coding: utf-8 -*-
"""tasks/minutes/img_summary/relevance.py -- 上下文相关性二值门控 (模块私有).

位置: VLM 之后、LLM 之前。embed(图片侧 + 上下文 chunks) -> max cosine:
>= tau -> related (传全量上下文); < tau -> unrelated (物理不传);
任何异常/超时/向量数不匹配 -> no_context (保信息保守, 与 unrelated 同装配).

阈值经 env IMG_RELEVANCE_THRESHOLD (默认 0.6, 最佳值用户自测调 env, 不改码).
embedding 配置与 memory 同源 (KNOWLEDGE_EMBEDDING_*/SILICONFLOW_API_KEY 回退链);
TLS 走 openai SDK 原生默认信任 (服务器实测通; 内网开发机 MITM 下门控失败属预期降级).
公共组件抽取暂缓: 本模块 embed/cosine 将来沉入 infra/embedding 并换线 memory.
"""
from __future__ import annotations

import logging
import os
import re
import time
from dataclasses import dataclass

import numpy as np
from openai import OpenAI

logger = logging.getLogger("img_summary")

GATE_TIMEOUT = 5.0
BATCH_SIZE = 32
IMAGE_TEXT_CAP = 1500
CHUNK_TARGET = 300
CHUNK_CAP = 64
_MERGE_MIN = 80
_SPLIT_MAX = 600
DEFAULT_THRESHOLD = 0.6

# 薄图旁路: 标签型图 (Q&A/封面/章节页) 语义稀释致 embedding 判相关失效,
# 信息量低于阈值时跳过 embedding 直接判 related (context-primary).
# mass 为汉字当量: CJK 字数 + 6 × 非CJK 词数 (6 取自仓库 EN 锚点 90-120 chars ≈ 15-20 words).
THIN_IMAGE_MASS = 20
_WORD_CHAR_EQUIV = 6
_CJK_RE = re.compile(r"[一-鿿㐀-]")

_CLIENT: OpenAI | None = None


class GateError(RuntimeError):
    """门控内部错误 (逐条仍失败/向量数不匹配等), 由 judge 捕获降级 no_context."""


@dataclass
class GateResult:
    branch: str          # related / unrelated / no_context
    sim: float | None
    chunks: int
    cost: float
    reason: str


def read_threshold() -> float:
    """τ 读取: env 优先, 非法/越界 warn+回退默认 (镜像现有阈值读取风格)."""
    raw = os.getenv("IMG_RELEVANCE_THRESHOLD", "").strip()
    if not raw:
        return DEFAULT_THRESHOLD
    try:
        value = float(raw)
    except (TypeError, ValueError):
        logger.warning(
            "[IMG_SUMMARY_GATE] invalid IMG_RELEVANCE_THRESHOLD=%r, fallback=%.2f",
            raw, DEFAULT_THRESHOLD,
        )
        return DEFAULT_THRESHOLD
    if not 0.0 <= value <= 1.0:
        logger.warning(
            "[IMG_SUMMARY_GATE] out-of-range IMG_RELEVANCE_THRESHOLD=%r, fallback=%.2f",
            raw, DEFAULT_THRESHOLD,
        )
        return DEFAULT_THRESHOLD
    return value


def _embed_config() -> tuple[str, str, str]:
    base = (
        os.getenv("KNOWLEDGE_EMBEDDING_BASE_URL")
        or os.getenv("EMBEDDING_BASE_URL")
        or "https://api.siliconflow.cn/v1"
    )
    model = os.getenv("KNOWLEDGE_EMBEDDING_MODEL") or os.getenv("EMBEDDING_MODEL") or "BAAI/bge-m3"
    key = os.getenv("SILICONFLOW_API_KEY") or os.getenv("EMBEDDING_API_KEY") or "EMPTY"
    return base, model, key


def _client() -> OpenAI:
    global _CLIENT
    if _CLIENT is None:
        base, _model, key = _embed_config()
        _CLIENT = OpenAI(api_key=key, base_url=base, timeout=GATE_TIMEOUT)
    return _CLIENT


def embed_texts(texts: list[str]) -> list[list[float]]:
    """批量向量化: 按 BATCH_SIZE 分批; 单批异常退逐条 (搬 memory 现语义); 逐条仍失败抛 GateError."""
    cleaned = [t.replace("\n", " ") for t in texts]
    if not cleaned:
        return []
    _base, model, _key = _embed_config()
    client = _client()
    out: list[list[float]] = []
    for i in range(0, len(cleaned), BATCH_SIZE):
        batch = cleaned[i:i + BATCH_SIZE]
        try:
            resp = client.embeddings.create(input=batch, model=model, encoding_format="float")
            out.extend(item.embedding for item in resp.data)
        except Exception as exc:
            logger.warning("[IMG_SUMMARY_GATE] batch embedding failed, fallback per-item: %s", exc)
            for text in batch:
                try:
                    resp = client.embeddings.create(input=[text], model=model, encoding_format="float")
                    out.append(resp.data[0].embedding)
                except Exception as inner:
                    raise GateError(f"embedding failed: {inner}") from inner
    return out


def image_text(understanding: str, ocr_text: str) -> str:
    """图片侧向量输入: understanding + ocr 拼接, 截断防超模型 token 上限."""
    text = ((understanding or "") + "\n" + (ocr_text or "")).strip()
    return text[:IMAGE_TEXT_CAP]


def info_mass(text: str) -> int:
    """语言归一信息量 (汉字当量): CJK 字数 + 6 × 非CJK 词数; 逐文本计量, 不看请求 lang."""
    t = text or ""
    cjk = len(_CJK_RE.findall(t))
    rest = _CJK_RE.sub(" ", t)
    words = [w for w in rest.split() if any(c.isalnum() for c in w)]
    return cjk + _WORD_CHAR_EQUIV * len(words)


def chunk_context(context: str) -> list[str]:
    """上下文切 chunk: 空行分段 -> 小碎片并入邻段 -> 超长段滑窗 -> 超上限均匀采样."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", context or "") if p.strip()]
    merged: list[str] = []
    for p in paras:
        if merged and len(p) < _MERGE_MIN:
            merged[-1] = merged[-1] + "\n" + p
        else:
            merged.append(p)
    chunks: list[str] = []
    for p in merged:
        if len(p) <= _SPLIT_MAX:
            chunks.append(p)
        else:
            chunks.extend(p[i:i + CHUNK_TARGET] for i in range(0, len(p), CHUNK_TARGET))
    if len(chunks) > CHUNK_CAP:
        idx = [round(i * (len(chunks) - 1) / (CHUNK_CAP - 1)) for i in range(CHUNK_CAP)]
        logger.info(
            "[IMG_SUMMARY_GATE] chunks %d > cap %d, even sampling", len(chunks), CHUNK_CAP,
        )
        chunks = [chunks[i] for i in idx]
    return chunks


def cosine_similarity(v1: list[float], v2: list[float]) -> float:
    a, b = np.array(v1), np.array(v2)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def judge(understanding: str, ocr_text: str, context: str) -> GateResult:
    """二值门控主入口: 任何失败保守落 no_context (保信息), 不抛异常中断主流程."""
    t0 = time.perf_counter()
    ctx = (context or "").strip()
    if not ctx:
        return GateResult("no_context", None, 0, 0.0, "empty_context")
    mass = info_mass(image_text(understanding, ocr_text))
    if mass < THIN_IMAGE_MASS:
        logger.info(
            "[IMG_SUMMARY_GATE] mass=%d threshold=%d branch=related reason=thin_image_context_primary",
            mass, THIN_IMAGE_MASS,
        )
        return GateResult("related", None, 0, 0.0, "thin_image_context_primary")
    chunks: list[str] = []
    try:
        chunks = chunk_context(ctx)
        if not chunks:
            return GateResult(
                "no_context", None, 0, round(time.perf_counter() - t0, 2), "empty_chunks",
            )
        texts = [image_text(understanding, ocr_text)] + chunks
        vecs = embed_texts(texts)
        if len(vecs) != len(texts):
            raise GateError(f"vector count mismatch: {len(vecs)} != {len(texts)}")
        sim = max(cosine_similarity(vecs[0], v) for v in vecs[1:])
        tau = read_threshold()
        branch = "related" if sim >= tau else "unrelated"
        cost = round(time.perf_counter() - t0, 2)
        logger.info(
            "[IMG_SUMMARY_GATE] sim=%.4f tau=%.2f branch=%s chunks=%d cost=%.2fs reason=ok",
            sim, tau, branch, len(chunks), cost,
        )
        return GateResult(branch, sim, len(chunks), cost, "ok")
    except Exception as exc:
        cost = round(time.perf_counter() - t0, 2)
        logger.warning(
            "[IMG_SUMMARY_GATE] sim=None tau=%.2f branch=no_context chunks=%d cost=%.2fs reason=gate_error:%s",
            read_threshold(), len(chunks), cost, type(exc).__name__,
        )
        return GateResult("no_context", None, len(chunks), cost, f"gate_error:{type(exc).__name__}")