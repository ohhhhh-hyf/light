"""tasks/minutes/img_summary/vlm.py -- 图片纪要 · 视觉理解适配器 (替代原 OCR 层).

职责边界 (对齐 tasks/minutes/agenda/vlm.py 的接入姿势):
- prompt 来自本任务 prompts.py (IMG_UNDERSTAND_PROMPT_ID / img_understand_prompt);
- 传输走 infra.vlm.VLMClient (复用 .env 中的 VLM_* / VLM_AGENDA_* 配置);
- 结果校验在本文件完成: 双字段容错解析 (ocr / understanding)、
  无效图判定、O 记账 (仅日志与双空判定, 不进任何公式)。

一次调用产出两段素材:
- ocr           : 图片原始文字 (可核对的细节/表格/数字, 保留图片原始语种);
- understanding : 图片内容理解 (结论/趋势/跨语种翻译, 已按目标语种输出)。

失效判定 (§3.1): not_found / decode_failed / vlm_failed / invalid_image (双空或拒答);
字数生死线 (soft_failed, O<10) 已废除 (D5): PPT 首页几个大字不再被误杀。
"""
from __future__ import annotations

import io
import json
import logging
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image
from dotenv import load_dotenv

from infra.vlm import VLMClient

from .prompts import IMG_UNDERSTAND_PROMPT_ID, img_understand_prompt
from .textutil import count_valid_chars

logger = logging.getLogger("tasks.minutes.img_summary.vlm")

_ROOT_ENV = Path(__file__).resolve().parents[3] / ".env"
if _ROOT_ENV.is_file():
    try:
        load_dotenv(_ROOT_ENV, override=False)
    except ImportError:  # pragma: no cover
        pass

DEFAULT_MAX_EDGE = 1600      # 长边缩放上限 (降视觉 token / 提速)
DEFAULT_TIMEOUT = 60         # 单图 VLM 超时 (实测长图 21s)

# 服务端尾部标记 / 拒答关键词 (模型偶尔改写措辞时的防漏)
_MARKER_RE = re.compile(r"__last_word___|__END__|__end__")
_REFUSAL_HINTS = (
    "无法辨认",
    "不包含有效信息",
    "无有效信息",
    "没有有效信息",
    "无法识别",
    "no valid information",
    "too blurry",
    "cannot be recognized",
)


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        return int(str(raw).strip())
    except ValueError:
        return default


def max_edge() -> int:
    return max(320, _env_int("IMG_VLM_MAX_EDGE", DEFAULT_MAX_EDGE))


def vlm_timeout() -> int:
    return max(5, _env_int("IMG_VLM_TIMEOUT", DEFAULT_TIMEOUT))


@dataclass
class UnderstandResult:
    """图片理解结果 (内部契约, 不对外暴露)."""

    ok: bool                          # 是否有有效内容
    understanding: str = ""
    ocr_text: str = ""
    valid_chars: int = 0              # O = max(O_ocr, O_und) (仅日志记账与双空判定)
    fail_type: str | None = None      # not_found/decode_failed/invalid_image/vlm_failed
    elapsed: float = 0.0


# ── 图片缩放 ────────────────────────────────────────────────────────────


def resize_for_vlm(image_path: str | Path, max_edge_px: int | None = None) -> Path | bytes:
    """长边超过上限时等比缩放为 JPEG bytes, 否则原样返回 Path.

    返回 bytes 而非临时文件: Windows 下 VLMClient 内部 PIL 句柄未释放会导致
    临时文件删除失败 (WinError 32), 交给客户端自管临时文件更稳。
    解码失败抛 ValueError, 由上层判定 decode_failed。
    """
    path = Path(image_path)
    limit = max_edge_px or max_edge()
    try:
        with Image.open(path) as img:
            pil = img.convert("RGB")
    except Exception as exc:  # noqa: BLE001 - 解码失败交由上层判定
        raise ValueError(f"图片解码失败: {exc}") from exc

    long_edge = max(pil.width, pil.height)
    if long_edge <= limit:
        return path

    scale = limit / long_edge
    size = (max(1, int(pil.width * scale)), max(1, int(pil.height * scale)))
    resized = pil.resize(size, Image.LANCZOS)
    buffer = io.BytesIO()
    resized.save(buffer, format="JPEG", quality=90)
    logger.info("[IMG_SUMMARY:VLM] resized %s -> %dx%d", path.name, size[0], size[1])
    return buffer.getvalue()


# ── 双字段容错解析 ───────────────────────────────────────────────────────


def _loads(text: str) -> Any:
    cleaned = (text or "").strip()
    if not cleaned:
        return None
    cleaned = _MARKER_RE.sub("", cleaned).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{[\s\S]*\}", cleaned)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
    return None


def _unwrap_object(obj: Any) -> dict[str, Any]:
    """剥掉常见信封 (result/data/output 包裹的 dict 或单元素 list)."""
    seen = 0
    while isinstance(obj, (dict, list)) and seen < 4:
        seen += 1
        if isinstance(obj, list):
            inner = next((x for x in obj if isinstance(x, (dict, list))), None)
            if inner is None:
                return {}
            obj = inner
            continue
        for key in ("result", "data", "output", "content"):
            inner = obj.get(key)
            if isinstance(inner, dict):
                obj = inner
                break
            if isinstance(inner, list) and inner and isinstance(inner[0], dict):
                obj = inner[0]
                break
        else:
            return obj
    return obj if isinstance(obj, dict) else {}


def _coerce_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return _MARKER_RE.sub("", value).strip()
    if isinstance(value, (list, tuple)):
        return "\n".join(_coerce_text(v) for v in value if v is not None).strip()
    return str(value).strip()


def parse_vlm_payload(raw: Any) -> tuple[str, str]:
    """把 VLM 返回值归一为 (ocr_text, understanding).

    - dict: 取 ocr / understanding (兼容 text 别名);
    - list / 信封: 先解包再取;
    - 纯文本 (模型没吐 JSON): 视为 understanding, ocr 置空。
    """
    if raw is None:
        return "", ""
    if isinstance(raw, str):
        parsed = _loads(raw)
        if parsed is None:
            return "", _MARKER_RE.sub("", raw).strip()
        raw = parsed

    obj = _unwrap_object(raw)
    if not obj:
        if isinstance(raw, str):
            return "", raw.strip()
        return "", ""

    ocr_text = _coerce_text(obj.get("ocr"))
    understanding = _coerce_text(obj.get("understanding"))
    if not ocr_text and not understanding:
        # 兼容字段别名: 模型偶尔用 text / content / description
        for key in ("text", "content", "description", "summary"):
            alias = _coerce_text(obj.get(key))
            if alias:
                understanding = alias
                break
    return ocr_text, understanding


def _looks_like_refusal(text: str) -> bool:
    """短拒答句防漏: 长度 < 30 且命中关键词 → 视为无效图."""
    stripped = (text or "").strip()
    if not stripped or len(stripped) >= 30:
        return False
    lowered = stripped.lower()
    return any(hint.lower() in lowered for hint in _REFUSAL_HINTS)


# ── 主入口 ──────────────────────────────────────────────────────────────


def understand_image(image_path: str | Path, lang: str = "zh") -> UnderstandResult:
    """一张图片 → UnderstandResult (不抛异常, 失败经 fail_type 表达)."""
    start = time.perf_counter()
    path = Path(image_path)
    if not path.is_file():
        return UnderstandResult(ok=False, fail_type="not_found")

    try:
        image_input = resize_for_vlm(path)
    except ValueError:
        return UnderstandResult(
            ok=False, fail_type="decode_failed", elapsed=round(time.perf_counter() - start, 2)
        )

    raw: Any = None
    try:
        client = VLMClient(timeout=vlm_timeout())
        raw = client.predict(
            image_input,
            img_understand_prompt(lang),
            prompt_id=IMG_UNDERSTAND_PROMPT_ID,
            output="json",
        )
    except Exception as exc:  # noqa: BLE001 - 网络/解码异常统一兜底
        logger.warning("[IMG_SUMMARY:VLM] 调用异常 doc=%s err=%s", path.name, exc)

    elapsed = round(time.perf_counter() - start, 2)
    if raw is None:
        return UnderstandResult(ok=False, fail_type="vlm_failed", elapsed=elapsed)

    ocr_text, understanding = parse_vlm_payload(raw)
    o_ocr = count_valid_chars(ocr_text)
    o_und = count_valid_chars(understanding)
    o_raw = max(o_ocr, o_und)

    fail_type: str | None = None
    if o_raw == 0:
        fail_type = "invalid_image"
    elif _looks_like_refusal(understanding) or _looks_like_refusal(ocr_text):
        fail_type = "invalid_image"

    logger.info(
        "[IMG_SUMMARY:VLM] doc=%s lang=%s cost=%.2fs O_ocr=%d O_und=%d O=%d fail=%s",
        path.name, lang, elapsed, o_ocr, o_und, o_raw, fail_type or "none",
    )
    return UnderstandResult(
        ok=fail_type is None,
        understanding=understanding,
        ocr_text=ocr_text,
        valid_chars=o_raw,
        fail_type=fail_type,
        elapsed=elapsed,
    )
