"""infra/ocr/purity.py -- OCR 结果提纯与有效性判定 (纯函数, 零 IO, 可直接单测).

职责:
1. join_lines: 从 OCR 四层嵌套结果中提取 textLines 行级 value 并以换行拼接
   (严禁使用页级 value——实测存在多列粘连, 如 "全体合影510:40-10:50");
2. count_valid_chars: 统计"真文字"字符数 O (汉字/假名/字母/数字, 标点空白不算);
3. detect_lang: CJK 占比 >= 0.3 判 zh, 否则 en;
4. is_soft_failed: O < 阈值 → 图片无有效内容 (软失效, 0 次 LLM 兜底).

设计依据: img_summary_执行清单.md §6/§7 (2026-12 冻结版).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

# .env 加载 (对齐 infra/vlm/client.py 风格)
_ROOT_ENV = Path(__file__).resolve().parents[2] / ".env"
if _ROOT_ENV.is_file():
    try:
        from dotenv import load_dotenv

        load_dotenv(_ROOT_ENV, override=False)
    except ImportError:  # pragma: no cover - 环境异常兜底
        pass


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        return int(str(raw).strip())
    except ValueError:
        return default


def img_ocr_min_chars() -> int:
    """软失效生死线: O < 该值 → 兜底 (默认 10)."""
    return _env_int("IMG_OCR_MIN_CHARS", 10)


def join_lines(result: Any) -> str:
    """从 OCR 返回结果提取 textLines 行级 value, 逐行以 \\n 拼接.

    输入为已解包的 result.content[0] (dict)。任何层级缺失/类型异常均
    平滑返回空字符串 (由调用方按硬失效处理), 绝不抛异常。
    """
    if not isinstance(result, dict):
        return ""
    texts = result.get("text")
    if not isinstance(texts, list):
        return ""
    lines: list[str] = []
    for page in texts:
        if not isinstance(page, dict):
            continue
        blocks = page.get("blocks")
        if not isinstance(blocks, list):
            continue
        for block in blocks:
            if not isinstance(block, dict):
                continue
            text_lines = block.get("textLines")
            if not isinstance(text_lines, list):
                continue
            for line in text_lines:
                if isinstance(line, dict):
                    value = line.get("value")
                    if isinstance(value, str) and value.strip():
                        lines.append(value.strip())
    return "\n".join(lines)


def _is_effective_char(ch: str) -> bool:
    """真文字判定: 任意语系的字母或数字 (汉字/假名/谚文/拉丁/西里尔/数字...)."""
    return ch.isalnum()


def count_valid_chars(text: str) -> int:
    """统计真文字字符数 O (标点/空白/乱码符号不算)."""
    if not text:
        return 0
    return sum(1 for ch in text if _is_effective_char(ch))


def _is_cjk_char(ch: str) -> bool:
    """CJK 区段判定 (汉字 CJK 统一表意 + 扩展A + 假名 + 谚文等)."""
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF        # CJK 统一表意文字
        or 0x3400 <= code <= 0x4DBF     # 扩展 A
        or 0x3040 <= code <= 0x30FF     # 平假名 + 片假名
        or 0xAC00 <= code <= 0xD7AF     # 谚文音节
        or 0xF900 <= code <= 0xFAFF     # CJK 兼容表意
    )


def detect_lang(text: str, threshold: float = 0.3) -> str:
    """语种探测: 有效字符中 CJK 占比 >= threshold → zh, 否则 en.

    有效字符不足时返回 "en" (探测不出视为非中文)。
    """
    effective = [ch for ch in (text or "") if _is_effective_char(ch)]
    if not effective:
        return "en"
    cjk = sum(1 for ch in effective if _is_cjk_char(ch))
    return "zh" if cjk / len(effective) >= threshold else "en"


def is_soft_failed(valid_chars: int, min_chars: int | None = None) -> bool:
    """软失效判定: 图片真文字不足 → 无有效内容, 代码直出兜底 (0 次 LLM)."""
    if min_chars is None:
        min_chars = img_ocr_min_chars()
    return valid_chars < min_chars


def extract_ocr_text_stats(result: Any) -> dict[str, Any]:
    """一步到位: 行拼接 + O 统计 + 语种探测 + 软失效判定.

    返回 {ocr_text, valid_chars, lang, soft_failed}。
    """
    ocr_text = join_lines(result)
    valid = count_valid_chars(ocr_text)
    return {
        "ocr_text": ocr_text,
        "valid_chars": valid,
        "lang": detect_lang(ocr_text),
        "soft_failed": is_soft_failed(valid),
    }
