""""tasks/minutes/img_summary/textutil.py -- 图片纪要的通用文本度量 (纯函数, 零 IO).

从 infra/ocr/purity.py 迁入的通用能力 (img_summary 已不再依赖 OCR 模块):
- count_valid_chars : 真文字字符数统计 (汉字/字母/数字, 标点空白不计);
- count_context_chars: 上下文去空白字符数 C (日志与注入句厚度判定用, 不进公式);
- detect_lang      : CJK 占比判定 zh/en, 仅用于阶段二输出语种质检;
- normalize_lang    : 请求 lang 归一 (en / zh), 非法值一律按 zh。
"""
from __future__ import annotations


def _is_effective_char(ch: str) -> bool:
    """真文字判定: 任意语系的字母或数字 (汉字/假名/谚文/拉丁/西里尔/数字...)."""
    return ch.isalnum()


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


def count_valid_chars(text: str) -> int:
    """统计真文字字符数 (标点/空白/乱码符号不算)."""
    if not text:
        return 0
    return sum(1 for ch in text if _is_effective_char(ch))


def count_context_chars(context: str) -> int:
    """C: 上下文去空白字符数 (仅日志记账与注入句厚度判定用, 不进任何公式)."""
    if not context:
        return 0
    return sum(1 for ch in context if not ch.isspace())


def detect_lang(text: str, threshold: float = 0.3) -> str:
    """语种探测: 有效字符中 CJK 占比 >= threshold → zh, 否则 en.

    有效字符不足时返回 "en" (探测不出视为非中文)。
    """
    effective = [ch for ch in (text or "") if _is_effective_char(ch)]
    if not effective:
        return "en"
    cjk = sum(1 for ch in effective if _is_cjk_char(ch))
    return "zh" if cjk / len(effective) >= threshold else "en"


def normalize_lang(lang: str | None) -> str:
    """请求语种归一: 仅 "en" 前缀视为英文, 其余 (含空/非法) 一律 zh."""
    return "en" if (lang or "").strip().lower().startswith("en") else "zh"
