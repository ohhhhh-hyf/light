"""infra.ocr -- FOCUS OCR 基础设施 (img_summary 图片纪要专用).

纯基础设施层, 不感知任何业务语义。
"""
from .client import OcrClient, OcrResult
from .purity import (
    count_valid_chars,
    detect_lang,
    extract_ocr_text_stats,
    img_ocr_min_chars,
    is_soft_failed,
    join_lines,
)

__all__ = [
    "OcrClient",
    "OcrResult",
    "join_lines",
    "count_valid_chars",
    "detect_lang",
    "is_soft_failed",
    "img_ocr_min_chars",
    "extract_ocr_text_stats",
]
