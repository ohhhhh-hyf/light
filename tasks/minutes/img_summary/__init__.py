"""tasks.minutes.img_summary -- 以图片为中心的极简纪要任务 (img_summary).

入口:
- generate_image_summaries / generate_image_summary: 同步编排 (POST /api/agent/v1);
- stream_image_summaries: NDJSON 流式编排 (POST /api/agent/v1/stream)。
"""
from .agent import (
    generate_image_summary,
    generate_image_summaries,
    stream_image_summaries,
)

__all__ = [
    "generate_image_summary",
    "generate_image_summaries",
    "stream_image_summaries",
]
