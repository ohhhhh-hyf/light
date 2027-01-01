"""infra.vlm package -- 视觉多模态大模型通用能力.

传输层: VLMClient (图片 + 任意 prompt → JSON).
各任务的 prompt 与结果校验在任务目录下定义, 例如:
- 议题纪要: tasks/minutes/agenda/prompts.py + tasks/minutes/agenda/vlm.py
"""
from .client import VLMClient

__all__ = ["VLMClient"]
