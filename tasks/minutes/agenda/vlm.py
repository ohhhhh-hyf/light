"""tasks.minutes.agenda.vlm -- 议题纪要 · 议程单视觉识别适配器.

职责: 把「议题纪要」任务的 prompt 与结果校验绑在 infra.vlm.VLMClient 通用传输层之上。
- prompt 来自本任务 prompts.py (AGENDA_MINUTES_PROMPT);
- 结果校验 (agenda_items 非空才算有效) 在本文件完成, 失败返回 None 平滑降级为普通纪要。

其他任务接入 VLM 的姿势完全一致, 只是换自己的 prompt 与校验:
    VLMClient().predict(img, XXX_PROMPT, prompt_id="XXX")
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from infra.vlm import VLMClient
from .prompts import AGENDA_MINUTES_PROMPT, AGENDA_MINUTES_PROMPT_ID

logger = logging.getLogger("tasks.minutes.agenda.vlm")


def extract_agenda_from_image(image_input: str | Path | bytes) -> dict[str, Any] | None:
    """从议程图片抽取结构化议程 JSON.

    返回 {"theme", "attendees", "agenda_items"} 或 None (识别失败/无实质议题 → 调用方降级)。
    """
    result = VLMClient().predict(
        image_input,
        AGENDA_MINUTES_PROMPT,
        prompt_id=AGENDA_MINUTES_PROMPT_ID,
    )
    if not result:
        return None

    # 业务校验: 必须有实质性议题项 (兼容 safe_load_json 的 items 别名)
    items = result.get("agenda_items")
    if not isinstance(items, list) or not items:
        items = result.get("items")
    if not isinstance(items, list) or not items:
        logger.warning("[VLM] 议题纪要视觉识别结果无实质议题项, 降级普通纪要")
        return None

    result.setdefault("agenda_items", items)
    return result
