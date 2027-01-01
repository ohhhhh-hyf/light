# -*- coding: utf-8 -*-
"""infra.vlm 通用视觉客户端 + 任务侧适配器 单元测试 (无真实网络).

覆盖点:
1. 通用传输层不内置任何 prompt —— 调用方传入什么, 请求体里就是什么;
2. prompt_id 可传可不传;
3. 结果原样返回, 不做业务 schema 校验;
4. 议题纪要适配器: 用自己的 prompt, 且 agenda_items 为空时降级返回 None;
5. 新任务自定义 prompt 走同一接口即可跑通 (扩展性验证)。
"""
from __future__ import annotations

import json

import pytest
from PIL import Image

from infra.vlm.client import VLMClient, safe_load_json
from tasks.minutes.agenda.prompts import AGENDA_MINUTES_PROMPT, AGENDA_MINUTES_PROMPT_ID
from tasks.minutes.agenda.vlm import extract_agenda_from_image


@pytest.fixture()
def sample_image(tmp_path):
    path = tmp_path / "agenda.png"
    Image.new("RGB", (32, 32), (255, 255, 255)).save(path)
    return path


def _sse_frame(payload: dict) -> str:
    """构造与线上一致的 SSE 响应体 (单帧, 内含 text 字段)."""
    inner = json.dumps(payload, ensure_ascii=False)
    return "$@START_PREFIX@#" + json.dumps({"text": inner}, ensure_ascii=False) + "$@END_SUFFIX@#"


class _FakeResponse:
    def __init__(self, status_code: int, text: str) -> None:
        self.status_code = status_code
        self.text = text


def _patch_post(monkeypatch, captured: dict, payload: dict):
    """替换 requests.Session.post: 记录请求体并返回含指定 JSON 的 SSE 响应."""
    body = _sse_frame(payload)

    def fake_post(self, url, data=None, headers=None, timeout=None, verify=None):
        captured["url"] = url
        captured["body"] = json.loads(data.decode("utf-8"))
        captured["headers"] = headers
        return _FakeResponse(200, body + body)   # 两帧: 客户端会丢弃最后一帧

    monkeypatch.setattr("infra.vlm.client.requests.Session.post", fake_post)


class TestVLMClientTransport:
    def test_caller_prompt_is_forwarded_verbatim(self, monkeypatch, sample_image):
        captured: dict = {}
        _patch_post(monkeypatch, captured, {"theme": "T", "agenda_items": [{"title": "X"}]})

        result = VLMClient().predict(sample_image, "自定义视觉任务提示词", prompt_id="MY_ID")

        assert captured["body"]["data"]["prompt"] == "自定义视觉任务提示词"
        assert captured["body"]["data"]["promptId"] == "MY_ID"
        assert result == {"theme": "T", "agenda_items": [{"title": "X"}]}

    def test_prompt_id_optional(self, monkeypatch, sample_image):
        captured: dict = {}
        _patch_post(monkeypatch, captured, {"answer": "ok"})

        result = VLMClient().predict(sample_image, "任意提示词")

        assert "promptId" not in captured["body"]["data"]
        assert result == {"answer": "ok"}

    def test_result_returned_without_business_validation(self, monkeypatch, sample_image):
        """通用层不为任何任务校验 schema: 空 agenda_items 也原样返回 (由任务层判断)."""
        captured: dict = {}
        _patch_post(monkeypatch, captured, {"agenda_items": []})

        result = VLMClient().predict(sample_image, "提示词")
        assert result == {"agenda_items": []}

    def test_missing_image_returns_none(self, tmp_path):
        assert VLMClient().predict(tmp_path / "nope.png", "提示词") is None

    def test_empty_prompt_rejected(self, sample_image):
        with pytest.raises(ValueError):
            VLMClient().predict(sample_image, "   ")

    def test_http_error_returns_none(self, monkeypatch, sample_image):
        def fake_post(self, url, data=None, headers=None, timeout=None, verify=None):
            return _FakeResponse(500, "boom")

        monkeypatch.setattr("infra.vlm.client.requests.Session.post", fake_post)
        assert VLMClient().predict(sample_image, "提示词") is None


class TestAgendaAdapter:
    def test_adapter_uses_agenda_prompt(self, monkeypatch, sample_image):
        captured: dict = {}

        def fake_predict(self, image_input, prompt, **kwargs):
            captured["image"] = image_input
            captured["prompt"] = prompt
            captured["kwargs"] = kwargs
            return {"theme": "大会", "agenda_items": [{"title": "议题A"}]}

        monkeypatch.setattr(VLMClient, "predict", fake_predict)
        result = extract_agenda_from_image(sample_image)

        assert captured["prompt"] == AGENDA_MINUTES_PROMPT
        assert captured["kwargs"]["prompt_id"] == AGENDA_MINUTES_PROMPT_ID
        assert result["agenda_items"] == [{"title": "议题A"}]

    def test_adapter_downgrades_when_no_items(self, monkeypatch, sample_image):
        monkeypatch.setattr(
            VLMClient, "predict",
            lambda self, image_input, prompt, **kw: {"theme": None, "attendees": [], "agenda_items": []},
        )
        assert extract_agenda_from_image(sample_image) is None

    def test_adapter_downgrades_when_vlm_fails(self, monkeypatch, sample_image):
        monkeypatch.setattr(VLMClient, "predict", lambda self, *a, **kw: None)
        assert extract_agenda_from_image(sample_image) is None

    def test_adapter_accepts_items_alias(self, monkeypatch, sample_image):
        monkeypatch.setattr(
            VLMClient, "predict",
            lambda self, *a, **kw: {"items": [{"title": "议题B"}]},
        )
        result = extract_agenda_from_image(sample_image)
        assert result["agenda_items"] == [{"title": "议题B"}]


class TestCustomTaskExtension:
    def test_new_task_defines_own_prompt(self, monkeypatch, sample_image):
        """扩展性: 新任务只需自己定义 prompt 变量, 复用同一传输层."""
        custom_prompt = "你是一名「白板手写识别专家」, 只输出 JSON: {\"notes\": [...]}。"
        captured: dict = {}
        _patch_post(monkeypatch, captured, {"notes": ["点1", "点2"]})

        result = VLMClient().predict(sample_image, custom_prompt, prompt_id="WHITEBOARD_VISION")

        assert captured["body"]["data"]["prompt"] == custom_prompt
        assert captured["body"]["data"]["promptId"] == "WHITEBOARD_VISION"
        assert result == {"notes": ["点1", "点2"]}


class TestSafeLoadJsonRobustness:
    """safe_load_json 容错增强回归 (2026-12-17): 网关流式脏尾巴 / 真实换行 / Extra data."""

    def test_real_newlines_inside_values(self):
        # 线上实测案例: ocr 值内是真实换行 (未转义), 严格模式曾整串拒绝
        raw = '{"ocr": "架构模式\nPrompt 查询\n大模型", "understanding": "流程图。"}'
        res = safe_load_json(raw)
        assert res["ocr"] == "架构模式\nPrompt 查询\n大模型"
        assert res["understanding"] == "流程图。"

    def test_service_marker_tail_stripped(self):
        raw = '{"ocr": "文字", "understanding": "理解"}__last_word___'
        res = safe_load_json(raw)
        assert res == {"ocr": "文字", "understanding": "理解"}

    def test_bare_underscore_tail_ignored_by_prefix_decode(self):
        # 尾巴残骸只有两个下划线 (标记被流式截断): raw_decode 取首个完整对象
        raw = '{"ocr": "文字", "understanding": "理解"}__'
        res = safe_load_json(raw)
        assert res == {"ocr": "文字", "understanding": "理解"}

    def test_duplicate_snapshot_after_json_ignored(self):
        # 末帧全文快照未去重时: 两个完整对象拼接, 前缀解析取第一个
        first = '{"theme": "大会", "items": [1]}'
        res = safe_load_json(first + "__" + first)
        assert res == {"theme": "大会", "items": [1]}

    def test_truncated_json_still_repaired(self):
        # 截断恢复 (原有能力) 保持不变
        truncated = '{"theme": "大会", "agenda_items": [{"title": "议题1"'
        repaired = safe_load_json(truncated)
        assert repaired["theme"] == "大会"
        assert repaired["agenda_items"][0]["title"] == "议题1"

    def test_invalid_escape_sequence_sanitized(self):
        # 线上 1.png 实测案例: 模型把流程图箭头吐成裸反斜杠 "规划\Action" (非法 JSON 转义)
        raw = '{"ocr": "Planning 规划\\Action 执行", "understanding": "流程图。"}'
        res = safe_load_json(raw)
        assert res["ocr"] == "Planning 规划\\Action 执行"
        assert res["understanding"] == "流程图。"

    def test_valid_escapes_untouched(self):
        # 合法转义 (\n \t \" \\ \u4e2d) 不被消毒误伤
        raw = '{"a": "换行\\n制表\\t引号\\"反斜杠\\\\unicode\\u4e2d", "b": 1}'
        res = safe_load_json(raw)
        assert res["a"] == '换行\n制表\t引号"反斜杠\\unicode中'

    def test_garbage_still_reports_parse_error(self):
        res = safe_load_json("完全不是 JSON 的文本")
        assert res["parse_error"] == "JSON_INCOMPLETE"

    def test_predict_end_to_end_with_real_newlines(self, monkeypatch, sample_image):
        """全链路: SSE 帧 -> 拼接 -> safe_load_json; 值内真实换行不再丢结果."""
        captured: dict = {}
        payload = {"ocr": "架构模式\nPrompt 查询", "understanding": "流程图, 五步。"}
        _patch_post(monkeypatch, captured, payload)

        result = VLMClient().predict(sample_image, "任意提示词")

        assert result == payload
