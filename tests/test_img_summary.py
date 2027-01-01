# -*- coding: utf-8 -*-
"""img_summary 图片纪要任务单元测试 (去 N 版, 2026-12).

覆盖:
- textutil   : 字数/语种度量 + C (count_context_chars);
- prompts    : VLM 双字段双模板 + 阶段二双语 System + 三段 User 消息 + 厚度注入句;
- vlm        : 双字段容错解析 + 缩放 + 失效分类;
- postprocess: 纯文本解析/降级 + 宽护栏 (points[:10], D4);
- agent      : 端到端编排 (VLM 与 LLM 均 mock, 无网络)。

约定: 与仓库其它测试一致, 异步用例内部用 asyncio.run()。
"""
from __future__ import annotations

import asyncio
import json

import pytest

import tasks.minutes.agent as minutes_agent
from tasks.minutes.img_summary import agent as img_agent
from tasks.minutes.img_summary.postprocess import (
    enforce_output,
    fallback_parse,
    normalize_payload,
    parse_model_output,
    parse_plain_output,
)
from tasks.minutes.img_summary.prompts import (
    IMG_UNDERSTAND_PROMPT_ID,
    SCOPE_BASIS_EN,
    SCOPE_BASIS_ZH,
    SCOPE_FUSION_EN,
    SCOPE_FUSION_ZH,
    SYSTEM_PROMPT_EN,
    SYSTEM_PROMPT_ZH,
    build_user_message,
    img_understand_prompt,
    select_system_prompt,
)
from tasks.minutes.img_summary.textutil import (
    count_context_chars,
    count_valid_chars,
    detect_lang,
    normalize_lang,
)
from tasks.minutes.img_summary import relevance as img_relevance


@pytest.fixture(autouse=True)
def _mock_gate(monkeypatch):
    """默认 mock 门控为 related (零网络, 内网开发机 embedding 不通); 个别用例自行覆盖."""
    monkeypatch.setattr(
        img_relevance, "judge",
        lambda u, o, c: img_relevance.GateResult("related", 0.9, 1, 0.0, "ok"),
    )
from tasks.minutes.img_summary.vlm import (
    UnderstandResult,
    parse_vlm_payload,
    resize_for_vlm,
    understand_image,
)


# ── textutil ────────────────────────────────────────────────────────────


class TestTextUtil:
    def test_cjk_and_digits_counted(self):
        assert count_valid_chars("会议09:10-09:30") == 10
        assert count_valid_chars("09:10-09:30") == 8

    def test_punctuation_and_space_excluded(self):
        assert count_valid_chars("。，、：；- () ") == 0

    def test_empty(self):
        assert count_valid_chars("") == 0

    def test_detect_lang(self):
        assert detect_lang("会议日程表与议题安排") == "zh"
        assert detect_lang("quarterly business review meeting") == "en"
        assert detect_lang("会议 Q3 复盘 2026 年") == "zh"
        assert detect_lang("。，-") == "en"

    def test_detect_lang_threshold(self):
        assert detect_lang("abcdefghij汉字汉字") == "en"          # 4/14
        assert detect_lang("abcdefghij汉字汉字汉") == "zh"        # 5/15

    def test_normalize_lang(self):
        assert normalize_lang(None) == "zh"
        assert normalize_lang("") == "zh"
        assert normalize_lang("EN") == "en"
        assert normalize_lang("en-US") == "en"
        assert normalize_lang("ja") == "zh"


class TestCountContextChars:
    def test_strips_whitespace(self):
        assert count_context_chars("你好  世界\n\tok") == 6

    def test_empty(self):
        assert count_context_chars("") == 0
        assert count_context_chars(None) == 0

    def test_punctuation_counted(self):
        # C 只去空白不去标点 (与旧 budget 口径一致, 纯记账)
        assert count_context_chars("张伟：好的，明白。") == 9


# ── prompts ─────────────────────────────────────────────────────────────


class TestVlmPrompt:
    def test_two_languages_and_no_placeholders(self):
        zh = img_understand_prompt("zh")
        en = img_understand_prompt("en")
        assert "【简体中文】" in zh and "understanding" in zh and "ocr" in zh
        assert "[English]" in en and "understanding" in en
        for text in (zh, en):
            assert "{lang_name}" not in text
            assert "JSON" in text
            assert '{"ocr": "", "understanding": ""}' in text
        assert zh != en

    def test_lang_selection(self):
        assert img_understand_prompt("zh") is img_understand_prompt("ja")
        assert img_understand_prompt("en") is img_understand_prompt("en-US")
        assert img_understand_prompt("zh") is not img_understand_prompt("en")

    def test_prompt_id(self):
        assert IMG_UNDERSTAND_PROMPT_ID == "IMG_UNDERSTAND"


class TestSystemPrompt:
    def test_static_and_language_tagged(self):
        assert "{k}" not in SYSTEM_PROMPT_ZH and "{lang}" not in SYSTEM_PROMPT_ZH
        assert "【简体中文】" in SYSTEM_PROMPT_ZH
        assert "最终输出语种必须严格是【简体中文】" in SYSTEM_PROMPT_ZH
        assert "50 字以内" in SYSTEM_PROMPT_ZH and "每点 30 字以内" in SYSTEM_PROMPT_ZH
        # 相关性判定归代码门控: System 不再含模型自判条款
        assert "先判断" not in SYSTEM_PROMPT_ZH
        assert "隐私红线" in SYSTEM_PROMPT_ZH
        assert "事实边界" in SYSTEM_PROMPT_ZH
        assert "不要输出 JSON" in SYSTEM_PROMPT_ZH
        # 两段素材的语义约定
        assert "图片内容理解" in SYSTEM_PROMPT_ZH
        assert "图片原始文字" in SYSTEM_PROMPT_ZH
        # 分点数量: 模型自主裁量 + 区间约束 (去 N 版)
        assert "通常 2~4 点" in SYSTEM_PROMPT_ZH
        assert "按实际有效信息量决定" in SYSTEM_PROMPT_ZH
        assert "则不输出任何分点" in SYSTEM_PROMPT_ZH
        # N 拆除: 不再引用 VLM 建议值
        assert "VLM 建议值" not in SYSTEM_PROMPT_ZH

    def test_en_prompt_uses_word_anchors(self):
        assert "[English]" in SYSTEM_PROMPT_EN
        assert "80-100 characters" in SYSTEM_PROMPT_EN
        assert "60-90 characters" in SYSTEM_PROMPT_EN
        assert "about 10-14 words" in SYSTEM_PROMPT_EN
        assert "2-4 bullets" in SYSTEM_PROMPT_EN
        assert "The final output language must be strictly [English]." in SYSTEM_PROMPT_EN

    def test_select_by_lang(self):
        assert select_system_prompt("zh") is SYSTEM_PROMPT_ZH
        assert select_system_prompt("en") is SYSTEM_PROMPT_EN
        assert select_system_prompt("ja") is SYSTEM_PROMPT_ZH
        assert select_system_prompt(None) is SYSTEM_PROMPT_ZH


class TestBuildUserMessage:
    def test_three_sections_and_task_requirements(self):
        msg = build_user_message("理解内容", "原文内容", "上下文内容", "zh", scope="related")
        assert "【图片内容理解】\n理解内容" in msg
        assert "【图片原始文字】\n原文内容" in msg
        assert "【关联上下文】" in msg
        assert "输出语种：简体中文" in msg
        assert "【本次任务要求】" in msg
        # N 拆除: 任务要求段只剩语种/格式行 (无点数行)
        assert "建议分点数" not in msg
        assert "VLM" not in msg

    def test_empty_sections_omitted(self):
        msg = build_user_message("理解内容", "", "", "zh")
        assert "【图片原始文字】" not in msg
        assert "【关联上下文】" not in msg
        assert "【图片内容理解】" in msg

    def test_thick_context_injection(self):
        msg = build_user_message("理解", "原文", "字" * 2001, "zh", scope="related")
        assert "关联讨论较充分" in msg
        assert "建议分点数" not in msg

    def test_thin_context_no_injection(self):
        msg = build_user_message("理解", "原文", "短", "zh", scope="related")
        assert "建议分点数" not in msg
        assert "关联讨论较充分" not in msg

    def test_en_scaffolding_is_english(self):
        msg = build_user_message("understanding", "raw text", "ctx", "en", scope="related")
        assert "[Image Understanding]" in msg
        assert "[Image Raw Text]" in msg
        assert "[Related Context]" in msg
        assert "[Task Requirements]" in msg
        assert "Output language: English" in msg
        assert "最多输出" not in msg
        # 孤儿碎片回归保护 (原 N 行删除残骸)
        assert "and adjust naturally" not in msg

    def test_en_thick_context_injection(self):
        msg = build_user_message("und", "raw", "word " * 500, "en", scope="related")
        assert "substantial" in msg


class TestScopeLines:
    """门控分支装配: 不传分支物理隔离+依据行(零来源词); related 全量+融合行."""

    def test_basis_line_and_no_context_section(self):
        for scope in ("no_context", "unrelated"):
            msg = build_user_message("理解", "原文", "上下文内容", "zh", scope=scope)
            assert "【关联上下文】" not in msg
            assert SCOPE_BASIS_ZH in msg
            assert "上下文" not in msg and "讨论" not in msg
            assert "关联讨论较充分" not in msg

    def test_fusion_line_and_context_section(self):
        msg = build_user_message("理解", "原文", "上下文内容", "zh", scope="related")
        assert "【关联上下文】" in msg and SCOPE_FUSION_ZH in msg

    def test_thick_hint_only_related(self):
        thick = "字" * 2001
        assert "关联讨论较充分" in build_user_message("理解", "原文", thick, "zh", scope="related")
        msg = build_user_message("理解", "原文", thick, "zh", scope="unrelated")
        assert "关联讨论较充分" not in msg and "【关联上下文】" not in msg

    def test_en_scope_lines(self):
        msg = build_user_message("und", "raw", "ctx", "en", scope="unrelated")
        assert "[Related Context]" not in msg and SCOPE_BASIS_EN in msg
        assert "context" not in msg.lower() and "discussion" not in msg.lower()
        msg = build_user_message("und", "raw", "ctx", "en", scope="related")
        assert "[Related Context]" in msg and SCOPE_FUSION_EN in msg


# ── vlm: 双字段容错解析 ─────────────────────────────────────────────────


class TestParseVlmPayload:
    def test_standard_dict_two_fields(self):
        assert parse_vlm_payload({"ocr": "abc", "understanding": "xyz"}) == ("abc", "xyz")

    def test_extra_keys_ignored(self):
        # VLM 偶尔多吐字段 (如 points_num) 直接忽略
        assert parse_vlm_payload({"ocr": "a", "understanding": "b", "points_num": 4}) == ("a", "b")

    def test_envelope_with_list(self):
        raw = {"type": "会议纪要", "result": [{"ocr": "a1", "understanding": "b1"}]}
        assert parse_vlm_payload(raw) == ("a1", "b1")

    def test_code_fence_string(self):
        raw = '```json\n{"ocr":"c2","understanding":"d2"}\n```'
        assert parse_vlm_payload(raw) == ("c2", "d2")

    def test_plain_text_falls_back_to_understanding(self):
        assert parse_vlm_payload("纯文本模型没吐JSON") == ("", "纯文本模型没吐JSON")

    def test_empty_fields(self):
        assert parse_vlm_payload({"ocr": "", "understanding": ""}) == ("", "")

    def test_none_and_invalid(self):
        assert parse_vlm_payload(None) == ("", "")
        assert parse_vlm_payload(12345) == ("", "")

    def test_alias_text_field(self):
        ocr_text, understanding = parse_vlm_payload({"text": "别名内容"})
        assert ocr_text == "" and understanding == "别名内容"


# ── vlm: 缩放与失效分类 (VLM 客户端 mock) ────────────────────────────────


class TestResizeForVlm:
    def test_small_image_returns_path(self, tmp_path):
        from PIL import Image

        p = tmp_path / "small.png"
        Image.new("RGB", (400, 300), "white").save(p)
        assert resize_for_vlm(p, 1600) == p

    def test_large_image_returns_bytes(self, tmp_path):
        from PIL import Image

        p = tmp_path / "big.png"
        Image.new("RGB", (3200, 1600), "white").save(p)
        out = resize_for_vlm(p, 1600)
        assert isinstance(out, bytes) and len(out) > 0

    def test_decode_failure(self, tmp_path):
        bad = tmp_path / "bad.png"
        bad.write_bytes(b"not an image")
        with pytest.raises(ValueError):
            resize_for_vlm(bad, 1600)


class _FakeVlmClient:
    """替代 infra.vlm.VLMClient: 返回预置 payload."""

    payload = {"ocr": "原文", "understanding": "理解"}
    calls: list = []

    def __init__(self, *args, **kwargs):
        pass

    def predict(self, image_input, prompt, *, prompt_id=None, output="json", max_retries=1, retry_delay=1.0):
        type(self).calls.append({"prompt_id": prompt_id, "output": output, "prompt": prompt})
        return type(self).payload


class TestUnderstandImage:
    def _patch(self, monkeypatch, payload):
        _FakeVlmClient.payload = payload
        _FakeVlmClient.calls = []
        monkeypatch.setattr("tasks.minutes.img_summary.vlm.VLMClient", _FakeVlmClient)
        return _FakeVlmClient

    def _image(self, tmp_path):
        from PIL import Image

        p = tmp_path / "img.png"
        Image.new("RGB", (600, 400), "white").save(p)
        return p

    def test_ok_basic(self, monkeypatch, tmp_path):
        p = self._image(tmp_path)
        fake = self._patch(monkeypatch, {"ocr": "长" * 120, "understanding": "短" * 20})
        r = understand_image(p, "zh")
        assert r.ok and r.valid_chars == 120
        assert fake.calls[0]["prompt_id"] == "IMG_UNDERSTAND"

    def test_short_text_not_killed(self, monkeypatch, tmp_path):
        # D5: 旧 soft_failed 生死线 (O<10) 废除, PPT 首页几个大字不再误杀
        p = self._image(tmp_path)
        self._patch(monkeypatch, {"ocr": "abc", "understanding": ""})
        r = understand_image(p, "zh")
        assert r.ok and r.fail_type is None and r.valid_chars == 3

    def test_extra_points_num_field_ignored(self, monkeypatch, tmp_path):
        # VLM 多吐 points_num 字段 (旧习惯残留) 也不影响双字段解析
        p = self._image(tmp_path)
        self._patch(monkeypatch, {"ocr": "原文", "understanding": "理解内容", "points_num": 2})
        r = understand_image(p, "zh")
        assert r.ok and r.understanding == "理解内容"

    def test_empty_payload_invalid(self, monkeypatch, tmp_path):
        p = self._image(tmp_path)
        self._patch(monkeypatch, {"ocr": "", "understanding": ""})
        r = understand_image(p, "zh")
        assert not r.ok and r.fail_type == "invalid_image"

    def test_vlm_failure(self, monkeypatch, tmp_path):
        p = self._image(tmp_path)
        self._patch(monkeypatch, None)
        r = understand_image(p, "zh")
        assert not r.ok and r.fail_type == "vlm_failed"

    def test_refusal_short_sentence_invalid(self, monkeypatch, tmp_path):
        p = self._image(tmp_path)
        self._patch(monkeypatch, {"ocr": "", "understanding": "图片较模糊，无法辨认。"})
        r = understand_image(p, "zh")
        assert not r.ok and r.fail_type == "invalid_image"

    def test_not_found(self):
        r = understand_image("data/1/docs/__no_such__.png", "zh")
        assert not r.ok and r.fail_type == "not_found"


# ── postprocess: 纯文本协议 (主路径) ─────────────────────────────────────


class TestParsePlainOutput:
    def test_summary_then_numbered_points(self):
        raw = "评估眼镜拍照优化慧记纪要效果，场景类型是关键。\n1. 发布会场景PPT识别效果最佳\n2. 课堂手写板书识别效果最差"
        out = parse_plain_output(raw)
        assert out["summary"] == "评估眼镜拍照优化慧记纪要效果，场景类型是关键。"
        assert out["points"] == ["发布会场景PPT识别效果最佳", "课堂手写板书识别效果最差"]

    def test_chinese_numbering(self):
        out = parse_plain_output("总结句。\n1、第一要点\n2、第二要点")
        assert out["points"] == ["第一要点", "第二要点"]

    def test_summary_only(self):
        out = parse_plain_output("只有一句话总结。")
        assert out["summary"] == "只有一句话总结。" and out["points"] == []

    def test_blank_lines_ignored(self):
        out = parse_plain_output("\n\n总结句。\n\n\n1. 要点\n\n")
        assert out["summary"] == "总结句。" and out["points"] == ["要点"]

    def test_prose_tail_merged_into_summary(self):
        out = parse_plain_output("总结句。\n额外补充的一句话")
        assert "总结句" in out["summary"] and "额外补充" in out["summary"]

    def test_summary_label_prefix_stripped(self):
        out = parse_plain_output("总结：一句话总结内容。\n1. 要点")
        assert out["summary"] == "一句话总结内容。"
        assert out["points"] == ["要点"]

    def test_empty_returns_none(self):
        assert parse_plain_output("") is None
        assert parse_plain_output("   \n  ") is None


class TestParseModelOutput:
    def test_plain_text_primary(self):
        out = parse_model_output("总结句。\n1. a\n2. b")
        assert out == {"summary": "总结句。", "points": ["a", "b"]}

    def test_json_tolerance(self):
        raw = json.dumps({"summary": "图总结。", "points": ["x", "y"]}, ensure_ascii=False)
        out = parse_model_output(raw)
        assert out["summary"] == "图总结。" and out["points"] == ["x", "y"]

    def test_json_in_fence(self):
        out = parse_model_output('```json\n{"summary": "围栏总结。", "points": []}\n```')
        assert out["summary"] == "围栏总结。" and out["points"] == []

    def test_empty(self):
        assert parse_model_output("") is None


class TestNormalizePayload:
    def test_dict_direct(self):
        assert normalize_payload({"summary": "图", "points": ["a", "b"]}) == {"summary": "图", "points": ["a", "b"]}

    def test_alias_text_items(self):
        payload = normalize_payload({"text": "总述", "items": ["x"]})
        assert payload["summary"] == "总述" and payload["points"] == ["x"]

    def test_str_with_prose_prefix(self):
        payload = normalize_payload('好的，结果如下：{"summary": "图", "points": ["p"]}')
        assert payload["summary"] == "图"

    def test_invalid_returns_none(self):
        assert normalize_payload("完全不是 JSON 的文本") is None
        assert normalize_payload(12345) is None


class TestFallbackParse:
    def test_plain_structure(self):
        out = fallback_parse("图片是会议议程。\n- 环节一\n- 环节二")
        assert out["points"] == ["环节一", "环节二"]
        assert "会议议程" in out["summary"]

    def test_plain_text_as_summary(self):
        out = fallback_parse("只有一段纯文本总结。")
        assert out["summary"] == "只有一段纯文本总结。" and out["points"] == []

    def test_empty(self):
        out = fallback_parse("")
        assert out["summary"] == "" and out["points"] == []


class TestEnforceOutput:
    def test_wide_guard_truncates_to_10(self):
        points = [f"点{i}" for i in range(12)]
        out = enforce_output({"summary": "s", "points": points})
        assert len(out["points"]) == 10
        assert out["points"] == points[:10]

    def test_within_cap_untouched(self):
        pts = [f"p{i}" for i in range(7)]
        out = enforce_output({"summary": "s", "points": pts})
        assert out["points"] == pts

    def test_points_kept_regardless_of_advisory_n(self):
        # D3: 点数完全由模型自主裁量——代码不按任何参考值清空/截断点数
        out = enforce_output({"summary": "x", "points": ["a", "b"]})
        assert out["points"] == ["a", "b"]

    def test_long_content_kept_verbatim(self):
        # 长度不执法: 模型偶发超长原样放行 (长度控制交给 Prompt)
        long_summary = "这是一个非常长的总结句子" * 10            # 120 字
        long_point = "这是一个非常长的分点内容" * 5              # 55 字
        out = enforce_output({"summary": long_summary, "points": [long_point]})
        assert out["summary"] == long_summary
        assert out["points"] == [long_point]

    def test_long_english_content_kept_verbatim(self):
        long_en = " ".join(["the image understanding effectiveness varies significantly"] * 3)
        out = enforce_output({"summary": long_en, "points": [long_en]})
        assert out["summary"] == long_en and out["points"] == [long_en]

    def test_short_content_untouched(self):
        out = enforce_output({"summary": "短总结", "points": ["短点"]})
        assert out["summary"] == "短总结" and out["points"] == ["短点"]

    def test_no_related_field(self):
        out = enforce_output({"summary": "s", "points": ["p"], "related": True})
        assert "related" not in out


# ── agent: 端到端编排 (VLM + LLM 全 mock) ───────────────────────────────


class _FakeLLM:
    """替代 infra.llm.client.LLMClient."""

    def __init__(self, reply="总结句。\n1. 要点一", tokens=None):
        self.reply = reply
        self.tokens = tokens or list(reply)
        self.calls: list[dict] = []

    async def text(self, *, system_prompt, user_prompt, max_tokens=None, **kwargs):
        self.calls.append({"system": system_prompt, "user": user_prompt, "max_tokens": max_tokens})
        return self.reply

    async def stream_text(self, *, system_prompt, user_prompt, max_tokens=None, **kwargs):
        self.calls.append({"system": system_prompt, "user": user_prompt, "max_tokens": max_tokens})
        for tok in self.tokens:
            yield tok


def _patch_env(monkeypatch, tmp_path, result: UnderstandResult):
    """替换图片解析、VLM 理解两处外部依赖."""
    fake_img = tmp_path / "img.png"
    fake_img.write_bytes(b"x")
    monkeypatch.setattr(minutes_agent, "resolve_image_doc_path", lambda user_id, name: fake_img)
    monkeypatch.setattr(img_agent, "understand_image", lambda path, lang="zh": result)
    return fake_img


def _ok_result(understanding="理解内容", ocr_text="原" * 120) -> UnderstandResult:
    o = max(count_valid_chars(understanding), count_valid_chars(ocr_text))
    return UnderstandResult(
        ok=True, understanding=understanding, ocr_text=ocr_text,
        valid_chars=o, fail_type=None, elapsed=0.1,
    )


class TestAgentSync:
    def test_success_contract_and_vlm_payload_used(self, monkeypatch, tmp_path):
        _patch_env(monkeypatch, tmp_path, _ok_result())
        llm = _FakeLLM()
        item = asyncio.run(img_agent.generate_image_summary(
            doc="a.png", transcript="会议上下文", lang="zh", user_id="1", request_id="r1", llm_client=llm,
        ))
        assert set(item) == {"doc", "status", "summary", "points"}
        assert item["status"] == "success"
        user = llm.calls[0]["user"]
        assert "【图片内容理解】" in user and "【图片原始文字】" in user and "【关联上下文】" in user
        # N 拆除: User 消息不含点数行
        assert "建议分点数" not in user

    def test_max_tokens_fixed(self, monkeypatch, tmp_path):
        # D1: 不再随 k 缩放, 固定 800
        _patch_env(monkeypatch, tmp_path, _ok_result())
        llm = _FakeLLM()
        asyncio.run(img_agent.generate_image_summary(
            doc="a.png", lang="zh", user_id="1", request_id="r1", llm_client=llm,
        ))
        assert llm.calls[0]["max_tokens"] == img_agent.LLM_MAX_TOKENS == 800

    def test_en_selects_english_system(self, monkeypatch, tmp_path):
        _patch_env(monkeypatch, tmp_path, _ok_result())
        llm = _FakeLLM()
        asyncio.run(img_agent.generate_image_summary(
            doc="a.png", lang="en", user_id="1", request_id="r1", llm_client=llm,
        ))
        assert llm.calls[0]["system"] == SYSTEM_PROMPT_EN
        user = llm.calls[0]["user"]
        assert "suggested bullets" not in user
        assert "and adjust naturally" not in user

    def test_invalid_lang_falls_back_to_zh(self, monkeypatch, tmp_path):
        _patch_env(monkeypatch, tmp_path, _ok_result())
        llm = _FakeLLM()
        asyncio.run(img_agent.generate_image_summary(
            doc="a.png", lang="ja", user_id="1", request_id="r1", llm_client=llm,
        ))
        assert llm.calls[0]["system"] == SYSTEM_PROMPT_ZH
        assert "输出语种：简体中文" in llm.calls[0]["user"]

    def test_thick_context_injection_reaches_llm(self, monkeypatch, tmp_path):
        _patch_env(monkeypatch, tmp_path, _ok_result())
        llm = _FakeLLM()
        asyncio.run(img_agent.generate_image_summary(
            doc="a.png", transcript="字" * 2100, lang="zh", user_id="1", request_id="r1", llm_client=llm,
        ))
        assert "关联讨论较充分" in llm.calls[0]["user"]
        assert "建议分点数" not in llm.calls[0]["user"]

    def test_wide_guard_12_points_to_10(self, monkeypatch, tmp_path):
        _patch_env(monkeypatch, tmp_path, _ok_result())
        reply = "总结。\n" + "\n".join(f"{i}. 第{i}个要点内容" for i in range(1, 13))
        llm = _FakeLLM(reply=reply)
        item = asyncio.run(img_agent.generate_image_summary(
            doc="a.png", lang="zh", user_id="1", request_id="r1", llm_client=llm,
        ))
        assert item["status"] == "success"
        assert len(item["points"]) == 10

    def test_no_valid_content_skips_llm(self, monkeypatch, tmp_path):
        _patch_env(monkeypatch, tmp_path, UnderstandResult(ok=False, fail_type="invalid_image"))
        llm = _FakeLLM()
        item = asyncio.run(img_agent.generate_image_summary(
            doc="a.png", lang="zh", user_id="1", request_id="r1", llm_client=llm,
        ))
        assert item["status"] == "no_valid_content"
        assert item["summary"] == img_agent.FALLBACK_SUMMARY
        assert item["points"] == []
        assert llm.calls == []

    def test_doc_not_found(self, monkeypatch, tmp_path):
        _patch_env(monkeypatch, tmp_path, _ok_result())
        monkeypatch.setattr(minutes_agent, "resolve_image_doc_path", lambda user_id, name: None)
        item = asyncio.run(img_agent.generate_image_summary(
            doc="missing.png", lang="zh", user_id="1", request_id="r1", llm_client=_FakeLLM(),
        ))
        assert item["status"] == "doc_not_found"

    def test_no_cache_each_request_calls_vlm(self, monkeypatch, tmp_path):
        calls = {"n": 0}

        def _counting(path, lang="zh"):
            calls["n"] += 1
            return _ok_result()

        fake_img = tmp_path / "img.png"
        fake_img.write_bytes(b"x")
        monkeypatch.setattr(minutes_agent, "resolve_image_doc_path", lambda user_id, name: fake_img)
        monkeypatch.setattr(img_agent, "understand_image", _counting)
        llm = _FakeLLM()
        for _ in range(2):
            asyncio.run(img_agent.generate_image_summary(
                doc="a.png", lang="zh", user_id="1", request_id="r1", llm_client=llm,
            ))
        assert calls["n"] == 2


class TestAgentStream:
    def test_stream_yields_tokens_and_final(self, monkeypatch, tmp_path):
        _patch_env(monkeypatch, tmp_path, _ok_result())
        llm = _FakeLLM(tokens=["总结", "句。", "\n1. 要点"])

        async def _run():
            chunks, final = [], None
            async for text, item in img_agent.stream_image_summary(
                doc="a.png", lang="zh", user_id="1", request_id="r1", llm_client=llm,
            ):
                if text:
                    chunks.append(text)
                if item is not None:
                    final = item
            return chunks, final

        chunks, final = asyncio.run(_run())
        assert chunks == ["总结", "句。", "\n1. 要点"]
        assert final["status"] == "success" and final["doc"] == "a.png"
        assert final["summary"] == "总结句。"

    def test_stream_invalid_single_frame(self, monkeypatch, tmp_path):
        _patch_env(monkeypatch, tmp_path, UnderstandResult(ok=False, fail_type="vlm_failed"))

        async def _run():
            out = []
            async for text, item in img_agent.stream_image_summary(
                doc="a.png", lang="zh", user_id="1", request_id="r1", llm_client=_FakeLLM(),
            ):
                out.append((text, item))
            return out

        frames = asyncio.run(_run())
        assert len(frames) == 1
        text, item = frames[0]
        assert "无有效内容" in text and item["status"] == "no_valid_content"


class TestGateWiring:
    """门控接线: 不传分支物理隔离上下文; 空上下文免门控; 失败保信息落不传装配."""

    def test_unrelated_drops_context(self, monkeypatch, tmp_path):
        _patch_env(monkeypatch, tmp_path, _ok_result())
        monkeypatch.setattr(
            img_relevance, "judge",
            lambda u, o, c: img_relevance.GateResult("unrelated", 0.4, 2, 0.1, "ok"),
        )
        llm = _FakeLLM()
        asyncio.run(img_agent.generate_image_summary(
            doc="a.png", transcript="多智能体讲稿", lang="zh", user_id="1", request_id="r", llm_client=llm,
        ))
        user = llm.calls[0]["user"]
        assert "【关联上下文】" not in user
        assert "总结依据：基于图片内容总结。" in user
        assert "多智能体" not in user

    def test_no_context_skips_gate(self, monkeypatch, tmp_path):
        _patch_env(monkeypatch, tmp_path, _ok_result())
        calls = []

        def _spy(u, o, c):
            calls.append(1)
            return img_relevance.GateResult("related", 0.9, 1, 0.0, "ok")

        monkeypatch.setattr(img_relevance, "judge", _spy)
        llm = _FakeLLM()
        asyncio.run(img_agent.generate_image_summary(
            doc="a.png", transcript="", lang="zh", user_id="1", request_id="r", llm_client=llm,
        ))
        assert calls == []
        assert "总结依据：基于图片内容总结。" in llm.calls[0]["user"]

    def test_gate_failure_falls_no_context(self, monkeypatch, tmp_path):
        _patch_env(monkeypatch, tmp_path, _ok_result())
        monkeypatch.setattr(
            img_relevance, "judge",
            lambda u, o, c: img_relevance.GateResult("no_context", None, 0, 0.1, "gate_error:GateError"),
        )
        llm = _FakeLLM()
        asyncio.run(img_agent.generate_image_summary(
            doc="a.png", transcript="讲稿", lang="zh", user_id="1", request_id="r", llm_client=llm,
        ))
        user = llm.calls[0]["user"]
        assert "【关联上下文】" not in user and "讲稿" not in user

    def test_thin_image_bypass_passes_context(self, monkeypatch, tmp_path):
        # 薄图旁路不依赖 embedding: 恢复真 judge (无网络) 应判 related 并传上下文
        import importlib
        importlib.reload(img_relevance)  # 解除 autouse mock, 走真旁路逻辑
        _patch_env(monkeypatch, tmp_path, _ok_result(understanding="问答环节", ocr_text="Q&A"))
        llm = _FakeLLM()
        asyncio.run(img_agent.generate_image_summary(
            doc="a.png", transcript="问：里程碑能否保住？答：联调进度80%，9月25日收尾。",
            lang="zh", user_id="1", request_id="r", llm_client=llm,
        ))
        user = llm.calls[0]["user"]
        assert "【关联上下文】" in user and "里程碑" in user
        assert "上下文范围：上下文与图片相关" in user

    def test_stream_unrelated_drops_context(self, monkeypatch, tmp_path):
        _patch_env(monkeypatch, tmp_path, _ok_result())
        monkeypatch.setattr(
            img_relevance, "judge",
            lambda u, o, c: img_relevance.GateResult("unrelated", 0.4, 2, 0.1, "ok"),
        )
        captured = {}
        real_build = img_agent.build_user_message

        def spy(*a, **kw):
            captured["args"] = a
            captured.update(kw)
            return real_build(*a, **kw)

        monkeypatch.setattr(img_agent, "build_user_message", spy)
        llm = _FakeLLM(tokens=["总结", "句。"])

        async def _run():
            async for _t, _f in img_agent.stream_image_summary(
                doc="a.png", transcript="讲稿", lang="zh", user_id="1", request_id="r", llm_client=llm,
            ):
                pass

        asyncio.run(_run())
        assert captured["scope"] == "unrelated" and captured["args"][2] == ""
