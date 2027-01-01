# -*- coding: utf-8 -*-
"""原文前处理：ASR 话轮规整（零网络）——两行一话轮 → 【说话人 时间戳】单行话轮."""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest

from core.text_clean import normalize_asr_transcript


class TestOwnerSpeakerSpecialCase:
    """无声纹「机主」特例：去掉字样、保留时间戳."""

    def test_owner_basic(self):
        assert normalize_asr_transcript("机主 00:00:00\n大家好") == "【00:00:00】大家好"

    def test_owner_no_space_not_matched_by_design(self):
        # 设计决策：说话人与时间戳之间必须至少一个空白——通用 speaker 匹配的防误伤守卫
        # （空白可省时正文行如「时长12:30」会被误判为标签行）；真实数据零出现该格式。
        assert normalize_asr_transcript("机主00:01\n开会") == "机主00:01\n开会"

    def test_owner_consecutive_turns(self):
        text = "机主 00:00:00\n大家好\n机主 00:00:05\n第二句"
        assert normalize_asr_transcript(text) == "【00:00:00】大家好\n【00:00:05】第二句"

    def test_owner_in_body_not_harmed(self):
        # 正文里的「机主」不受影响（后跟正文而非行尾）
        assert normalize_asr_transcript("机主刚才提到的事\n正文") == "机主刚才提到的事\n正文"


class TestSpeakerLabelMerge:
    """有声纹标签行：合并为下一行内容的【说话人 时间戳】前缀."""

    @pytest.mark.parametrize(
        ("label", "content", "expected_prefix"),
        [
            ("说话人1 00:00:00", "内容甲", "【说话人1 00:00:00】"),
            ("发言者 1 00:00:03", "匿名编号", "【发言者 1 00:00:03】"),
            ("刘畅 00:20:29", "实名说话人", "【刘畅 00:20:29】"),
            ("主持人 00:00:02.51", "角色带毫秒", "【主持人 00:00:02.51】"),
            ("张晓雷 00:00:00.06", "毫秒时间戳", "【张晓雷 00:00:00.06】"),
            ("• 发言者 4 14:11", "行首项目符号", "【发言者 4 14:11】"),
            ("- 张三 00:01:00", "减号前缀", "【张三 00:01:00】"),
            ("机主\t00:00:00", "Tab 分隔", "【00:00:00】"),
            ("机主\u300000:00:00", "全角空格", "【00:00:00】"),
        ],
    )
    def test_label_merge(self, label, content, expected_prefix):
        assert normalize_asr_transcript(f"{label}\n{content}") == f"{expected_prefix}{content}"

    def test_turns_separated_by_blank_line(self):
        text = "发言者 1 00:00:00\n内容甲\n\n发言者 2 00:00:42\n内容乙"
        assert normalize_asr_transcript(text) == (
            "【发言者 1 00:00:00】内容甲\n\n【发言者 2 00:00:42】内容乙"
        )

    def test_multi_line_turn_merges_first_line_only(self):
        text = "张三 00:20:29\n第一行\n第二行继续"
        assert normalize_asr_transcript(text) == "【张三 00:20:29】第一行\n第二行继续"

    def test_label_without_content_kept_standalone(self):
        text = "标签A 00:01:00\n\n话轮B 00:02:00\n内容"
        assert normalize_asr_transcript(text) == "【标签A 00:01:00】\n\n【话轮B 00:02:00】内容"

    def test_trailing_label_kept_standalone(self):
        assert normalize_asr_transcript("内容\n张三 00:01:00") == "内容\n【张三 00:01:00】"

    def test_idempotent(self):
        once = normalize_asr_transcript("发言者 1 00:00:00\n内容")
        assert normalize_asr_transcript(once) == once


class TestContentNotHarmed:
    """正文保护：时间词、纯文本、空输入不误伤."""

    def test_body_time_words_not_harmed(self):
        text = "明天下午2点开会\n这个月底之前需要把两个需求开发完"
        assert normalize_asr_transcript(text) == text

    def test_plain_text_unchanged(self):
        assert normalize_asr_transcript("就是一段普通文本没有标签。") == "就是一段普通文本没有标签。"

    def test_pure_label_line_without_timestamp_unchanged(self):
        # 「机主」无时间戳独立成行：非标签行模式（时间戳缺失），原样保留
        assert normalize_asr_transcript("机主") == "机主"

    def test_empty_and_none(self):
        assert normalize_asr_transcript("") == ""
        assert normalize_asr_transcript(None) == ""  # type: ignore[arg-type]

    def test_blank_line_compression(self):
        assert normalize_asr_transcript("第一段\n\n\n\n第二段") == "第一段\n\n第二段"
