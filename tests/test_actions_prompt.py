"""待办双通道消息组装与 Prompt 体系单元测试。

覆盖点：
- build_ai_actions_message 原文通道消息组装（辅助材料注入/未知 key 拦截）；
- build_user_actions_message 用户通道数组序列化与自适应上下文切片；
- 双语 Prompt 体系（zh/en 角色头渲染、BODY 与字段规范共享）；
- extract_actions_agent 的 lang 参数到双通道 Prompt 的接线。
"""
import asyncio
import sys
from pathlib import Path

DEMO_ROOT = Path(__file__).resolve().parent.parent
if str(DEMO_ROOT) not in sys.path:
    sys.path.insert(0, str(DEMO_ROOT))

import pytest
from tasks.actions.agent import (
    build_ai_actions_message,
    build_user_actions_message,
    extract_actions_agent,
)
from tasks.actions.prompts import (
    ACTION_FIELD_SPEC,
    AI_ACTIONS_SYSTEM_PROMPT,
    USER_ACTIONS_SYSTEM_PROMPT,
)


def test_build_actions_user_message_and_prompt():
    """测试原文通道消息组装、用户通道数组序列化与非法 key 拦截。"""
    # 0. 两通道共享字段规范，但 System Prompt 各自独立
    assert "【字段规范】" in ACTION_FIELD_SPEC
    assert ACTION_FIELD_SPEC in AI_ACTIONS_SYSTEM_PROMPT
    assert ACTION_FIELD_SPEC in USER_ACTIONS_SYSTEM_PROMPT
    assert "会议待办事项提取专家" in AI_ACTIONS_SYSTEM_PROMPT
    assert "用户标记待办结构化专家" in USER_ACTIONS_SYSTEM_PROMPT
    # 原文通道：精准克制可闭环 + owner 反臆造
    assert "精准克制、可闭环" in AI_ACTIONS_SYSTEM_PROMPT
    assert "严禁自行编造原文不存在的编号或泛称" in AI_ACTIONS_SYSTEM_PROMPT
    assert "严禁臆造原文未出现的占位角色或泛称" in ACTION_FIELD_SPEC

    texts = {
        "actions_text": ["张三提到下周五前完成方案"],
        "keypoints": "核心重点保障系统不崩",
        "notes": "划线：李四承诺明天给反馈",
        "vision_info": "架构拓扑图显示支持5000TPS",
    }

    # 1. 原文通道：包含 transcript + 三类辅助块，且排除 actions_text
    ai_msg = build_ai_actions_message("会议讨论...", texts=texts)
    assert "【会议原文】" in ai_msg
    assert "【用户核心关键点】" in ai_msg
    assert "【用户划线原话与笔记】" in ai_msg
    assert "【视觉信息参考(OCR)】" in ai_msg
    assert "核心重点保障系统不崩" in ai_msg
    assert "架构拓扑图显示支持5000TPS" in ai_msg
    # actions_text 内容及用户通道标题不得出现在原文通道消息中
    assert "张三提到下周五前完成方案" not in ai_msg
    assert "【用户标记待办原文】" not in ai_msg

    # 2. 用户通道：数组序列化为 JSON，且不含 transcript
    user_msg = build_user_actions_message(
        ["1. EPC需提供合同确认函", "  2. 完成预算审批  "]
    )
    assert "【用户标记待办原文】" in user_msg
    assert "会议讨论..." not in user_msg
    # 元素被 strip 后以 JSON 数组形式呈现
    assert '["1. EPC需提供合同确认函", "2. 完成预算审批"]' in user_msg

    # 3. 原文通道：未知 key 别名必须报错
    with pytest.raises(ValueError, match="仅支持"):
        build_ai_actions_message("会议讨论...", texts={"candidate_actions": "待办"})

    # 4. 用户通道：非数组输入必须报错
    with pytest.raises(ValueError, match="非空字符串组成的数组"):
        build_user_actions_message("not-a-list")


def test_build_user_actions_message_adaptive_context():
    """短会议直通全文；长会议按前600字/后300字沿句边界切片且不超5000字；空原文不附带参考。"""
    from tasks.actions.agent import (
        FULL_CONTEXT_MAX_CHARS,
        LOCAL_CONTEXT_MAX_CHARS,
        build_user_actions_message,
    )

    # 1. 空原文
    msg_empty = build_user_actions_message(["把压测报告发一下"], transcript="   ")
    assert "【用户标记待办原文】" in msg_empty
    assert "【会议原文参考】" not in msg_empty

    # 2. 短会议直通全文
    short_transcript = "张三：今天讨论支付重构。\n李四：我周五前把压测报告发一下。"
    msg_short = build_user_actions_message(["把压测报告发一下"], transcript=short_transcript)
    assert "【会议原文参考】" in msg_short
    assert short_transcript in msg_short

    # 3. 长会议局部切片（> 5000 字）
    filler_lines = [f"第{i:03d}句：这是一段很长的背景讨论用于填充会议长度，确保超过五千字阈值。" for i in range(180)]
    target_idx = 90
    filler_lines[target_idx - 2] = "李四：关于支付网关压测，大家确认一下谁来发报告。"
    filler_lines[target_idx] = "王五：我这周五下班前把支付压测报告发群里。"
    filler_lines[target_idx + 1] = "张三：好的，赵六配合提供测试数据。"
    long_transcript = "\n".join(filler_lines)
    assert len(long_transcript) > FULL_CONTEXT_MAX_CHARS

    msg_long = build_user_actions_message(["把支付压测报告发群里"], transcript=long_transcript)
    assert "【会议原文参考】" in msg_long
    ref_part = msg_long.split("【会议原文参考】\n", 1)[1]
    assert len(ref_part) <= LOCAL_CONTEXT_MAX_CHARS
    assert "李四：关于支付网关压测" in ref_part
    assert "王五：我这周五下班前把支付压测报告发群里" in ref_part
    assert "张三：好的，赵六配合提供测试数据" in ref_part


class TestActionsPromptsBilingual:
    """双语 Prompt 体系：ROLE/TAIL 按语种渲染，BODY 与字段规范共享。"""

    def test_default_constants_equal_zh_build(self):
        from tasks.actions.prompts import (
            AI_ACTIONS_SYSTEM_PROMPT,
            USER_ACTIONS_SYSTEM_PROMPT,
            build_ai_actions_prompt,
            build_user_actions_prompt,
        )
        assert USER_ACTIONS_SYSTEM_PROMPT == build_user_actions_prompt("zh")
        assert AI_ACTIONS_SYSTEM_PROMPT == build_ai_actions_prompt("zh")

    def test_zh_role_and_tail(self):
        assert "你是【中文】用户标记待办结构化专家" in USER_ACTIONS_SYSTEM_PROMPT
        assert "你是【中文】会议待办事项提取专家" in AI_ACTIONS_SYSTEM_PROMPT
        assert "【语言一致性】" in USER_ACTIONS_SYSTEM_PROMPT
        assert "【语言一致性】" in AI_ACTIONS_SYSTEM_PROMPT

    def test_en_role_and_tail_share_body(self):
        from tasks.actions.prompts import (
            build_ai_actions_prompt,
            build_user_actions_prompt,
        )
        for prompt in (build_user_actions_prompt("en"), build_ai_actions_prompt("en")):
            assert "英文 (English)" in prompt
            assert "【语言一致性】" in prompt
            # 规则主体（BODY）与字段规范不随语种重复维护
            assert ACTION_FIELD_SPEC in prompt
        assert "你是【中文】" not in build_ai_actions_prompt("en")


def test_extract_actions_agent_lang_prompt_wiring(tmp_path: Path):
    """lang=en：双通道 System Prompt 均带「英文 (English)」角色头与语言一致性尾注。"""
    prompts: list[str] = []

    class _CaptureClient:
        async def chat_json(self, system_prompt: str = "", user_prompt: str = "", **kwargs):
            prompts.append(system_prompt or "")
            return {"actions": []}

    async def _test():
        res = await extract_actions_agent(
            transcript="Meeting transcript for follow-ups.",
            texts={"actions_text": ["Follow up the report"]},
            user_id="u_lang",
            request_id="r_lang",
            output_path=tmp_path / "lang" / "actions.json",
            llm_client=_CaptureClient(),
            lang="en",
        )
        assert res["code"] == 0
        assert len(prompts) == 2
        assert all(
            "英文 (English)" in p and "【语言一致性】" in p for p in prompts
        ), prompts

    asyncio.run(_test())
