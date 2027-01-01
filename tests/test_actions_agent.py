"""待办提取 Agent 端到端单元测试（双通道编排、态 A/B 流程、无主责 AI 上限与落盘）。

数据模型/期限解析见 test_actions_model.py；消息组装与 Prompt 体系见 test_actions_prompt.py；
用户/原文通道合并去重见 test_actions_merge.py。
"""
import asyncio
import json
import logging
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

DEMO_ROOT = Path(__file__).resolve().parent.parent
if str(DEMO_ROOT) not in sys.path:
    sys.path.insert(0, str(DEMO_ROOT))

import pytest
from infra.calendar.tool import MeetingTimeFormatError
from tasks.actions.agent import (
    AI_OWNERLESS_MAX,
    STANDARD_ACTION_FIELDS,
    _cap_ownerless_ai,
    extract_actions_agent,
)


def test_extract_actions_agent_mock_dual_states(tmp_path: Path):
    """测试 Actions Agent 双态分支流程：
    态 A：传时间 -> 调 Calendar，产出并落盘 actions + actions_update
    态 B：不传时间 -> 跳过 Calendar，产出并落盘 actions (无 actions_update)
    """
    mock_llm_response = {
        "actions": [
            {
                "title": "支付链路压测",
                "item": "组织开展核心交易链路基准压测，输出性能评估报告",
                "owner": "张三",
                "deadline": "明天18:00",
                "collaborators": ["李四"],
                "acceptance_criteria": "TPS 突破 5000",
                "dependency": None,
            },
            {
                "title": "营销预算审批",
                "item": "提交 Q4 华东投放预算申请流程",
                "owner": "王五",
                "deadline": "下周五",
                "collaborators": [],
                "acceptance_criteria": "完成财务线上签批",
                "dependency": "方案评审通过",
            },
            {
                "title": "无效项无责任人",
                "item": "大家要多沟通",
                "owner": None,
            },
        ]
    }

    mock_client = MagicMock()
    mock_client.chat_json = AsyncMock(return_value=mock_llm_response)

    async def _test():
        # ── 1. 态 A：提供了会议时间 ─────────────────────────────────────────
        out_file_a = tmp_path / "user1" / "output" / "req1" / "actions.json"
        res_a = await extract_actions_agent(
            transcript="会议讨论实录...",
            meeting_start_time="2026-10-30 10:00:00",
            user_id="user1",
            request_id="req1",
            output_path=out_file_a,
            llm_client=mock_client,
        )

        assert res_a["code"] == 0
        assert res_a["message"] == "success"
        assert res_a["request_id"] == "req1"
        assert "actions" in res_a
        assert "actions_update" in res_a
        assert len(res_a["actions"]) == 3
        assert len(res_a["actions_update"]) == 3
        # 原文通道产出的待办均标记 origin="ai"
        assert all(act["origin"] == "ai" for act in res_a["actions"])
        # owner 缺失的条目保留，owner=None
        assert res_a["actions"][2]["owner"] is None

        # 原始 actions 字段保留原话
        assert res_a["actions"][0]["deadline"] == "明天18:00"
        # actions_update 回填了绝对时间
        assert res_a["actions_update"][0]["deadline_display"] == "2026/10/31 18:00"
        assert res_a["actions_update"][0]["deadline"] == "2026-10-31T18:00:00+08:00"

        # 验证 data.text 返回平铺待办且 file_name 对齐
        assert res_a["data"]["file_name"] == "actions_update.json"
        assert isinstance(res_a["data"]["text"], list)
        assert res_a["data"]["text"] == res_a["actions_update"]

        # 验证落盘文件：actions.json 与 actions_update.json 均为纯平铺数组
        assert out_file_a.is_file()
        disk_data_a = json.loads(out_file_a.read_text(encoding="utf-8"))
        assert isinstance(disk_data_a, list)
        assert len(disk_data_a) == 3

        out_file_update_a = out_file_a.parent / "actions_update.json"
        assert out_file_update_a.is_file()
        disk_update_a = json.loads(out_file_update_a.read_text(encoding="utf-8"))
        assert isinstance(disk_update_a, list)
        assert len(disk_update_a) == 3
        assert disk_update_a[0]["deadline_display"] == "2026/10/31 18:00"

        # ── 2. 态 B：未提供会议时间（完全跳过 Calendar） ──────────────────
        out_file_b = tmp_path / "user2" / "output" / "req2" / "actions.json"
        res_b = await extract_actions_agent(
            transcript="会议讨论实录...",
            meeting_start_time="",  # 空串
            extra={},
            user_id="user2",
            request_id="req2",
            output_path=out_file_b,
            llm_client=mock_client,
        )

        assert res_b["code"] == 0
        assert res_b["message"] == "success"
        assert res_b["request_id"] == "req2"
        assert "actions" in res_b
        assert "actions_update" not in res_b
        assert res_b["monitor"]["calendar_executed"] is False
        assert len(res_b["actions"]) == 3
        assert all(act["origin"] == "ai" for act in res_b["actions"])

        # 验证 data.text 返回平铺待办且 file_name 对齐
        assert res_b["data"]["file_name"] == "actions.json"
        assert isinstance(res_b["data"]["text"], list)
        assert res_b["data"]["text"] == res_b["actions"]

        # 验证落盘文件：仅生成 actions.json 纯平铺数组，不生成 actions_update.json
        assert out_file_b.is_file()
        disk_data_b = json.loads(out_file_b.read_text(encoding="utf-8"))
        assert isinstance(disk_data_b, list)
        assert len(disk_data_b) == 3

        out_file_update_b = out_file_b.parent / "actions_update.json"
        assert not out_file_update_b.is_file()

    asyncio.run(_test())


def test_extract_actions_agent_invalid_time_raises(tmp_path: Path):
    """严格 time 契约：非法 meeting_start_time / extra.time 必须在调用 LLM 前抛
    MeetingTimeFormatError，不再静默降级为态 B。"""
    mock_client = MagicMock()
    mock_client.chat_json = AsyncMock(return_value={"actions": []})

    async def _test():
        # 1) meeting_start_time 非法（斜杠日期）
        with pytest.raises(MeetingTimeFormatError):
            await extract_actions_agent(
                transcript="会议讨论实录...",
                meeting_start_time="2026/11/13 14:00",
                user_id="user_bad_a",
                request_id="req_bad_a",
                output_path=tmp_path / "bad_a" / "actions.json",
                llm_client=mock_client,
            )

        # 2) meeting_start_time 非法（形态合法但日期不存在）
        with pytest.raises(MeetingTimeFormatError):
            await extract_actions_agent(
                transcript="会议讨论实录...",
                meeting_start_time="2026-02-30 10:00",
                user_id="user_bad_b",
                request_id="req_bad_b",
                output_path=tmp_path / "bad_b" / "actions.json",
                llm_client=mock_client,
            )

        # 3) extra.time 非法（未传 meeting_start_time，回落到 extra.time）
        with pytest.raises(MeetingTimeFormatError):
            await extract_actions_agent(
                transcript="会议讨论实录...",
                extra={"time": "2026-11-13"},
                user_id="user_bad_c",
                request_id="req_bad_c",
                output_path=tmp_path / "bad_c" / "actions.json",
                llm_client=mock_client,
            )

        # 非法时间应在 LLM 调用前被拦截
        mock_client.chat_json.assert_not_called()

    asyncio.run(_test())


def test_extract_actions_agent_empty_time_still_state_b(tmp_path: Path):
    """空 / 纯空白 time 仍走态 B：跳过 Calendar，不产生 actions_update。"""
    mock_client = MagicMock()
    mock_client.chat_json = AsyncMock(
        return_value={
            "actions": [
                {
                    "title": "方案编写",
                    "item": "梳理总体技术架构设计方案",
                    "owner": "王五",
                    "deadline": "下周五",
                }
            ]
        }
    )

    async def _test():
        for idx, kwargs in enumerate(
            [
                {"meeting_start_time": "", "extra": {}},
                {"meeting_start_time": "   ", "extra": {}},
                {"meeting_start_time": "", "extra": {"time": "   "}},
            ]
        ):
            res = await extract_actions_agent(
                transcript="会议讨论实录...",
                user_id=f"user_empty_{idx}",
                request_id=f"req_empty_{idx}",
                output_path=tmp_path / f"empty_{idx}" / "actions.json",
                llm_client=mock_client,
                **kwargs,
            )
            assert res["monitor"]["calendar_executed"] is False
            assert "actions_update" not in res
            assert res["data"]["file_name"] == "actions.json"
            assert len(res["actions"]) == 1

    asyncio.run(_test())


def test_extract_actions_agent_rejects_non_list_actions_text(tmp_path: Path):
    """严格类型契约：texts['actions_text'] 存在但不是 list -> 在调用 LLM 前抛 ValueError。"""
    mock_client = MagicMock()
    mock_client.chat_json = AsyncMock(return_value={"actions": []})

    async def _test():
        with pytest.raises(ValueError, match="actions_text 必须是非空字符串组成的数组"):
            await extract_actions_agent(
                transcript="会议讨论实录...",
                texts={"actions_text": "not-a-list"},
                user_id="user_bad_text",
                request_id="req_bad_text",
                output_path=tmp_path / "bad_text" / "actions.json",
                llm_client=mock_client,
            )

        # 类型校验发生在 LLM 调用之前
        mock_client.chat_json.assert_not_called()

    asyncio.run(_test())


# ── 阶段五：双通道（用户通道 + 原文通道）编排层单测 ──────────────────────────

_USER_MARKER = "用户标记待办结构化专家"
_AI_MARKER = "会议待办事项提取专家"


def _make_dual_channel_client(
    *,
    ai_response=None,
    user_response=None,
    ai_error=None,
    user_error=None,
):
    """构造能按 system_prompt 区分两个通道的 mock LLM 客户端。

    返回 (client, calls)，calls 记录每个通道被调用次数，便于验证重试行为。
    """
    calls = {"ai": 0, "user": 0}

    async def _chat_json(*args, **kwargs):
        system_prompt = kwargs.get("system_prompt", "") or ""
        if _USER_MARKER in system_prompt:
            calls["user"] += 1
            if user_error is not None:
                raise user_error
            return user_response
        if _AI_MARKER in system_prompt:
            calls["ai"] += 1
            if ai_error is not None:
                raise ai_error
            return ai_response
        raise AssertionError(f"unexpected system_prompt: {system_prompt[:40]!r}")

    mock_client = MagicMock()
    mock_client.chat_json = AsyncMock(side_effect=_chat_json)
    return mock_client, calls


def _action(
    item: str,
    *,
    title: str | None = None,
    owner=None,
    deadline=None,
    collaborators=None,
    acceptance_criteria=None,
    dependency=None,
):
    return {
        "title": title if title is not None else item[:12],
        "item": item,
        "owner": owner,
        "deadline": deadline,
        "collaborators": collaborators or [],
        "acceptance_criteria": acceptance_criteria,
        "dependency": dependency,
    }


def test_extract_actions_agent_dual_channel_merges_duplicate(tmp_path: Path):
    """双通道成功：用户条目与 AI 条目重复时合并为一条，origin=user，AI 补缺；AI-only 保留 origin=ai。"""
    user_resp = {
        "actions": [_action("提交测试报告", owner=None, deadline=None)],
    }
    ai_resp = {
        "actions": [
            _action(
                "提交测试报告",
                owner="张三",
                deadline="下周五",
                acceptance_criteria="通过评审",
                collaborators=["李四"],
            ),
            _action("准备预发环境", owner="李四"),
        ],
    }
    client, calls = _make_dual_channel_client(ai_response=ai_resp, user_response=user_resp)

    async def _test():
        res = await extract_actions_agent(
            transcript="会议原文...",
            texts={"actions_text": ["提交测试报告"]},
            user_id="u_dual_merge",
            request_id="r_dual_merge",
            output_path=tmp_path / "dual_merge" / "actions.json",
            llm_client=client,
        )
        assert len(res["actions"]) == 2
        merged = res["actions"][0]
        assert merged["origin"] == "user"
        assert merged["item"] == "提交测试报告"
        assert merged["owner"] == "张三"
        assert merged["deadline"] == "下周五"
        assert merged["acceptance_criteria"] == "通过评审"
        assert merged["collaborators"] == ["李四"]

        ai_only = res["actions"][1]
        assert ai_only["origin"] == "ai"
        assert ai_only["item"] == "准备预发环境"

        # 两通道各成功一次，无重试
        assert calls == {"ai": 1, "user": 1}

    asyncio.run(_test())


def test_extract_actions_agent_monitor_counts(tmp_path: Path):
    """monitor 六项计数：user_input / user_output / ai_output / merged / dropped / fallback。"""
    user_resp = {"actions": [_action("提交测试报告")]}
    ai_resp = {
        "actions": [
            _action("提交测试报告", owner="张三", deadline="下周五"),
            _action("准备预发环境", owner="李四"),
        ],
    }
    client, _ = _make_dual_channel_client(ai_response=ai_resp, user_response=user_resp)

    async def _test():
        res = await extract_actions_agent(
            transcript="会议原文...",
            texts={"actions_text": ["提交测试报告"]},
            user_id="u_monitor",
            request_id="r_monitor",
            output_path=tmp_path / "monitor" / "actions.json",
            llm_client=client,
        )
        monitor = res["monitor"]
        assert monitor["user_input_count"] == 1
        assert monitor["user_output_count"] == 1
        assert monitor["ai_output_count"] == 1
        assert monitor["merged_count"] == 1
        assert monitor["dropped_count"] == 0
        assert monitor["user_fallback_count"] == 0
        assert monitor["ai_ownerless_total"] == 0
        assert monitor["ai_ownerless_capped"] == 0
        assert monitor["total_count"] == 2

    asyncio.run(_test())


def _ownerless(item: str, **kwargs):
    """构造无 owner 的 AI 待办（可选字段默认全空 -> 空值数 4）。"""
    action = _action(item, owner=None, **kwargs)
    action["origin"] = "ai"
    return action


def test_cap_ownerless_ai_sorts_within_original_slots():
    """k<=5：组内按可选字段空值数升序，非 ownerless 条目位置不变。"""
    actions = [
        {"item": "用户待办", "title": "用户待办", "owner": None, "origin": "user"},
        _action("有主责AI", owner="张三"),  # 空值数 3（本身可选字段全空，但 owner 不参与）
        _ownerless("空值4"),  # 4
        _ownerless(
            "空值0",
            deadline="下周五",
            collaborators=["李四"],
            acceptance_criteria="通过评审",
            dependency="方案确认",
        ),
        _action("有主责AI2", owner="王五"),
    ]
    result, total, capped = _cap_ownerless_ai(actions)
    assert total == 2 and capped == 0
    assert [act["item"] for act in result] == ["用户待办", "有主责AI", "空值0", "空值4", "有主责AI2"]


def test_cap_ownerless_ai_keeps_top5_and_drops_tail_slots():
    """k>5：保留空值最少的 5 条回填原槽位，剩余槽位删除；其它条目相对顺序不变。"""
    actions = [
        _action("有主责AI", owner="张三"),
        _ownerless("空值4a"),  # 4
        _ownerless("空值0", deadline="下周五"),  # 3
        _ownerless("空值1", deadline="下周五", collaborators=["李四"]),  # 2
        _ownerless("空值2", deadline="下周五", collaborators=["李四"], acceptance_criteria="通过"),  # 1
        _ownerless(
            "空值最低",
            deadline="下周五",
            collaborators=["李四"],
            acceptance_criteria="通过",
            dependency="依赖",
        ),  # 0
        _ownerless("空值4b"),  # 4
    ]
    result, total, capped = _cap_ownerless_ai(actions)
    assert total == 6 and capped == 1
    # 槽位 1..5 回填排序结果；槽位 6 删除
    assert [act["item"] for act in result] == [
        "有主责AI",
        "空值最低",
        "空值2",
        "空值1",
        "空值0",
        "空值4a",
    ]


def test_cap_ownerless_ai_ties_keep_model_order_and_ignore_user():
    """同空值数保持原顺序；origin=user 的 null-owner 不参与。"""
    actions = [
        _ownerless("A4-first"),
        {"item": "用户无主责", "title": "用户无主责", "owner": None, "origin": "user"},
        _ownerless("A4-second"),
    ]
    result, total, capped = _cap_ownerless_ai(actions)
    assert total == 2 and capped == 0
    assert [act["item"] for act in result] == ["A4-first", "用户无主责", "A4-second"]


def test_cap_ownerless_ai_counts_empty_collaborators():
    """collaborators=[] 计为空值：有配合方的条目排前。"""
    actions = [
        _ownerless("无配合方", deadline="下周五", acceptance_criteria="通过", dependency="依赖"),
        _ownerless(
            "有配合方",
            deadline="下周五",
            collaborators=["李四"],
            acceptance_criteria="通过",
            dependency="依赖",
        ),
    ]
    result, _, _ = _cap_ownerless_ai(actions)
    assert [act["item"] for act in result] == ["有配合方", "无配合方"]


def test_cap_ownerless_ai_max_is_five():
    assert AI_OWNERLESS_MAX == 5


def test_extract_actions_agent_caps_ownerless_ai(tmp_path: Path):
    """端到端：原文通道 6 条无 owner 待办，最终只保留空值最少的 5 条。"""
    ai_resp = {
        "actions": [
            _ownerless("空值4a"),
            _ownerless("空值0", deadline="下周五", collaborators=["李四"],
                      acceptance_criteria="通过", dependency="依赖"),
            _ownerless("空值4b"),
            _ownerless("空值1", deadline="下周五", collaborators=["李四"],
                      acceptance_criteria="通过"),
            _ownerless("空值4c"),
            _ownerless("空值4d"),
        ],
    }
    client, _ = _make_dual_channel_client(ai_response=ai_resp)

    async def _test():
        res = await extract_actions_agent(
            transcript="会议原文...",
            texts={"actions_text": []},
            user_id="u_cap",
            request_id="r_cap",
            output_path=tmp_path / "cap" / "actions.json",
            llm_client=client,
        )
        assert len(res["actions"]) == 5
        assert [act["item"] for act in res["actions"]] == [
            "空值0",
            "空值1",
            "空值4a",
            "空值4b",
            "空值4c",
        ]
        monitor = res["monitor"]
        assert monitor["ai_ownerless_total"] == 6
        assert monitor["ai_ownerless_capped"] == 1
        assert monitor["total_count"] == 5

    asyncio.run(_test())


def test_extract_actions_agent_empty_actions_text_only_ai_channel(tmp_path: Path):
    """actions_text 为空：只调用原文通道，输出全部 origin=ai。"""
    ai_resp = {"actions": [_action("准备预发环境", owner="李四")]}
    client, calls = _make_dual_channel_client(ai_response=ai_resp)

    async def _test():
        res = await extract_actions_agent(
            transcript="会议原文...",
            texts={"actions_text": []},
            user_id="u_ai_only",
            request_id="r_ai_only",
            output_path=tmp_path / "ai_only" / "actions.json",
            llm_client=client,
        )
        assert calls == {"ai": 1, "user": 0}
        assert len(res["actions"]) == 1
        assert all(act["origin"] == "ai" for act in res["actions"])
        monitor = res["monitor"]
        assert monitor["user_input_count"] == 0
        assert monitor["user_output_count"] == 0
        assert monitor["ai_output_count"] == 1
        assert monitor["merged_count"] == 0
        assert monitor["user_fallback_count"] == 0

    asyncio.run(_test())


def test_extract_actions_agent_user_channel_failure_fallback(tmp_path: Path):
    """用户通道失败（重试后仍失败）：每条输入生成兜底 user 条目，AI 条目仍输出，fallback 计数正确。"""
    ai_resp = {"actions": [_action("组织核心链路压测", owner="张三")]}
    client, calls = _make_dual_channel_client(
        ai_response=ai_resp, user_error=RuntimeError("user channel down")
    )
    inputs = ["提交测试报告", "准备预发环境"]

    async def _test():
        res = await extract_actions_agent(
            transcript="会议原文...",
            texts={"actions_text": inputs},
            user_id="u_user_fail",
            request_id="r_user_fail",
            output_path=tmp_path / "user_fail" / "actions.json",
            llm_client=client,
        )
        # 用户通道重试一次 -> 共 2 次调用；原文通道成功 1 次
        assert calls == {"ai": 1, "user": 2}

        user_entries = [a for a in res["actions"] if a["origin"] == "user"]
        ai_entries = [a for a in res["actions"] if a["origin"] == "ai"]
        assert len(user_entries) == 2
        assert [a["item"] for a in user_entries] == inputs
        assert all(a["owner"] is None for a in user_entries)
        assert len(ai_entries) == 1
        assert ai_entries[0]["item"] == "组织核心链路压测"

        monitor = res["monitor"]
        assert monitor["user_fallback_count"] == 2
        assert monitor["user_output_count"] == 2
        assert monitor["ai_output_count"] == 1
        assert monitor["dropped_count"] == 0

    asyncio.run(_test())


def test_extract_actions_agent_ai_channel_failure_keeps_user(tmp_path: Path):
    """原文通道失败（重试后仍失败）：用户条目仍输出，ai_output_count=0。"""
    user_resp = {"actions": [_action("提交测试报告")]}
    client, calls = _make_dual_channel_client(
        user_response=user_resp, ai_error=RuntimeError("ai channel down")
    )

    async def _test():
        res = await extract_actions_agent(
            transcript="会议原文...",
            texts={"actions_text": ["提交测试报告"]},
            user_id="u_ai_fail",
            request_id="r_ai_fail",
            output_path=tmp_path / "ai_fail" / "actions.json",
            llm_client=client,
        )
        # 原文通道重试一次 -> 共 2 次调用；用户通道成功 1 次
        assert calls == {"ai": 2, "user": 1}
        assert len(res["actions"]) == 1
        assert res["actions"][0]["origin"] == "user"
        assert res["actions"][0]["item"] == "提交测试报告"
        assert res["monitor"]["ai_output_count"] == 0
        assert res["monitor"]["user_output_count"] == 1
        assert res["monitor"]["user_fallback_count"] == 0

    asyncio.run(_test())


def test_extract_actions_agent_both_channels_failure_no_raise(tmp_path: Path):
    """两个通道都失败：用户条目兜底输出，不抛异常，AI 输出为 0。"""
    client, calls = _make_dual_channel_client(
        ai_error=RuntimeError("ai down"), user_error=RuntimeError("user down")
    )
    inputs = ["提交测试报告", "准备预发环境"]

    async def _test():
        res = await extract_actions_agent(
            transcript="会议原文...",
            texts={"actions_text": inputs},
            user_id="u_both_fail",
            request_id="r_both_fail",
            output_path=tmp_path / "both_fail" / "actions.json",
            llm_client=client,
        )
        assert calls == {"ai": 2, "user": 2}
        assert len(res["actions"]) == 2
        assert all(a["origin"] == "user" for a in res["actions"])
        assert [a["item"] for a in res["actions"]] == inputs
        monitor = res["monitor"]
        assert monitor["user_fallback_count"] == 2
        assert monitor["ai_output_count"] == 0
        assert monitor["user_output_count"] == 2

    asyncio.run(_test())


def test_extract_actions_agent_coverage_dropped_logged(tmp_path: Path, caplog):
    """覆盖校验：用户通道输出未覆盖某条输入 -> dropped_count>0 且记录 [ACTIONS:USER:DROPPED]。"""
    caplog.set_level(logging.INFO, logger="tasks.actions.agent")
    inputs = ["提交测试报告", "核对年度财务报表数据"]
    # 用户通道只覆盖第一条，第二条被丢弃
    user_resp = {"actions": [_action("提交测试报告")]}
    client, _ = _make_dual_channel_client(ai_response={"actions": []}, user_response=user_resp)

    async def _test():
        res = await extract_actions_agent(
            transcript="会议原文...",
            texts={"actions_text": inputs},
            user_id="u_dropped",
            request_id="r_dropped",
            output_path=tmp_path / "dropped" / "actions.json",
            llm_client=client,
        )
        assert res["monitor"]["dropped_count"] == 1
        assert len(res["actions"]) == 1
        assert res["actions"][0]["origin"] == "user"

    asyncio.run(_test())

    dropped_logs = [
        record.getMessage()
        for record in caplog.records
        if "[ACTIONS:USER:DROPPED]" in record.getMessage()
    ]
    assert len(dropped_logs) == 1
    assert "核对年度财务报表数据" in dropped_logs[0]


def test_extract_actions_agent_state_a_actions_update_origin(tmp_path: Path):
    """态 A：存在 actions_update，deadline 带 +08:00，origin 保留。"""
    user_resp = {"actions": [_action("提交测试报告", owner=None, deadline=None)]}
    ai_resp = {
        "actions": [
            _action("提交测试报告", owner="张三", deadline="明天18:00"),
            _action("准备预发环境", owner="李四", deadline="下周五"),
        ]
    }
    client, _ = _make_dual_channel_client(ai_response=ai_resp, user_response=user_resp)

    async def _test():
        res = await extract_actions_agent(
            transcript="会议原文...",
            meeting_start_time="2026-10-30 10:00:00",
            texts={"actions_text": ["提交测试报告"]},
            user_id="u_state_a",
            request_id="r_state_a",
            output_path=tmp_path / "state_a" / "actions.json",
            llm_client=client,
        )
        assert "actions_update" in res
        updates = res["actions_update"]
        assert len(updates) == 2

        assert updates[0]["origin"] == "user"
        assert updates[0]["deadline"] == "2026-10-31T18:00:00+08:00"
        assert updates[0]["deadline"].endswith("+08:00")

        assert updates[1]["origin"] == "ai"
        assert updates[1]["deadline"] == "2026-11-06T18:00:00+08:00"
        assert updates[1]["deadline"].endswith("+08:00")

    asyncio.run(_test())


def test_extract_actions_agent_state_b_eight_fields(tmp_path: Path):
    """态 B：无 actions_update，条目保持标准 8 字段。"""
    ai_resp = {"actions": [_action("准备预发环境", owner="李四", deadline="下周五")]}
    client, _ = _make_dual_channel_client(ai_response=ai_resp)

    async def _test():
        res = await extract_actions_agent(
            transcript="会议原文...",
            texts={},
            user_id="u_state_b",
            request_id="r_state_b",
            output_path=tmp_path / "state_b" / "actions.json",
            llm_client=client,
        )
        assert "actions_update" not in res
        assert len(res["actions"]) == 1
        assert set(res["actions"][0].keys()) == set(STANDARD_ACTION_FIELDS)
        assert res["actions"][0]["origin"] == "ai"

    asyncio.run(_test())


def test_extract_actions_agent_empty_transcript_raises(tmp_path: Path):
    """transcript 为空时必须在调用 LLM 前直接报错。"""
    client, calls = _make_dual_channel_client()

    async def _test():
        with pytest.raises(ValueError, match="transcript 不能为空"):
            await extract_actions_agent(
                transcript="   ",
                texts={"actions_text": ["提交测试报告"]},
                output_path=tmp_path / "empty_tr" / "actions.json",
                llm_client=client,
            )
        assert calls == {"ai": 0, "user": 0}

    asyncio.run(_test())


