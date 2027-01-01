"""待办数据模型与期限解析单元测试。

覆盖点：
- Calendar Fast-Path 规则匹配与确定性日历工具计算；
- enrich_actions_deadlines 批量绝对时间回填；
- _format_iso_deadline ISO 归一化（具体时刻/纯日期/time_slot 映射/空值）；
- normalize_action_item 7 字段规范化（origin/owner 兼容/标题回退/非法 origin）。
"""
import asyncio
import sys
from pathlib import Path

DEMO_ROOT = Path(__file__).resolve().parent.parent
if str(DEMO_ROOT) not in sys.path:
    sys.path.insert(0, str(DEMO_ROOT))

import pytest
from infra.calendar.enrich import _format_iso_deadline, enrich_actions_deadlines
from infra.calendar.fast_path import try_fast_extract
from infra.calendar.tool import resolve_deadline
from tasks.actions.agent import (
    STANDARD_ACTION_FIELDS,
    normalize_action_item,
)


def test_calendar_fast_path_and_tool():
    """测试 Fast-Path 规则匹配与确定性日历工具计算。"""
    # 锚点：2026-10-30 10:00:00 (周五)
    anchor = "2026-10-30 10:00:00"

    # 1. 明天18:00
    ir_tomorrow = try_fast_extract(0, "明天18:00")
    assert ir_tomorrow is not None
    assert ir_tomorrow.status == "resolved"
    res_tomorrow = resolve_deadline(anchor, ir_tomorrow)
    assert res_tomorrow.deadline == "2026/10/31 18:00"
    assert res_tomorrow.kind == "datetime"

    # 2. 下周五
    ir_next_fri = try_fast_extract(1, "下周五")
    assert ir_next_fri is not None
    assert ir_next_fri.status == "resolved"
    res_next_fri = resolve_deadline(anchor, ir_next_fri)
    assert res_next_fri.deadline == "2026/11/06"
    assert res_next_fri.kind == "date"

    # 3. 本月底
    ir_month_end = try_fast_extract(2, "本月底")
    assert ir_month_end is not None
    assert ir_month_end.status == "resolved"
    res_month_end = resolve_deadline(anchor, ir_month_end)
    assert res_month_end.deadline == "2026/10/31"

    # 4. 尽快 (无明确时间)
    ir_asap = try_fast_extract(3, "尽快处理")
    assert ir_asap is not None
    assert ir_asap.status == "none"
    res_asap = resolve_deadline(anchor, ir_asap)
    assert res_asap.deadline is None


def test_enrich_actions_deadlines_batch():
    """测试待办事项 1:1 绝对时间批量回填。"""
    actions = [
        {"title": "任务1", "deadline": "明天18:00"},
        {"title": "任务2", "deadline": "下周五"},
        {"title": "任务3", "deadline": "尽快"},
        {"title": "任务4", "deadline": None},
    ]

    async def _test():
        res = await enrich_actions_deadlines(
            actions=actions,
            meeting_start_time="2026-10-30 10:00:00",
            use_fast_path=True,
        )
        assert len(res) == 4

        # 任务1：明天18:00
        assert res[0]["deadline_raw"] == "明天18:00"
        assert res[0]["deadline_display"] == "2026/10/31 18:00"
        assert res[0]["deadline"] == "2026-10-31T18:00:00+08:00"

        # 任务2：下周五
        assert res[1]["deadline_raw"] == "下周五"
        assert res[1]["deadline_display"] == "2026/11/06"
        assert res[1]["deadline"] == "2026-11-06T18:00:00+08:00"

        # 任务3：尽快 -> None
        assert res[2]["deadline_raw"] == "尽快"
        assert res[2]["deadline"] is None

        # 任务4：None -> None
        assert res[3]["deadline_raw"] is None
        assert res[3]["deadline"] is None

    asyncio.run(_test())


def test_format_iso_deadline_specific_datetime():
    """具体日期时间 -> 归一化为 YYYY-MM-DDTHH:MM:SS+08:00。"""
    # HH:MM 自动补齐秒
    assert _format_iso_deadline({"deadline": "2026/10/31 18:00"}) == "2026-10-31T18:00:00+08:00"
    # 已含秒的具体时刻保持不变
    assert _format_iso_deadline({"deadline": "2026/10/31 18:00:00"}) == "2026-10-31T18:00:00+08:00"
    # 斜杠日期统一替换为短横线
    assert _format_iso_deadline({"deadline": "2026/01/01 00:00"}) == "2026-01-01T00:00:00+08:00"


def test_format_iso_deadline_pure_date_defaults_to_18():
    """纯日期且无 time_slot -> 默认 18:00:00 并绑定 +08:00。"""
    assert _format_iso_deadline({"deadline": "2026/11/06"}) == "2026-11-06T18:00:00+08:00"
    assert _format_iso_deadline({"deadline": "2026/11/06", "time_slot": None}) == "2026-11-06T18:00:00+08:00"


@pytest.mark.parametrize(
    "slot,expected_time",
    [
        ("上午", "12:00:00"),
        ("中午", "13:00:00"),
        ("下午", "18:00:00"),
        ("下班前", "18:00:00"),
        ("晚上", "23:59:59"),
    ],
)
def test_format_iso_deadline_time_slot_mapping(slot, expected_time):
    """纯日期 + time_slot -> 映射到对应时刻并绑定 +08:00。"""
    assert (
        _format_iso_deadline({"deadline": "2026/11/06", "time_slot": slot})
        == f"2026-11-06T{expected_time}+08:00"
    )


def test_format_iso_deadline_none_cases():
    """无 deadline / 空值 -> None（不产生时间戳）。"""
    assert _format_iso_deadline({}) is None
    assert _format_iso_deadline({"deadline": None}) is None
    assert _format_iso_deadline({"deadline": ""}) is None


def test_normalize_action_item():
    """测试 7 字段规范化：无责任人条目保留但 owner 置 null。"""
    # 正常完整项
    valid_raw = {
        "title": "架构压测",
        "item": "组织核心链路压测",
        "owner": "张三",
        "deadline": "下周五",
        "collaborators": ["李四", "王五"],
        "acceptance_criteria": "TPS > 5000",
        "dependency": "部署完成",
    }
    norm = normalize_action_item(valid_raw)
    assert norm is not None
    assert norm["title"] == "架构压测"
    assert norm["owner"] == "张三"
    assert norm["collaborators"] == ["李四", "王五"]
    # 默认 origin="ai"，返回值需携带 origin 标记
    assert norm["origin"] == "ai"

    # 缺少责任人 -> owner 归一为 None，条目仍保留（origin="ai"）
    no_owner = {
        "title": "泛泛讨论",
        "item": "大家要重视安全",
        "owner": None,
    }
    no_owner_norm = normalize_action_item(no_owner)
    assert no_owner_norm is not None
    assert no_owner_norm["owner"] is None
    assert no_owner_norm["origin"] == "ai"

    # 事项正文为空 -> 过滤
    invalid_no_item = {
        "title": "空任务",
        "item": "",
        "owner": "张三",
    }
    assert normalize_action_item(invalid_no_item) is None


@pytest.mark.parametrize(
    "owner",
    [None, "", "   ", "null", "none", "未指定", "待定"],
)
def test_normalize_action_item_ai_owner_optional(owner):
    """origin="ai"：owner 缺失/空/占位符 -> owner=None，条目保留。"""
    raw = {"title": "安全巡检", "item": "组织安全巡检", "owner": owner}
    norm = normalize_action_item(raw, origin="ai")
    assert norm is not None
    assert norm["owner"] is None
    assert norm["origin"] == "ai"


def test_normalize_action_item_user_owner_optional():
    """origin="user"：owner 可为空，条目保留且 owner=None，origin 标记为 user。"""
    raw = {"title": "提交测试报告", "item": "提交测试报告", "owner": None}
    norm = normalize_action_item(raw, origin="user")
    assert norm is not None
    assert norm["owner"] is None
    assert norm["origin"] == "user"
    assert norm["item"] == "提交测试报告"


def test_normalize_action_item_user_title_item_fallback():
    """origin="user"：item 缺失回退 title；title 缺失取 item 前 12 字。"""
    # item 缺失，回退 title
    raw_item_missing = {"title": "整理测试文档", "owner": None}
    norm_a = normalize_action_item(raw_item_missing, origin="user")
    assert norm_a is not None
    assert norm_a["item"] == "整理测试文档"
    assert norm_a["title"] == "整理测试文档"

    # title 缺失，取 item 前 12 字
    raw_title_missing = {"item": "这是一个很长的待办事项描述内容", "owner": None}
    norm_b = normalize_action_item(raw_title_missing, origin="user")
    assert norm_b is not None
    assert norm_b["title"] == raw_title_missing["item"][:12]
    assert norm_b["item"] == raw_title_missing["item"]

    # item / title 均为空 -> 过滤
    assert normalize_action_item({"title": "", "item": "", "owner": None}, origin="user") is None


def test_normalize_action_item_invalid_origin_raises():
    """origin 非 user/ai -> ValueError。"""
    with pytest.raises(ValueError, match="origin"):
        normalize_action_item({"title": "x", "item": "x", "owner": "张三"}, origin="robot")


def test_standard_action_fields_contains_origin():
    """标准字段集合已纳入 origin。"""
    assert "origin" in STANDARD_ACTION_FIELDS
