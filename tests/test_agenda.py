"""议程结构化解析纯算法自测（会前既定议程的解析、清洗与强类型化）。

议程与实录的对齐（实质讨论判定、议题归属、开讲顺序）由大模型基于语义自行完成，
本地不做任何议题划分打标——故此处仅覆盖 parser 层的议程获取与结构化能力。
"""
import sys
from pathlib import Path

DEMO_ROOT = Path(__file__).resolve().parent.parent
if str(DEMO_ROOT) not in sys.path:
    sys.path.insert(0, str(DEMO_ROOT))

from tasks.minutes.agenda import (
    clean_presenter_names,
    ensure_agenda_plan,
    parse_agenda_text,
)


def test_clean_presenter_names():
    """测试汇报人人名清洗 (工号、前缀、空格拆分)."""
    assert clean_presenter_names("汇报人: 张三 00585440") == ["张三"]
    assert clean_presenter_names("李四 00939670; 王五") == ["李四", "王五"]
    assert clean_presenter_names("Presenter: Alice Chen") == ["Alice Chen"]


def test_parse_markdown_table_agenda():
    """测试 Markdown 管道表格解析."""
    table = """
| 序号 | 议题全称 | 汇报人 | 时长 |
| --- | --- | --- | --- |
| 1 | 核心交易链路重构方案 | 张三 008899 | 30min |
| 2 | 跨机房容灾部署规划 | 李四 | 20min |
    """.strip()

    plan = parse_agenda_text(table)
    assert len(plan.items) == 2
    assert plan.items[0].seq == "01"
    assert plan.items[0].title == "核心交易链路重构方案"
    assert plan.items[0].presenters == ["张三"]
    assert plan.items[1].seq == "02"
    assert plan.items[1].title == "跨机房容灾部署规划"
    assert plan.items[1].presenters == ["李四"]


def test_parse_list_agenda():
    """测试列表格式议程解析."""
    text_list = """
1. 用户增长策略与渠道分析 汇报人：王海
2. 运营成本精细化管控 汇报人：刘芳 001234
    """.strip()

    plan = parse_agenda_text(text_list)
    assert len(plan.items) == 2
    assert plan.items[0].title == "用户增长策略与渠道分析"
    assert plan.items[0].presenters == ["王海"]
    assert plan.items[1].title == "运营成本精细化管控"
    assert plan.items[1].presenters == ["刘芳"]


def test_ensure_agenda_plan_from_vlm_dict():
    """测试从 VLM 视觉返回的字典格式解析."""
    vlm_dict = {
        "theme": "2026架构研讨会",
        "attendees": ["张三", "李四"],
        "items": [
            {"seq": "01", "title": "微服务治理演进", "presenters": ["赵工"]},
            {"seq": "02", "title": "茶歇合影留念", "presenters": []},
        ],
    }
    plan = ensure_agenda_plan(vlm_dict)
    assert plan.meta.theme == "2026架构研讨会"
    assert len(plan.items) == 2
    assert plan.items[0].title == "微服务治理演进"


def test_ensure_agenda_plan_deprecated_keys_raise():
    """严格校验：传入废弃别名 agenda_items 或 presenter/topic/speaker 必须报错."""
    import pytest

    with pytest.raises(ValueError, match="仅支持 items"):
        ensure_agenda_plan({"agenda_items": [{"title": "议题"}]})

    with pytest.raises(ValueError, match="仅支持 title, presenters"):
        ensure_agenda_plan({"items": [{"title": "议题", "speaker": "张三"}]})

    with pytest.raises(ValueError, match="仅支持 title, presenters"):
        ensure_agenda_plan({"items": [{"title": "议题", "presenter": "张三"}]})

    with pytest.raises(ValueError, match="仅支持 title, presenters"):
        ensure_agenda_plan({"items": [{"topic": "议题", "presenters": []}]})
