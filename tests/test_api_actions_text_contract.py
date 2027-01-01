"""API 业务字段契约测试 (FastAPI TestClient):
验证 POST /api/agent/v1(/stream) 请求体中业务字段的强类型契约：
1. actions 任务的 actions_text 双通道合并与数组类型契约；
2. minutes 任务的 actions_text 禁用契约（缺失/空值 200，非空 422）；
3. extra.agenda_plan 强类型契约（title 必填、禁用废弃别名）。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

DEMO_ROOT = Path(__file__).resolve().parent.parent
if str(DEMO_ROOT) not in sys.path:
    sys.path.insert(0, str(DEMO_ROOT))

from main import app

client = TestClient(app)


@patch("infra.llm.client.LLMClient.chat_json")
def test_actions_text_in_actions_agent(mock_chat_json):
    """actions_text 双通道：用户通道 + 原文通道并行。

    重复条目合并为一条（origin=user，owner/deadline 由 AI 补缺），
    AI-only 条目保留 origin=ai，monitor 计数正确。
    """

    async def _side_effect(*args, **kwargs):
        system_prompt = kwargs.get("system_prompt", "") or ""
        if "用户标记待办结构化专家" in system_prompt:
            return {
                "actions": [
                    {
                        "title": "合同确认",
                        "item": "EPC需提供合同确认函",
                        "owner": None,
                        "deadline": None,
                    }
                ]
            }
        if "会议待办事项提取专家" in system_prompt:
            return {
                "actions": [
                    {
                        "title": "合同确认",
                        "item": "EPC需提供合同确认函",
                        "owner": "王工",
                        "deadline": "下周五",
                    },
                    {
                        "title": "预算审批",
                        "item": "完成预算审批",
                        "owner": "李四",
                        "deadline": None,
                    },
                ]
            }
        raise AssertionError(f"unexpected system_prompt: {system_prompt[:40]!r}")

    mock_chat_json.side_effect = _side_effect

    req_body = {
        "task": "actions",
        "texts": {
            "transcript": "张总：王工，EPC合同确认函抓紧推进一下。王工：好的收到。",
            "actions_text": ["1. EPC需提供合同确认函"],
        },
    }
    headers = {"X-User-Id": "user_test_act_text"}

    response = client.post("/api/agent/v1", json=req_body, headers=headers)
    assert response.status_code == 200
    res = response.json()
    assert res["code"] == 0
    assert len(res["actions"]) == 2

    merged = res["actions"][0]
    assert merged["origin"] == "user"
    assert merged["item"] == "EPC需提供合同确认函"
    assert merged["owner"] == "王工"
    assert merged["deadline"] == "下周五"

    ai_only = res["actions"][1]
    assert ai_only["origin"] == "ai"
    assert ai_only["item"] == "完成预算审批"

    monitor = res["monitor"]
    assert monitor["user_input_count"] == 1
    assert monitor["user_output_count"] == 1
    assert monitor["ai_output_count"] == 1
    assert monitor["merged_count"] == 1
    assert monitor["dropped_count"] == 0
    assert monitor["user_fallback_count"] == 0


@patch("infra.llm.client.LLMClient.chat_json")
def test_actions_text_array_contract_for_actions(mock_chat_json):
    """API 契约：actions 任务下 actions_text 必须是字符串数组（空数组/非空数组 200，字符串 422）."""
    mock_chat_json.return_value = {"actions": []}

    # 1) actions + actions_text [] -> 200
    resp_empty = client.post(
        "/api/agent/v1",
        json={
            "task": "actions",
            "texts": {"transcript": "会议原文...", "actions_text": []},
        },
        headers={"X-User-Id": "user_contract_actions_empty"},
    )
    assert resp_empty.status_code == 200

    # 2) actions + actions_text "" -> 422（actions 下必须为数组）
    resp_str = client.post(
        "/api/agent/v1",
        json={
            "task": "actions",
            "texts": {"transcript": "会议原文...", "actions_text": ""},
        },
        headers={"X-User-Id": "user_contract_actions_str"},
    )
    assert resp_str.status_code == 422

    # 3) actions + actions_text ["a"] -> 200
    resp_list = client.post(
        "/api/agent/v1",
        json={
            "task": "actions",
            "texts": {"transcript": "会议原文...", "actions_text": ["a"]},
        },
        headers={"X-User-Id": "user_contract_actions_list"},
    )
    assert resp_list.status_code == 200


@patch("infra.llm.client.LLMClient.stream_text")
def test_minutes_actions_text_empty_contract(mock_stream):
    """API 契约：minutes 任务下 actions_text 缺失/空串/空数组均 200."""
    async def _mock_stream_tokens(*args, **kwargs):
        yield "# 全文摘要\n内容。"

    mock_stream.side_effect = _mock_stream_tokens

    headers = {"X-User-Id": "user_contract_minutes_empty"}
    common_extra = {"template": "general_minutes"}

    # 缺失
    resp_missing = client.post(
        "/api/agent/v1",
        json={
            "task": "minutes",
            "texts": {"transcript": "会议原文..."},
            "extra": common_extra,
        },
        headers=headers,
    )
    assert resp_missing.status_code == 200

    # 空串
    resp_empty_str = client.post(
        "/api/agent/v1",
        json={
            "task": "minutes",
            "texts": {"transcript": "会议原文...", "actions_text": ""},
            "extra": common_extra,
        },
        headers=headers,
    )
    assert resp_empty_str.status_code == 200

    # 空数组
    resp_empty_list = client.post(
        "/api/agent/v1",
        json={
            "task": "minutes",
            "texts": {"transcript": "会议原文...", "actions_text": []},
            "extra": common_extra,
        },
        headers=headers,
    )
    assert resp_empty_list.status_code == 200


def test_minutes_actions_text_nonempty_contract():
    """API 契约：minutes 任务下 actions_text 非空字符串/非空数组均 422."""
    common_extra = {"template": "general_minutes"}

    # 非空字符串
    resp_str = client.post(
        "/api/agent/v1",
        json={
            "task": "minutes",
            "texts": {"transcript": "会议原文...", "actions_text": "有内容"},
            "extra": common_extra,
        },
        headers={"X-User-Id": "user_contract_minutes_bad_str"},
    )
    assert resp_str.status_code == 422

    # 非空数组
    resp_list = client.post(
        "/api/agent/v1",
        json={
            "task": "minutes",
            "texts": {"transcript": "会议原文...", "actions_text": ["有内容"]},
            "extra": common_extra,
        },
        headers={"X-User-Id": "user_contract_minutes_bad_list"},
    )
    assert resp_list.status_code == 422


def test_agenda_plan_schema_strict_validation():
    """测试 agenda_plan 强类型契约校验: 仅 title 必填，支持标准 items、VLM 直传与合法 JSON."""
    # 1. 最小合法报文: 仅传 title (其他字段自适应缺省)
    req_minimal = {
        "task": "minutes",
        "texts": {"transcript": "发言者1：开会。"},
        "extra": {
            "agenda_plan": {
                "items": [
                    {"title": "自研芯片量产评审"}  # 仅 title
                ]
            }
        }
    }
    resp1 = client.post("/api/agent/v1/stream", json=req_minimal)
    assert resp1.status_code == 200

    # 2. 缺失必填字段 title 时拦截报 422
    req_no_title = {
        "task": "minutes",
        "texts": {"transcript": "发言者1：开会。"},
        "extra": {
            "agenda_plan": {
                "items": [
                    {"seq": "01", "presenters": ["张三"]}  # 缺少核心必填 title
                ]
            }
        }
    }
    resp2 = client.post("/api/agent/v1/stream", json=req_no_title)
    assert resp2.status_code == 422

    # 3. title 为空字符串时拦截报 422
    req_empty_title = {
        "task": "minutes",
        "texts": {"transcript": "发言者1：开会。"},
        "extra": {
            "agenda_plan": {
                "items": [
                    {"title": "   "}
                ]
            }
        }
    }
    resp3 = client.post("/api/agent/v1/stream", json=req_empty_title)
    assert resp3.status_code == 422

    # 4. 非法 JSON 字符串拦截报 422
    req_bad_json = {
        "task": "minutes",
        "texts": {"transcript": "发言者1：开会。"},
        "extra": {
            "agenda_plan": "invalid json string {{"
        }
    }
    resp4 = client.post("/api/agent/v1/stream", json=req_bad_json)
    assert resp4.status_code == 422

    # 5. 合法 JSON 字符串反序列化并通过
    req_json_str = {
        "task": "minutes",
        "texts": {"transcript": "发言者1：开会。"},
        "extra": {
            "agenda_plan": json.dumps({
                "meta": {"theme": "技术例会", "attendees": "张三；李四"},
                "items": [{"title": "算法调优", "presenters": ["李四"]}]
            })
        }
    }
    resp5 = client.post("/api/agent/v1/stream", json=req_json_str)
    assert resp5.status_code == 200

    # 6. 标准 items 格式通过
    req_vlm = {
        "task": "minutes",
        "texts": {"transcript": "发言者1：开会。"},
        "extra": {
            "agenda_plan": {
                "meta": {
                    "theme": "技术评审",
                    "attendees": "张三；李四",
                },
                "items": [
                    {"title": "视觉多模态接口上线", "presenters": ["王工"]}
                ]
            }
        }
    }
    resp6 = client.post("/api/agent/v1/stream", json=req_vlm)
    assert resp6.status_code == 200

    # 7. 顶层 memory_link 正确解析并通过
    req_memory_link = {
        "task": "minutes",
        "memory_link": "架构治理周会",
        "texts": {"transcript": "发言者1：开会。"},
    }
    resp7 = client.post("/api/agent/v1/stream", json=req_memory_link)
    assert resp7.status_code == 200

    # 8. 严格负向校验：extra 中包含 memory_link 必须报 422 (Unprocessable Entity)
    req_bad_memlink = {
        "task": "minutes",
        "texts": {"transcript": "开会"},
        "extra": {"memory_link": "测试系列"}
    }
    resp_bad_memlink = client.post("/api/agent/v1/stream", json=req_bad_memlink)
    assert resp_bad_memlink.status_code == 422

    # 9. 严格负向校验：extra 中包含废弃字段 series 必须报 422 (Unprocessable Entity)
    req_bad_series = {
        "task": "minutes",
        "texts": {"transcript": "开会"},
        "extra": {"series": "测试系列"}
    }
    resp_bad_series = client.post("/api/agent/v1/stream", json=req_bad_series)
    assert resp_bad_series.status_code == 422

    # 10. 严格负向校验：extra 中包含 agenda 必须报 422
    req_bad_agenda = {
        "task": "minutes",
        "texts": {"transcript": "开会"},
        "extra": {"agenda": "议程文本"}
    }
    resp_bad_agenda = client.post("/api/agent/v1/stream", json=req_bad_agenda)
    assert resp_bad_agenda.status_code == 422

    # 11. 严格负向校验：agenda_plan 中包含已废弃的 agenda_items 必须报 422
    req_bad_agenda_items = {
        "task": "minutes",
        "texts": {"transcript": "开会"},
        "extra": {
            "agenda_plan": {
                "agenda_items": [{"title": "议题"}]
            }
        }
    }
    resp_bad_items = client.post("/api/agent/v1/stream", json=req_bad_agenda_items)
    assert resp_bad_items.status_code == 422

    # 12. 严格负向校验：texts 中包含废弃别名 core_points 必须报 422
    req_bad_texts = {
        "task": "minutes",
        "texts": {"transcript": "开会", "core_points": "点"}
    }
    resp_bad_texts = client.post("/api/agent/v1/stream", json=req_bad_texts)
    assert resp_bad_texts.status_code == 422
