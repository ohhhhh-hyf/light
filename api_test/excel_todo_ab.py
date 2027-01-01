"""api_test/excel_todo_ab.py -- 待办测试 Excel 批量 A/B 规整对照脚本（态 A：带会议时间）.

用法:
    python api_test/excel_todo_ab.py              # 全量跑（行 2~34，跳过已填行）
    python api_test/excel_todo_ab.py 2 3          # 只跑行 2~3（调试）
    python api_test/excel_todo_ab.py 2 34 --force # 强制重跑

设计:
    - 列1=原文(transcript) 列2=用户标记(JSON annotations -> 平铺 list[str]) 列3=待办结果_old 列4=待办结果_new;
    - 态 A：extra.time = 2026-12-28 16:00:00（接口契约仅接受 YYYY-MM-DD HH:MM:SS）;
    - 旧规整: transcript 原样发送；新规整: 客户端 normalize_asr_transcript 规整后发送;
    - 用户标记解析: 剥 ```json 围栏 / NBSP 与全角空格转普通空格 / 尾逗号容错 / 取 annotations 数组;
      None 或空 -> 空列表（仅 AI 通道）;
    - 回填内容: 接口 data.text（平铺待办 JSON 数组文本，态 A 为含绝对时间的 actions_update）;
    - 断点续跑: 列3/列4 已有值的行默认跳过；每行落盘。
"""
import json
import os
import re
import sys
import time
import uuid
from pathlib import Path

import requests
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.text_clean import normalize_asr_transcript  # noqa: E402

EXCEL = ROOT / "待办测试.xlsx"
BASE_URL = os.getenv("AGENTFLOW_BASE_URL", "http://10.33.240.226:8003").rstrip("/")
SYNC_URL = f"{BASE_URL}/api/agent/v1"
USER_ID = "1"
LANG = "zh"
MEETING_TIME = "2026-12-28 16:00:00"
TIMEOUT = 180


def parse_annotations(v) -> list[str]:
    """用户标记列 -> 平铺字符串列表（剥围栏/NBSP/尾逗号容错；空值 -> 空列表）."""
    if not v or not str(v).strip():
        return []
    s = str(v).strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s).strip()
    s = s.replace("\xa0", " ").replace("\u3000", " ")
    s = re.sub(r",\s*([\]}])", r"\1", s)
    try:
        data = json.loads(s)
        items = data.get("annotations") if isinstance(data, dict) else None
        return [str(x).strip() for x in (items or []) if str(x).strip()]
    except Exception:
        return []


def run_todo(transcript: str, actions_text: list[str]) -> list:
    """单次待办提取（态 A），返回 data.text 平铺数组；失败抛异常。"""
    payload = {
        "task": "actions",
        "texts": {
            "transcript": transcript,
            "actions_text": actions_text,
            "keypoints": "",
            "notes": "",
            "vision_info": "",
        },
        "docs": [],
        "extra": {"time": MEETING_TIME, "template": ""},
        "lang": LANG,
    }
    req_id = uuid.uuid4().hex[:8]
    headers = {"X-Request-Id": req_id, "X-User-Id": USER_ID}
    session = requests.Session()
    if "127.0.0.1" in BASE_URL or "localhost" in BASE_URL:
        session.trust_env = False
    resp = session.post(SYNC_URL, json=payload, headers=headers, timeout=TIMEOUT)
    if resp.status_code != 200:
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
    body = resp.json()
    if body.get("code") != 0:
        raise RuntimeError(f"code={body.get('code')} message={body.get('message')}")
    data = body.get("data") or {}
    text = data.get("text")
    if not isinstance(text, list):
        raise RuntimeError(f"data.text 非 list: {type(text).__name__}")
    return text  # 空列表 = 合法结果（AI 通道判定无待办）


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    force = "--force" in sys.argv
    start_row = int(args[0]) if len(args) > 0 else 2
    end_row = int(args[1]) if len(args) > 1 else 34

    wb = load_workbook(EXCEL)
    ws = wb["Sheet1"]
    done = skip = fail = 0
    for row in range(start_row, end_row + 1):
        raw = ws.cell(row, 1).value
        if not raw or not str(raw).strip():
            continue
        transcript = str(raw).strip()
        actions_text = parse_annotations(ws.cell(row, 2).value)
        if not force and ws.cell(row, 3).value and ws.cell(row, 4).value:
            skip += 1
            continue

        old_text = str(ws.cell(row, 3).value or "").strip()
        new_text = str(ws.cell(row, 4).value or "").strip()
        t0 = time.time()
        try:
            if force or not old_text:
                old_res = run_todo(transcript, actions_text)
                ws.cell(row, 3).value = json.dumps(old_res, ensure_ascii=False, indent=2)
            if force or not new_text:
                new_res = run_todo(normalize_asr_transcript(transcript), actions_text)
                ws.cell(row, 4).value = json.dumps(new_res, ensure_ascii=False, indent=2)
            wb.save(EXCEL)
            done += 1
            o_n = len(json.loads(ws.cell(row, 3).value))
            n_n = len(json.loads(ws.cell(row, 4).value))
            print(f"[行{row}] 完成 用户标记={len(actions_text)}条 old待办={o_n} new待办={n_n} "
                  f"耗时={time.time()-t0:.0f}s ({done}/{end_row-start_row+1})", flush=True)
        except Exception as exc:
            fail += 1
            print(f"[行{row}] 失败: {exc!r:.150}（重跑可续）", flush=True)
            wb.save(EXCEL)

    print(f"\n==== 完成 {done} | 跳过 {skip} | 失败 {fail} ====", flush=True)


if __name__ == "__main__":
    main()
