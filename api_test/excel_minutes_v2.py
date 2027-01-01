"""api_test/excel_minutes_v2.py -- 纪要测试 Excel 批量 v2 测试（正式切换后链路）.

用法:
    python api_test/excel_minutes_v2.py            # 全量跑（行 2~56，跳过已填行）
    python api_test/excel_minutes_v2.py 2 3        # 只跑行 2~3（调试）
    python api_test/excel_minutes_v2.py 2 56 --force

设计:
    - v2 = 正式切换后完整链路：服务端入口自动规整（normalize_asr_transcript）
      + user message 实录块话轮标记说明——因此 transcript 原样发送，不做任何客户端预处理;
    - 回填第 5 列「新规整_v2」（已填行默认跳过，每行落盘，断点续跑）;
    - 中文场景名 -> 英文模板 ID（catalog 映射，"通用纪要"特例 general_minutes）。
"""
import json
import os
import sys
import time
import uuid
from pathlib import Path

import requests
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from tasks.minutes.classifier.catalog import SCENE_CATALOG  # noqa: E402

EXCEL = ROOT / "纪要测试.xlsx"
BASE_URL = os.getenv("AGENTFLOW_BASE_URL", "http://10.33.240.226:8003").rstrip("/")
STREAM_URL = f"{BASE_URL}/api/agent/v1/stream"
USER_ID = "1"
LANG = "zh"
COL_V2 = 5  # 第 5 列：新规整_v2
TIMEOUT = 300

NAME2ID = {e.name: e.id for e in SCENE_CATALOG}
NAME2ID["通用纪要"] = "general_minutes"


def run_minutes(transcript: str, template_id: str) -> str:
    """单次流式纪要调用（v2：原样发送，服务端入口自动规整），静默收集正文。"""
    payload = {
        "task": "minutes",
        "texts": {"transcript": transcript, "keypoints": "", "notes": "", "vision_info": ""},
        "docs": [],
        "extra": {"template": template_id, "time": ""},
        "lang": LANG,
    }
    req_id = uuid.uuid4().hex[:8]
    headers = {"X-Request-Id": req_id, "X-User-Id": USER_ID}
    session = requests.Session()
    if "127.0.0.1" in BASE_URL or "localhost" in BASE_URL:
        session.trust_env = False
    resp = session.post(STREAM_URL, json=payload, headers=headers, stream=True, timeout=TIMEOUT)
    if resp.status_code != 200:
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
    final_text = ""
    for line in resp.iter_lines():
        if not line:
            continue
        try:
            evt = json.loads(line.decode("utf-8").strip())
        except Exception:
            continue
        if evt.get("type") == "done":
            data = evt.get("data") or {}
            final_text = data.get("text") or data.get("content") or ""
        elif evt.get("type") == "error":
            raise RuntimeError(f"error 事件: {evt.get('message')}")
    if not final_text:
        raise RuntimeError("done 事件正文为空")
    return final_text


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    force = "--force" in sys.argv
    start_row = int(args[0]) if len(args) > 0 else 2
    end_row = int(args[1]) if len(args) > 1 else 56

    wb = load_workbook(EXCEL)
    ws = wb.active
    if ws.cell(1, COL_V2).value != "新规整_v2":
        ws.cell(1, COL_V2).value = "新规整_v2"

    done = skip = fail = 0
    for row in range(start_row, end_row + 1):
        raw = ws.cell(row, 1).value
        scene = str(ws.cell(row, 2).value or "").strip()
        if not raw or not str(raw).strip():
            continue
        tid = NAME2ID.get(scene)
        if tid is None:
            print(f"[行{row}] 跳过：无法映射场景名 {scene!r}", flush=True)
            continue
        if not force and ws.cell(row, COL_V2).value:
            skip += 1
            continue

        transcript = str(raw).strip()
        t0 = time.time()
        try:
            text = run_minutes(transcript, tid)
            ws.cell(row, COL_V2).value = text
            wb.save(EXCEL)
            done += 1
            print(f"[行{row}] {scene}->{tid} v2={len(text)}字 耗时={time.time()-t0:.0f}s "
                  f"({done}/{end_row-start_row+1})", flush=True)
        except Exception as exc:
            fail += 1
            print(f"[行{row}] 失败: {exc!r:.150}（重跑可续）", flush=True)
            wb.save(EXCEL)

    print(f"\n==== 完成 {done} | 跳过 {skip} | 失败 {fail} ====", flush=True)


if __name__ == "__main__":
    main()
