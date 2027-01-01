"""api_test/excel_minutes_ab.py -- 纪要测试 Excel 批量 A/B 规整对照脚本.

用法:
    python api_test/excel_minutes_ab.py              # 全量跑（行 2~56，55 个样本，跳过已填行）
    python api_test/excel_minutes_ab.py 2 3          # 只跑行 2~3（调试用）
    python api_test/excel_minutes_ab.py 2 56 --force # 强制重跑（覆盖已有结果）

设计:
    - 列1=文本(转写) 列2=场景(中文) 列3=旧规整输出 列4=新规整输出;
    - 旧规整: transcript 原样发送（走服务端现状 clean_owner_headers）;
    - 新规整: 客户端 normalize_asr_transcript 规整为【说话人 时间戳】单行话轮后发送;
    - 断点续跑: 列3/列4 已有值的行默认跳过；每完成一行立即保存;
    - 中文场景名 -> 英文模板 ID（catalog 映射，"通用纪要"特例 general_minutes）;
    - 输出静默收集（不打印 chunk），仅打印进度与统计。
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

from core.text_clean import normalize_asr_transcript  # noqa: E402
from tasks.minutes.classifier.catalog import SCENE_CATALOG  # noqa: E402

EXCEL = ROOT / "纪要测试.xlsx"
BASE_URL = os.getenv("AGENTFLOW_BASE_URL", "http://10.33.240.226:8003").rstrip("/")
STREAM_URL = f"{BASE_URL}/api/agent/v1/stream"
USER_ID = "1"
LANG = "zh"
TIMEOUT = 300

NAME2ID = {e.name: e.id for e in SCENE_CATALOG}
NAME2ID["通用纪要"] = "general_minutes"


def run_minutes(transcript: str, template_id: str) -> str:
    """单次流式纪要调用，静默收集正文并返回；失败抛异常。"""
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
        if evt.get("type") == "chunk":
            pass
        elif evt.get("type") == "done":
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
    done = skip = fail = 0
    for row in range(start_row, end_row + 1):
        raw = ws.cell(row, 1).value
        scene = str(ws.cell(row, 2).value or "").strip()
        if not raw or not str(raw).strip():
            continue  # 空行/统计行
        tid = NAME2ID.get(scene)
        if tid is None:
            print(f"[行{row}] 跳过：无法映射场景名 {scene!r}")
            continue
        if not force and ws.cell(row, 3).value and ws.cell(row, 4).value:
            skip += 1
            continue

        transcript = str(raw).strip()
        old_text = str(ws.cell(row, 3).value or "").strip()
        new_text = str(ws.cell(row, 4).value or "").strip()

        t0 = time.time()
        try:
            if force or not old_text:
                old_text = run_minutes(transcript, tid)
                ws.cell(row, 3).value = old_text
            if force or not new_text:
                new_text = run_minutes(normalize_asr_transcript(transcript), tid)
                ws.cell(row, 4).value = new_text
            wb.save(EXCEL)  # 每行落盘（断点续跑）
            done += 1
            print(f"[行{row}] {scene}->{tid} 完成 old={len(old_text)}字 new={len(new_text)}字 "
                  f"耗时={time.time()-t0:.0f}s ({done}/{end_row-start_row+1})")
        except Exception as exc:
            fail += 1
            print(f"[行{row}] 失败: {exc!r:.150}（已跳过，重跑可续）")
            wb.save(EXCEL)

    print(f"\n==== 完成 {done} 行 | 跳过(已填) {skip} 行 | 失败 {fail} 行 ====")


if __name__ == "__main__":
    main()
