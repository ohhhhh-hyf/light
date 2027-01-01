"""api_test/actions_repeat.py -- 待办接口稳定性测试脚本.

复用 api_test/actions.py 内联的 TRANSCRIPT / ACTIONS_TEXT / MEETING_TIME / BASE_URL，
连续请求 30 次，把每次返回的平铺待办（剥离最外层数组，一行一条 JSON）写入
仓库根目录 待办30次结果.xlsx：
    - A 列「次数」：第几次运行；
    - B 列「待办数」：本次返回的待办条数；
    - C 列「待办结果」：本次平铺待办内容。

用法:
    python api_test/actions_repeat.py [输出xlsx文件名]
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
import uuid
from pathlib import Path

import openpyxl
import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUTPUT_XLSX = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "待办30次结果.xlsx")
RUN_TIMES = 30
REQUEST_TIMEOUT = 300


def _load_actions_config():
    spec = importlib.util.spec_from_file_location("actions_cfg", HERE / "actions.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _flatten_actions(actions) -> str:
    """剥离最外层数组，逐条平铺为一行一个 JSON 对象。"""
    if not isinstance(actions, list) or not actions:
        return "[]"
    return "\n".join(json.dumps(item, ensure_ascii=False) for item in actions)


def main():
    cfg = _load_actions_config()
    payload = {
        "task": "actions",
        "texts": {
            "transcript": cfg.TRANSCRIPT,
            "actions_text": cfg.ACTIONS_TEXT,
            "keypoints": "",
            "notes": "",
            "vision_info": "",
        },
        "docs": [],
        "extra": {
            "time": cfg.MEETING_TIME.strip(),
            "template": "",
        },
        "lang": "zh",
    }

    session = requests.Session()
    if "127.0.0.1" in cfg.BASE_URL or "localhost" in cfg.BASE_URL:
        session.trust_env = False

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Sheet1"
    ws.cell(row=1, column=1, value="次数")
    ws.cell(row=1, column=2, value="待办数")
    ws.cell(row=1, column=3, value="待办结果")

    print(f"URL: {cfg.SYNC_URL}")
    print(f"会议原文: {len(cfg.TRANSCRIPT)} 字符 | 用户标记待办: {len(cfg.ACTIONS_TEXT)} 条")
    print(f"连续运行 {RUN_TIMES} 次，结果写入 {OUTPUT_XLSX.name}")

    counts = []
    for i in range(1, RUN_TIMES + 1):
        started = time.perf_counter()
        try:
            resp = session.post(
                cfg.SYNC_URL,
                json=payload,
                headers={
                    "X-Request-Id": uuid.uuid4().hex,
                    "X-User-Id": cfg.USER_ID,
                },
                timeout=REQUEST_TIMEOUT,
            )
            if resp.status_code != 200:
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
            body = resp.json()
            if body.get("code") != 0:
                raise RuntimeError(f"code={body.get('code')} message={body.get('message')}")
            actions = (body.get("data") or {}).get("text") or []
            cell_value = _flatten_actions(actions)
            count = len(actions)
            counts.append(count)
            print(
                f"[{i:02d}/{RUN_TIMES}] ✓ 待办 {count} 条 / "
                f"{time.perf_counter() - started:.1f}s"
            )
        except Exception as exc:  # noqa: BLE001
            count = -1
            cell_value = f"ERROR: {exc}"
            print(f"[{i:02d}/{RUN_TIMES}] ✗ {exc}")

        ws.cell(row=i + 1, column=1, value=i)
        ws.cell(row=i + 1, column=2, value=count)
        ws.cell(row=i + 1, column=3, value=cell_value)
        wb.save(OUTPUT_XLSX)

    if counts:
        print(
            f"完成: 成功 {len(counts)}/{RUN_TIMES} | 待办数 "
            f"min={min(counts)} max={max(counts)} avg={sum(counts) / len(counts):.2f}"
        )
    else:
        print(f"完成: {RUN_TIMES}/{RUN_TIMES} 全部失败")
    print(f"结果已写入 {OUTPUT_XLSX}")


if __name__ == "__main__":
    main()
