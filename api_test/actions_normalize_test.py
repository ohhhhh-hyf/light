"""api_test/actions_normalize_test.py -- ASR 话轮规整（normalize_asr_transcript）对待办提取的 A/B 对照测试脚本.

用法:
    1. 复用 actions.py 顶部 TRANSCRIPT / ACTIONS_TEXT / MEETING_TIME（或在本文件顶部覆盖）;
    2. 按需调整 BASE_URL（通过环境变量 AGENTFLOW_BASE_URL 覆盖服务地址）;
    3. 运行:
         python api_test/actions_normalize_test.py            # 默认双组 A/B
         python api_test/actions_normalize_test.py old         # 仅 A 组（现状：服务端旧逻辑）
         python api_test/actions_normalize_test.py new         # 仅 B 组（客户端规整后发送）
    4. 输出落盘至 data/ab_asr_normalize/actions_{mode}_{req_id}.json 供人工对比。

A/B 设计说明:
    - A 组 (old)：原样发送，走服务端现状（main.py 的 clean_owner_headers 旧逻辑生效）;
    - B 组 (new)：客户端先 normalize_asr_transcript 规整为「【说话人 时间戳】内容」单行话轮
      再发送——规整后「机主」独立标签行已不存在，服务端旧正则天然 no-op；
    - 重点观察：① 双通道产出条目数 / owner / deadline / origin 是否一致不降质；
      ② 用户通道（actions_text）在规整文本中的锚点上下文定位是否仍然命中；
      ③ monitor 六项计数（user/ai/merged/dropped/fallback）A/B 对照。
"""
import json
import os
import sys
import time
import uuid
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from actions import (  # noqa: E402
    ACTIONS_TEXT as BASE_ACTIONS_TEXT,
    MEETING_TIME as BASE_MEETING_TIME,
    TRANSCRIPT as BASE_TRANSCRIPT,
)
from core.text_clean import normalize_asr_transcript  # noqa: E402

# ── 可选：在此覆盖测试数据（默认复用 actions.py 的内联数据）──
TRANSCRIPT = BASE_TRANSCRIPT
ACTIONS_TEXT = BASE_ACTIONS_TEXT
MEETING_TIME = BASE_MEETING_TIME

BASE_URL = os.getenv("AGENTFLOW_BASE_URL", "http://10.33.240.226:8003").rstrip("/")
SYNC_URL = f"{BASE_URL}/api/agent/v1"
USER_ID = "1"
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "ab_asr_normalize"


def run_once(mode: str, transcript: str) -> tuple[dict, float]:
    """发送单组待办提取请求，打印 monitor 摘要并落盘，返回 (响应体, 耗时秒)."""
    payload = {
        "task": "actions",
        "texts": {
            "transcript": transcript,
            "actions_text": ACTIONS_TEXT,
            "keypoints": "",
            "notes": "",
            "vision_info": "",
        },
        "docs": [],
        "extra": {
            "time": MEETING_TIME.strip(),
            "template": "",
        },
        "lang": "zh",
    }
    req_id = f"{mode}-{uuid.uuid4().hex[:8]}"
    headers = {"X-Request-Id": req_id, "X-User-Id": USER_ID}

    session = requests.Session()
    if "127.0.0.1" in BASE_URL or "localhost" in BASE_URL:
        session.trust_env = False

    print(f"\n{'=' * 70}")
    print(f"[{mode} 组] 请求 {SYNC_URL} | req_id={req_id} | 输入 {len(transcript)} 字符")
    print("=" * 70)

    t0 = time.time()
    try:
        resp = session.post(SYNC_URL, json=payload, headers=headers, timeout=120)
    except Exception as exc:
        print(f"✗ 请求服务失败: {exc}")
        print("请确认后台服务已启动 (如: uvicorn main:app --host 127.0.0.1 --port 8000)")
        return {}, -1.0

    if resp.status_code != 200:
        print(f"✗ 请求失败 HTTP {resp.status_code}: {resp.text[:300]}")
        return {}, -1.0
    dur = time.time() - t0

    body = resp.json()
    if body.get("code") != 0:
        print(f"✗ 接口返回错误: code={body.get('code')}, message={body.get('message')}")
        return body, dur

    monitor = body.get("monitor") or {}
    actions = body.get("actions") or []
    print(f"[{mode} 组完成] 耗时={dur:.1f}s 待办={len(actions)} 条")
    print(f"  monitor: {json.dumps(monitor, ensure_ascii=False)}")
    for act in actions:
        print(
            f"  - [{act.get('origin')}] {str(act.get('item'))[:50]}"
            f" | owner={act.get('owner')} | deadline={act.get('deadline')}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_file = OUTPUT_DIR / f"actions_{mode}_{req_id}.json"
    out_file.write_text(
        json.dumps({"monitor": monitor, "actions": actions}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"已落盘: {out_file}")
    return body, dur


def main():
    if not TRANSCRIPT.strip():
        print("[提示] TRANSCRIPT 为空，请在脚本顶部填入或检查 actions.py。")
        return

    mode_arg = (sys.argv[1] if len(sys.argv) > 1 else "both").strip().lower()
    if mode_arg not in ("old", "new", "both"):
        print(f"[提示] 未知参数 {mode_arg!r}，用法: python actions_normalize_test.py [old|new|both]")
        return

    old_text = TRANSCRIPT
    new_text = normalize_asr_transcript(TRANSCRIPT)
    print(f"规整统计: 原 {len(old_text)} 字符 -> 规整后 {len(new_text)} 字符")
    print(f"规整后话轮标签数: {sum(1 for l in new_text.splitlines() if l.startswith('【'))}")

    results: dict[str, tuple[dict, float]] = {}
    if mode_arg in ("old", "both"):
        results["old"] = run_once("old", old_text)
    if mode_arg in ("new", "both"):
        results["new"] = run_once("new", new_text)

    if mode_arg == "both" and results.get("old", ({}, 0))[0] and results.get("new", ({}, 0))[0]:
        print(f"\n{'=' * 70}")
        print("A/B 对照摘要")
        print("=" * 70)
        for mode in ("old", "new"):
            body, dur = results[mode]
            monitor = body.get("monitor") or {}
            print(
                f"  {mode} 组: {dur:.1f}s | total={monitor.get('total_count')}"
                f" | user_in={monitor.get('user_input_count')} user_out={monitor.get('user_output_count')}"
                f" | ai_out={monitor.get('ai_output_count')} merged={monitor.get('merged_count')}"
                f" | dropped={monitor.get('dropped_count')} fallback={monitor.get('user_fallback_count')}"
            )
        print("  请人工对比 data/ab_asr_normalize/ 下两组 actions_*.json 的条目与字段质量。")


if __name__ == "__main__":
    main()
