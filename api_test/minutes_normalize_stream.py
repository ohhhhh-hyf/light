"""api_test/minutes_normalize_stream.py -- ASR 话轮规整（normalize_asr_transcript）A/B 对照测试脚本.

用法:
    1. 复用 minutes_stream.py 顶部 TRANSCRIPT（或在本文件顶部 TRANSCRIPT 覆盖）;
    2. 按需调整 BASE_URL / extra.template（通过环境变量 AGENTFLOW_BASE_URL 覆盖服务地址）;
    3. 运行:
         python api_test/minutes_normalize_stream.py            # 默认双组 A/B
         python api_test/minutes_normalize_stream.py old         # 仅 A 组（现状：服务端旧逻辑）
         python api_test/minutes_normalize_stream.py new         # 仅 B 组（客户端规整后发送）
    4. 输出落盘至 data/ab_asr_normalize/minutes_{mode}_{req_id}.md 供人工对比。

A/B 设计说明:
    - A 组 (old)：原样发送，走服务端现状（main.py 的 clean_owner_headers 旧逻辑生效）;
    - B 组 (new)：客户端先 normalize_asr_transcript 规整为「【说话人 时间戳】内容」单行话轮
      再发送——规整后文本中「机主」独立标签行已不存在，服务端旧正则不再命中（天然 no-op），
      完整链路实际验证新规整逻辑;
    - 两组除 transcript 预处理外，请求参数完全一致。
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

from minutes_stream import TRANSCRIPT as BASE_TRANSCRIPT  # noqa: E402
from core.text_clean import normalize_asr_transcript  # noqa: E402

# ── 可选：在此覆盖测试文本（默认复用 minutes_stream.py 的 TRANSCRIPT）──
TRANSCRIPT = BASE_TRANSCRIPT

# ── 服务地址 / 模板配置（与 minutes_stream.py 一致，AGENTFLOW_BASE_URL 可覆盖）──
BASE_URL = os.getenv("AGENTFLOW_BASE_URL", "http://10.33.240.226:8003").rstrip("/")
STREAM_URL = f"{BASE_URL}/api/agent/v1/stream"
USER_ID = "1"
TEMPLATE = "class_transcript"  # 留空则自动智能分类
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "ab_asr_normalize"


def run_once(mode: str, transcript: str) -> tuple[str, float]:
    """发送单组请求，实时打印流式输出并落盘，返回 (最终正文, 耗时秒)."""
    payload = {
        "task": "minutes",
        "texts": {
            "transcript": transcript,
            "keypoints": "",
            "notes": "",
            "vision_info": "",
        },
        "docs": [],
        "extra": {
            "template": TEMPLATE,
            "time": "",
        },
        "lang": "zh",
    }
    req_id = f"{mode}-{uuid.uuid4().hex[:8]}"
    headers = {"X-Request-Id": req_id, "X-User-Id": USER_ID}

    session = requests.Session()
    if "127.0.0.1" in BASE_URL or "localhost" in BASE_URL:
        session.trust_env = False

    print(f"\n{'=' * 70}")
    print(f"[{mode} 组] 请求 {STREAM_URL} | req_id={req_id} | 输入 {len(transcript)} 字符")
    print("=" * 70)

    t0 = time.time()
    try:
        resp = session.post(STREAM_URL, json=payload, headers=headers, stream=True, timeout=300)
    except Exception as exc:
        print(f"✗ 请求服务失败: {exc}")
        print("请确认后台服务已启动 (如: uvicorn main:app --host 127.0.0.1 --port 8000)")
        return "", -1.0

    if resp.status_code != 200:
        print(f"✗ 请求失败 HTTP {resp.status_code}: {resp.text[:300]}")
        return "", -1.0

    final_text = ""
    for line in resp.iter_lines():
        if not line:
            continue
        try:
            evt = json.loads(line.decode("utf-8").strip())
        except Exception:
            continue
        evt_type = evt.get("type")
        if evt_type == "chunk":
            sys.stdout.write(evt.get("text") or "")
            sys.stdout.flush()
        elif evt_type == "done":
            data = evt.get("data") or {}
            final_text = data.get("text") or data.get("content") or ""
        elif evt_type == "error":
            print(f"\n✗ [错误] {evt.get('message')}")
            break
    dur = time.time() - t0

    print(f"\n[{mode} 组完成] 耗时={dur:.1f}s 正文={len(final_text)} 字符")
    if final_text:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        out_file = OUTPUT_DIR / f"minutes_{mode}_{req_id}.md"
        out_file.write_text(final_text, encoding="utf-8")
        print(f"已落盘: {out_file}")
    return final_text, dur


def main():
    if not TRANSCRIPT.strip():
        print("[提示] TRANSCRIPT 为空，请在脚本顶部填入或检查 minutes_stream.py。")
        return

    mode_arg = (sys.argv[1] if len(sys.argv) > 1 else "both").strip().lower()
    if mode_arg not in ("old", "new", "both"):
        print(f"[提示] 未知参数 {mode_arg!r}，用法: python minutes_normalize_stream.py [old|new|both]")
        return

    old_text = TRANSCRIPT
    new_text = normalize_asr_transcript(TRANSCRIPT)
    print(f"规整统计: 原 {len(old_text)} 字符 -> 规整后 {len(new_text)} 字符")
    print(f"规整后话轮标签数: {sum(1 for l in new_text.splitlines() if l.startswith('【'))}")

    results: dict[str, tuple[str, float]] = {}
    if mode_arg in ("old", "both"):
        results["old"] = run_once("old", old_text)
    if mode_arg in ("new", "both"):
        results["new"] = run_once("new", new_text)

    if mode_arg == "both" and len(results) == 2 and results["old"][0] and results["new"][0]:
        o_text, o_dur = results["old"]
        n_text, n_dur = results["new"]
        print(f"\n{'=' * 70}")
        print("A/B 对照摘要")
        print("=" * 70)
        print(f"  A 组 (old): {o_dur:.1f}s | {len(o_text)} 字符")
        print(f"  B 组 (new): {n_dur:.1f}s | {len(n_text)} 字符")
        print("  请人工对比 data/ab_asr_normalize/ 下两组 minutes_*.md 的结构与内容质量。")


if __name__ == "__main__":
    main()
