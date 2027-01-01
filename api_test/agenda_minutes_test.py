"""api_test/agenda_minutes_test.py -- 议题纪要 A/B 对照测试脚本（自动读入 data/1/agenda/{case} 用例）.

用法:
    1. 在下方 TEST_CASE 填入 data/1/agenda/ 下的文件夹名（如 "test2"，当前内置 test1~test7）;
    2. 按需调整 BASE_URL / TEMPLATE / LANG（AGENTFLOW_BASE_URL 环境变量可覆盖服务地址）;
    3. 运行:
         python api_test/agenda_minutes_test.py            # 默认双组 A/B
         python api_test/agenda_minutes_test.py old         # 仅 A 组（现状：服务端旧规整逻辑）
         python api_test/agenda_minutes_test.py new         # 仅 B 组（客户端话轮规整后发送）
    4. 输出落盘至 data/ab_asr_normalize/agenda_minutes_{mode}_{case}_{req_id}.md 供人工对比。

A/B 设计说明:
    - A 组 (old)：transcript 原样发送，走服务端现状（main.py 的 clean_owner_headers 旧逻辑）;
    - B 组 (new)：客户端先 normalize_asr_transcript 规整为「【说话人 时间戳】内容」单行话轮
      再发送——规整后「机主」独立标签行已不存在，服务端旧正则不再命中（天然 no-op），
      完整链路实际验证新规整逻辑（时间戳保留进入 LLM 视野，利好议题顺序判定）;
    - 两组除 transcript 预处理外，agenda_plan / template / lang 等请求参数完全一致。

对比关注点（议题纪要三硬指标）:
    ① 未讨论议题剔除（仅开场念过/一笔带过/明确跳过的议题不得出现小节）;
    ② 议题小节按实录首次实质讨论顺序排列（而非议程清单纸面顺序）;
    ③ 回环讨论合并闭环 + 标题与清单全称逐字一致。
"""
import json
import os
import sys
import time
import uuid
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.text_clean import normalize_asr_transcript  # noqa: E402

# ── 用例配置：只需填 data/1/agenda/ 下的文件夹名 ──
TEST_CASE = "test7"

# ── 服务地址 / 纪要配置 ──
BASE_URL = os.getenv("AGENTFLOW_BASE_URL", "http://10.33.240.226:8003").rstrip("/")
STREAM_URL = f"{BASE_URL}/api/agent/v1/stream"
USER_ID = "1"
TEMPLATE = ""  # 留空 "" 则自动智能分类
LANG = "zh"

AGENDA_ROOT = Path(__file__).resolve().parent.parent / "data" / "1" / "agenda"
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "ab_asr_normalize"


def load_case(case: str) -> tuple[str, dict]:
    """自动读入指定用例文件夹下的 agenda.json 与 transcript.txt."""
    case_dir = AGENDA_ROOT / case
    if not case_dir.is_dir():
        available = sorted(d.name for d in AGENDA_ROOT.iterdir() if d.is_dir()) if AGENDA_ROOT.is_dir() else []
        raise SystemExit(f"[错误] 用例不存在: {case_dir}\n[提示] 可用用例: {available}")
    agenda_file = case_dir / "agenda.json"
    transcript_file = case_dir / "transcript.txt"
    if not agenda_file.is_file() or not transcript_file.is_file():
        raise SystemExit(f"[错误] 用例缺少 agenda.json 或 transcript.txt: {case_dir}")
    agenda = json.loads(agenda_file.read_text(encoding="utf-8"))
    transcript = transcript_file.read_text(encoding="utf-8").strip()
    return transcript, agenda


def run_once(mode: str, case: str, transcript: str, agenda: dict) -> tuple[str, float]:
    """发送单组议题纪要请求，实时打印流式输出并落盘，返回 (最终正文, 耗时秒)."""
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
            "agenda_plan": agenda,
        },
        "lang": LANG,
    }
    req_id = f"{case}-{mode}-{uuid.uuid4().hex[:8]}"
    headers = {"X-Request-Id": req_id, "X-User-Id": USER_ID}

    session = requests.Session()
    if "127.0.0.1" in BASE_URL or "localhost" in BASE_URL:
        session.trust_env = False

    items = agenda.get("items") or []
    print(f"\n{'=' * 70}")
    print(f"[{mode} 组] 用例 {case} | 议程 {len(items)} 项 | 输入 {len(transcript)} 字符 | req_id={req_id}")
    print(f"{'=' * 70}")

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

    # 提取输出中的议题小节标题，便于快速人工核对三硬指标
    titles = [l.strip() for l in final_text.splitlines() if l.strip().startswith("## ")]
    print(f"\n[{mode} 组完成] 耗时={dur:.1f}s 正文={len(final_text)} 字符 输出小节={len(titles)} 个")
    for t in titles:
        print(f"    {t}")

    if final_text:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        out_file = OUTPUT_DIR / f"agenda_minutes_{mode}_{case}_{req_id}.md"
        out_file.write_text(final_text, encoding="utf-8")
        print(f"已落盘: {out_file}")
    return final_text, dur


def main():
    mode_arg = (sys.argv[1] if len(sys.argv) > 1 else "both").strip().lower()
    if mode_arg not in ("old", "new", "both"):
        print(f"[提示] 未知参数 {mode_arg!r}，用法: python agenda_minutes_test.py [old|new|both] [用例名]")
        return
    # 支持命令行第二个参数覆盖用例名: python agenda_minutes_test.py both test7
    case = (sys.argv[2] if len(sys.argv) > 2 else TEST_CASE).strip()

    transcript, agenda = load_case(case)
    items = agenda.get("items") or []
    print(f"用例 {case}: 议程 {len(items)} 项 | 转写 {len(transcript)} 字符")
    print("议程清单:")
    for it in items:
        spk = "、".join(it.get("presenters") or [])
        print(f"    {it.get('seq', '')} | {it.get('title', '')}" + (f"（汇报人：{spk}）" if spk else ""))

    old_text = transcript
    new_text = normalize_asr_transcript(transcript)
    n_labels = sum(1 for l in new_text.splitlines() if l.startswith("【"))
    print(f"\n规整统计: 原 {len(old_text)} 字符 -> 规整后 {len(new_text)} 字符 | 规整出 {n_labels} 个话轮标签")

    results: dict[str, tuple[str, float]] = {}
    if mode_arg in ("old", "both"):
        results["old"] = run_once("old", case, old_text, agenda)
    if mode_arg in ("new", "both"):
        results["new"] = run_once("new", case, new_text, agenda)

    if mode_arg == "both" and results.get("old", ("", 0))[0] and results.get("new", ("", 0))[0]:
        print(f"\n{'=' * 70}")
        print(f"A/B 对照摘要（用例 {case}，议程 {len(items)} 项）")
        print(f"{'=' * 70}")
        for mode in ("old", "new"):
            text, dur = results[mode]
            titles = sum(1 for l in text.splitlines() if l.strip().startswith("## "))
            print(f"  {mode} 组: {dur:.1f}s | {len(text)} 字符 | 输出小节 {titles} 个")
        print("  请人工对比 data/ab_asr_normalize/ 下两组 agenda_minutes_*.md 的三硬指标:")
        print("    ① 未讨论议题剔除 ② 按实际开讲顺序排列 ③ 标题与清单全称逐字一致")


if __name__ == "__main__":
    main()
