# -*- coding: utf-8 -*-
""""api_test/img_summary_test.py -- img_summary 图片纪要流式接口验收脚本.

参考 api_test/test_stream.py 风格: 用法内联、自包含、流式消费 NDJSON,
**纪要内容直接流式打印到终端**, 不落任何文件。

用法（直接编辑下方 DOCS / TRANSCRIPT 两个常量即可发起验收）::

    python api_test/img_summary_test.py                      # 流式接口 (默认)
    python api_test/img_summary_test.py --doc a.png --doc b.png --transcript "..."
    python api_test/img_summary_test.py --transcript-file ctx.txt
    python api_test/img_summary_test.py --path /api/agent/v1            # 走同步接口
    python api_test/img_summary_test.py --no-serve                       # 不自动拉起服务

说明:
    - 服务未运行时自动拉起 (127.0.0.1:8000), 测试结束自动回收;
    - TRANSCRIPT 为「说话人日志」格式: 每段首行「姓名 HH:MM:SS」, 随后正文,
      段间空行分隔 (与 api_test/minutes_stream.py 同构); 粘贴真实日志时
      整体替换即可, 或不改代码直接 `--transcript-file 说话人日志.txt`;
    - 流式协议: 每张图完成即下发 {"type":"chunk",...,"text":...} 帧 (终端实时打印),
      全部完成后下发 {"type":"done",...,"data":{"summaries":[完整契约]}};
    - 终端中文: 脚本已把 stdout 切到 UTF-8; 若仍有乱码, 运行前执行 chcp 65001。
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import uuid
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]

# ════════════════ 直接编辑这里 ════════════════
# 图片文件名 (物理文件在 data/{user}/docs/ 下, 只传文件名)
DOCS = [
    "test_7.png",
]

# ════════════════ 直接编辑这里 ════════════════
# 说话人日志格式 (与 api_test/minutes_stream.py 同构):
#   每段首行「姓名 HH:MM:SS」, 随后正文段; 段与段之间空一行。
# 粘贴真实日志时整体替换下方内容 (从 TRANSCRIPT = """ 到收尾""" 之间),
# 或不改代码: python api_test/img_summary_test.py --transcript-file 日志.txt
TRANSCRIPT = """
00:00:00
那么工作二呢，我们做的是眼镜慧记、全景智记这个场景的穿刺。先说数据啊，一共七场录音，每场大概五分钟左右，都是带 ASR 文本的。场景选了三种，发布会、课堂、还有会议。距离上拍了四个档，两米、三米、五米、六米，每个距离拍三个点位，这样每场下来就是十二张图。

00:00:31
需求是什么呢？就是基于咱们慧记 Agent 的多模态能力，把眼镜拍到的照片做视觉理解，再结合 ASR 文本，评估一下它到底能不能优化纪要的质量。这个是我们要回答的核心问题，是吧？不是单纯看识别准不准，而是看对纪要有没有增益。

00:01:02
结论先给大家啊，场景类型是决定性因素，图片内容直接决定了图像理解起不起作用。我们排了个序，清晰 PPT 文字最好，其次是没文字的画面，最差是手写板书。发布会呢全部可用，有效性高，PPT 识别能纠正 ASR 的识别错误，是个正向补充。

00:01:33
但是课堂就不行了，不可用，有效性低，内容理解和 OCR 结果都比较差，反而劣化了纪要质量，这块图片理解效果还得优化。会议呢可用但是没有有效信息，普通会议没什么文字，VLM 理解出来的信息没意义，对纪要优化没有影响。哎，这就是工作二的情况。"""
# ═════════════════════════════════════════════

DEFAULT_BASE_URL = "http://10.33.240.226:8003"

# 终端中文直出 (UTF-8)
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # pragma: no cover - 非常规终端兜底
    pass


def _ensure_server(base_url: str, no_serve: bool) -> subprocess.Popen | None:
    """服务存活检查; 未运行且允许时自动拉起 uvicorn."""
    try:
        if requests.get(f"{base_url}/health", timeout=3).status_code == 200:
            return None
    except requests.RequestException:
        pass
    if no_serve:
        raise RuntimeError(f"服务未运行且 --no-serve 已指定: {base_url}")
    print(f"[serve] server not running, spawning uvicorn at {base_url} ...", flush=True)
    proc = subprocess.Popen(
        [sys.executable, str(ROOT / "main.py")],
        cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    for _ in range(60):
        time.sleep(1.0)
        try:
            if requests.get(f"{base_url}/health", timeout=2).status_code == 200:
                return proc
        except requests.RequestException:
            continue
    proc.terminate()
    raise RuntimeError("server failed to start within 60s")


def _build_payload(docs: list[str], transcript: str, lang: str) -> dict:
    """构建与服务端严格对齐的请求体."""
    return {
        "task": "img_summary",
        "docs": docs,
        "texts": {"transcript": transcript},
        "lang": lang,
    }


# 说话人日志行: 「姓名 HH:MM:SS」或「姓名 00:12:05.123」等
_SPEAKER_LINE_RE = re.compile(r"^\s*\S[^\n]{0,30}?\s+(\d{1,2}:\d{2}(?::\d{2})?)(?:[.,]\d+)?\s*$")


def _speaker_log_stats(transcript: str) -> str:
    """识别说话人日志并返回统计行 (段数/说话人/时间跨度); 非日志格式返回空串."""
    lines = [ln for ln in (transcript or "").splitlines() if ln.strip()]
    hits = [(ln.strip(), m.group(1)) for ln in lines if (m := _SPEAKER_LINE_RE.match(ln))]
    if len(hits) < 2:
        return ""
    speakers = [name.split("  ")[0].rsplit(" ", 1)[0] for name, _ in hits]
    times = []
    for _, ts in hits:
        parts = [int(x) for x in ts.split(":")]
        times.append(sum(p * 60 ** (len(parts) - 1 - i) for i, p in enumerate(parts)))
    span = max(times) - min(times)
    span_str = (
        f"{span // 3600:02d}:{span % 3600 // 60:02d}:{span % 60:02d}"
        if max(times) >= 3600 else f"{span // 60:02d}:{span % 60:02d} (mm:ss)"
    )
    return (
        f"speaker-log: {len(hits)} 段 | {len(set(speakers))} 位说话人 {sorted(set(speakers))} "
        f"| 跨度 {span_str}"
    )


def call_stream(
    url: str, docs: list[str], transcript: str, lang: str, user: str, timeout: int,
    verbose: bool = True,
) -> tuple[bool, list[dict], list[dict], str]:
    """流式调用一次 img_summary.

    返回 (成功?, chunk事件列表, summaries契约, 错误说明)。
    verbose=False 时不逐 token 回显 (供 --stages 等安静模式)。
    """
    payload = _build_payload(docs, transcript, lang)
    headers = {"X-Request-Id": uuid.uuid4().hex, "X-User-Id": user}
    t0 = time.perf_counter()
    try:
        resp = requests.post(url, json=payload, headers=headers, stream=True, timeout=timeout)
    except requests.RequestException as exc:
        return False, [], [], f"request error: {exc}"

    if resp.status_code != 200:
        return False, [], [], f"HTTP {resp.status_code}: {resp.text[:200]}"

    chunks: list[dict] = []
    summaries: list[dict] = []
    done_evt: dict | None = None
    try:
        for line_bytes in resp.iter_lines():
            if not line_bytes:
                continue
            line = line_bytes.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            try:
                evt = json.loads(line)
            except ValueError:
                continue
            if evt.get("type") == "chunk":
                chunks.append(evt)
                # 纪要内容逐字流式直出 (对齐 minutes 流式体验)
                if verbose:
                    sys.stdout.write(evt.get("text") or "")
                    sys.stdout.flush()
            elif evt.get("type") == "done":
                done_evt = evt
    except requests.RequestException as exc:
        return False, chunks, [], f"stream broken: {exc}"

    if done_evt is None:
        return False, chunks, [], "no done event received"
    if str(done_evt.get("code")) != "0":
        return False, chunks, [], (
            f"done code={done_evt.get('code')} message={done_evt.get('message')}"
        )
    monitor = done_evt.get("monitor") or {}
    if verbose:
        print(f"\n[done] cost={monitor.get('cost_time')}s docs={monitor.get('docs')}", flush=True)
    summaries = ((done_evt.get("data") or {}).get("summaries")) or []
    return True, chunks, summaries, ""


def call_sync(
    url: str, docs: list[str], transcript: str, lang: str, user: str, timeout: int
) -> tuple[bool, list[dict], list[dict], str]:
    """同步调用一次 img_summary (非流式路径, 供对照)."""
    payload = _build_payload(docs, transcript, lang)
    headers = {"X-Request-Id": uuid.uuid4().hex, "X-User-Id": user}
    try:
        resp = requests.post(url, json=payload, headers=headers, timeout=timeout)
    except requests.RequestException as exc:
        return False, [], [], f"request error: {exc}"
    if resp.status_code != 200:
        return False, [], [], f"HTTP {resp.status_code}: {resp.text[:200]}"
    body = resp.json()
    if body.get("code") != 0:
        return False, [], [], f"code={body.get('code')} message={body.get('message')}"
    summaries = ((body.get("data") or {}).get("summaries")) or []
    print("\n──── sync 结果 ────", flush=True)
    for item in summaries:
        print(json.dumps(item, ensure_ascii=False, indent=2), flush=True)
    return True, [{"sync": True}], summaries, ""


def _contract_errors(summaries: list[dict], docs: list[str]) -> list[str]:
    """契约校验: 同 schema 四字段 (doc/status/summary/points) + status 枚举 + 与 docs 对齐."""
    errs: list[str] = []
    if len(summaries) != len(docs):
        errs.append(f"summaries 数量 {len(summaries)} != docs 数量 {len(docs)}")
    for item in summaries:
        for key in ("doc", "status", "summary", "points"):
            if key not in item:
                errs.append(f"缺字段 {key}: {json.dumps(item, ensure_ascii=False)[:80]}")
        if item.get("status") not in ("success", "no_valid_content", "doc_not_found"):
            errs.append(f"status 非法: {item.get('status')}")
        if not isinstance(item.get("points"), list):
            errs.append(f"points 非列表: doc={item.get('doc')}")
    return errs


def _run_stages_mode(args, docs: list[str], transcript: str, url: str) -> int:
    """--stages 两阶段观测: 每张图先直调 VLM 打印一阶段双字段 JSON, 再走流式 API 打印二阶段纪要.

    注: 一阶段为独立直调 (与服务请求内的 VLM 调用同链路同 prompt, 但因模型非确定性,
    内容可能与服务那次略有出入; 每张图共 2 次 VLM + 1 次 LLM)。
    """
    sys.path.insert(0, str(ROOT))
    from tasks.minutes.agent import resolve_image_doc_path
    from tasks.minutes.img_summary.vlm import understand_image

    server_proc = None
    rc = 0
    try:
        server_proc = _ensure_server(args.base_url, args.no_serve)
        for doc in docs:
            print(f"════════ {doc} ════════", flush=True)

            # ── 阶段一 · VLM 图片理解 (直调) ──
            print("── 阶段一 · VLM 双字段 (直调) ──", flush=True)
            path = resolve_image_doc_path(user_id=args.user, name=doc)
            if not path or not Path(path).is_file():
                print("[doc_not_found]", flush=True)
            else:
                r = understand_image(path, args.lang)
                print(
                    f"cost={r.elapsed:.2f}s O={r.valid_chars} fail={r.fail_type or 'none'}",
                    flush=True,
                )
                print(
                    json.dumps(
                        {"ocr": r.ocr_text, "understanding": r.understanding},
                        ensure_ascii=False, indent=2,
                    ),
                    flush=True,
                )

            # ── 阶段二 · LLM 纪要 (流式 API, 安静模式) ──
            print("── 阶段二 · LLM 纪要 (流式) ──", flush=True)
            ok, _chunks, summaries, err = call_stream(
                url, [doc], transcript, args.lang, args.user, args.timeout, verbose=False,
            )
            item = summaries[0] if summaries else {}
            if not ok:
                print(f"[ERR] {err}", flush=True)
                rc = 1
            elif item.get("status") != "success":
                print(f"[{item.get('status')}] {item.get('summary')}", flush=True)
            else:
                print(item.get("summary", ""), flush=True)
                for i, p in enumerate(item.get("points") or [], 1):
                    print(f"{i}. {p}", flush=True)
            print(flush=True)
    finally:
        if server_proc is not None and server_proc.poll() is None:
            server_proc.terminate()
            try:
                server_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:  # pragma: no cover
                server_proc.kill()
            print("[serve] spawned server terminated", flush=True)
    return rc


def main() -> int:
    ap = argparse.ArgumentParser(description="img_summary 流式接口验收脚本")
    ap.add_argument("--doc", action="append", default=[], help="图片文件名 (可多次, 覆盖 DOCS)")
    ap.add_argument("--transcript", default="", help="上下文文本 (覆盖 TRANSCRIPT)")
    ap.add_argument("--transcript-file", default="", help="从 UTF-8 文件读上下文")
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL, help="服务地址")
    ap.add_argument("--path", default="/api/agent/v1/stream", help="接口路径 (流式默认; 传 /api/agent/v1 走同步)")
    ap.add_argument("--user", default="1", help="X-User-Id (docs 目录归属)")
    ap.add_argument("--lang", default="zh", help="输出语种")
    ap.add_argument("--timeout", type=int, default=300, help="请求超时秒数")
    ap.add_argument("--no-serve", action="store_true", help="不自动拉起服务")
    args = ap.parse_args()

    docs = [d for d in (args.doc or DOCS) if d.strip()]
    transcript = args.transcript or (args.transcript_file and Path(args.transcript_file).read_text(encoding="utf-8")) or TRANSCRIPT
    if not docs:
        print("[ERR] docs 为空: 请编辑脚本顶部 DOCS 或传 --doc")
        return 2

    url = args.base_url.rstrip("/") + args.path
    # 固定走两阶段观测模式: 一阶段 VLM 双字段 JSON + 二阶段 LLM 纪要
    return _run_stages_mode(args, docs, transcript, url)


if __name__ == "__main__":
    raise SystemExit(main())
