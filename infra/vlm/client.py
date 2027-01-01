"""infra.vlm.client -- 视觉多模态大模型通用客户端 (纯传输层).

职责边界 (2026-12 拆分后):
- 本模块只负责「把一张图片 + 任意 prompt 发出去, 把解析后的 JSON 拿回来」:
  CloudSOA HMAC-SHA256 签名、图片 Base64/EXIF 校正、SSE 流式解析、
  基于语法栈的 JSON 容错补齐 (含流式尾部标记剥离 / 控制字符宽容 /
  前缀解析忽略 Extra data)、失败重试;
- **不含任何任务专属 prompt 或业务 schema 校验**:
  prompt / prompt_id 一律由调用方显式传入, 结果原样返回;
  每个任务在自己的目录下定义 prompt 与结果校验 (如
  tasks/minutes/agenda/prompts.py + tasks/minutes/agenda/vlm.py)。

用法:
    from infra.vlm import VLMClient
    result = VLMClient().predict(img_path, MY_TASK_PROMPT, prompt_id="MY_PROMPT_ID")
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import io
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps
import requests
from dotenv import load_dotenv

logger = logging.getLogger("infra.vlm")

# 保证优先加载 demo 根目录 .env
_DEMO_ROOT = Path(__file__).resolve().parents[2]
if (_DEMO_ROOT / ".env").is_file():
    load_dotenv(_DEMO_ROOT / ".env", override=False)
load_dotenv(override=False)

# 默认服务配置（优先 VLM_* 通用变量, 兼容历史 VLM_AGENDA_* 变量名）
DEFAULT_VLM_ENDPOINT = (
    os.getenv("VLM_ENDPOINT")
    or os.getenv("VLM_AGENDA_ENDPOINT")
    or "http://10.34.23.78:8888/predict"
)
DEFAULT_VLM_APP_ID = (
    os.getenv("VLM_APPID")
    or os.getenv("VLM_AGENDA_APPID")
    or "cvcloud_classify"
)
DEFAULT_VLM_SIGN_KEY = (
    os.getenv("VLM_SIGNKEY")
    or os.getenv("VLM_AGENDA_SIGNKEY")
    or "7F04F5043B894BA598D66E03845F44C10C68B8E90D7347058771209D0B582A7B"
)
DEFAULT_VLM_BID = os.getenv("VLM_BID") or os.getenv("VLM_AGENDA_BID") or "llm_texthawk_test"
DEFAULT_VLM_FLOWID = (
    os.getenv("VLM_FLOWID") or os.getenv("VLM_AGENDA_FLOWID") or "llm_texthawk_test"
)
DEFAULT_VLM_TIMEOUT = int(os.getenv("VLM_TIMEOUT") or os.getenv("VLM_AGENDA_TIMEOUT") or "10")

# 服务端流式输出尾部固定标记 (如 __last_word___), 文本结果需剥离
_SERVICE_MARKER_RE = re.compile(r"__last_word___|__END__|__end__")

# 字符串值内的非法转义 (实测: VLM 把流程图箭头/斜杠吐成裸反斜杠, 如 "规划\Action"):
# JSON 只认 \" \\ \/ \b \f \n \r \u 转义; 其余孤立反斜杠翻倍转义, 解析后内容原样保留
_INVALID_ESCAPE_RE = re.compile(r'\\(?!["\\/bfnrtu])')


def img2b64_string(path: str | Path) -> str:
    """读取图片，依据 EXIF 自动校正旋转方向，并输出标准 JPEG Base64 字符串。"""
    try:
        pil_img = Image.open(path).convert("RGB")
        pil_img = ImageOps.exif_transpose(pil_img)
    except Exception as exc:  # noqa: BLE001
        logger.debug("ImageOps.exif_transpose fallback: %s", exc)
        pil_img = Image.open(path).convert("RGB")

    with io.BytesIO() as buf:
        pil_img.save(buf, format="JPEG")
        return base64.b64encode(buf.getvalue()).decode("utf-8")


def calc_sign(
    data: str,
    sign_key: str,
    query_param: dict[str, str],
    path: list[str],
    method: str,
    app_id: str,
    mode: str = "easy",
) -> tuple[int, str]:
    """生成 CloudSOA-HMAC-SHA256 请求签名。"""
    payload = "" if mode == "easy" else (data or "")

    query_str = ""
    for k, v in query_param.items():
        query_str += f"{k}={v}&"
    if query_str.endswith("&"):
        query_str = query_str[:-1]

    path_str = "".join(f"/{v}" for v in path)
    timestamp = int(time.time() * 1000)
    sign_str = f"{method}&{path_str}&{query_str}&{payload}&appid={app_id}&timestamp={timestamp}"

    sign_key_bytes = sign_key.encode("utf-8")
    sign_str_bytes = sign_str.encode("utf-8")
    sign = base64.b64encode(
        hmac.new(sign_key_bytes, sign_str_bytes, digestmod=hashlib.sha256).digest()
    ).decode("utf-8")
    return timestamp, sign


def _loads_lenient(text: str) -> Any | None:
    """宽容 JSON 解析 (纯 infra 层容错, 三级):

    1. json.loads(strict=False): 允许字符串值内出现真实控制字符 (换行/制表等)——
       VLM 流式吐回的 ocr 文本常含未转义换行, 严格模式会整串拒绝;
    2. JSONDecoder.raw_decode 前缀解析: 只取首个完整 JSON 值, 忽略其后的
       Extra data (流式收尾标记残骸 `__`、末帧重复快照等)。
    解析不了返回 None (由调用方走后续兜底)。
    """
    try:
        return json.loads(text, strict=False)
    except (json.JSONDecodeError, ValueError):
        pass
    stripped = text.lstrip()
    if stripped[:1] not in ("{", "["):
        return None
    try:
        obj, _end = json.JSONDecoder(strict=False).raw_decode(stripped)
        return obj
    except (json.JSONDecodeError, ValueError):
        return None


def safe_load_json(results_list: list[str] | str) -> dict[str, Any]:
    """安全解析大模型返回的 JSON 文本。

    容错链 (2026-12-17 增强):
    - 零宽字符剔除 + **流式尾部标记剥离** (__last_word___ / __END__ 等网关残骸,
      此前仅 text 输出路径剥离, JSON 路径遇标记直接解析失败);
    - **非法转义消毒** (孤立反斜杠翻倍, 如 "规划\\Action" 的 \\A);
    - Markdown 代码块剔除;
    - 宽容解析 (控制字符 + 前缀解析, 见 _loads_lenient);
    - 基于语法栈的括号逆序闭合补齐 (截断恢复);
    - 末位正则提取首个 {...} 块再宽容解析;
    全部失败才返回 {"parse_error": "JSON_INCOMPLETE"}。
    """
    full_str = "".join(results_list) if isinstance(results_list, list) else str(results_list)
    full_str = full_str.replace("\u200b", "").strip()
    full_str = _SERVICE_MARKER_RE.sub("", full_str).strip()
    full_str = _INVALID_ESCAPE_RE.sub(r"\\\\", full_str)

    if full_str.startswith("```"):
        full_str = re.sub(r"^```(?:json)?\s*", "", full_str, flags=re.I)
        full_str = re.sub(r"\s*```$", "", full_str)
        full_str = full_str.strip()

    parsed = _loads_lenient(full_str)
    if parsed is not None:
        if isinstance(parsed, dict):
            return parsed
        return {"items": parsed if isinstance(parsed, list) else []}

    # 基于语法栈自动补齐未闭合的字符串与括号 (截断恢复)
    fixed_str = full_str
    in_string = False
    escape = False
    stack: list[str] = []

    for ch in fixed_str:
        if escape:
            escape = False
            continue
        if ch == "\\":
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue

        if ch in ("{", "["):
            stack.append(ch)
        elif ch == "}" and stack and stack[-1] == "{":
            stack.pop()
        elif ch == "]" and stack and stack[-1] == "[":
            stack.pop()

    if in_string:
        fixed_str += '"'

    while stack:
        top = stack.pop()
        if top == "{":
            fixed_str += "}"
        elif top == "[":
            fixed_str += "]"

    if fixed_str != full_str:
        parsed = _loads_lenient(fixed_str)
        if parsed is not None:
            if isinstance(parsed, dict):
                return parsed
            return {"items": parsed if isinstance(parsed, list) else []}

    m = re.search(r"(\{[\s\S]*\})", full_str)
    if m:
        parsed = _loads_lenient(m.group(1))
        if parsed is not None and isinstance(parsed, dict):
            return parsed
    logger.warning("[VLM] JSON 解析失败，原始文本: %s", full_str[:200])
    return {"parse_error": "JSON_INCOMPLETE", "raw_content": full_str}


class VLMClient:
    """视觉多模态大模型通用客户端: 图片 + 任意 prompt → 结构化 JSON.

    prompt 与 prompt_id 由调用方传入 (任务侧各自定义), 本类不含任何任务专属文案。
    """

    def __init__(
        self,
        endpoint_url: str | None = None,
        app_id: str | None = None,
        sign_key: str | None = None,
        b_id: str | None = None,
        flow_id: str | None = None,
        timeout: int | None = None,
    ) -> None:
        self.endpoint_url = endpoint_url or os.getenv("VLM_ENDPOINT") or os.getenv("VLM_AGENDA_ENDPOINT") or DEFAULT_VLM_ENDPOINT
        self.app_id = app_id or os.getenv("VLM_APPID") or os.getenv("VLM_AGENDA_APPID") or DEFAULT_VLM_APP_ID
        self.sign_key = sign_key or os.getenv("VLM_SIGNKEY") or os.getenv("VLM_AGENDA_SIGNKEY") or DEFAULT_VLM_SIGN_KEY
        self.b_id = b_id or os.getenv("VLM_BID") or os.getenv("VLM_AGENDA_BID") or DEFAULT_VLM_BID
        self.flow_id = flow_id or os.getenv("VLM_FLOWID") or os.getenv("VLM_AGENDA_FLOWID") or DEFAULT_VLM_FLOWID
        timeout_val = timeout if timeout is not None else int(
            os.getenv("VLM_TIMEOUT") or os.getenv("VLM_AGENDA_TIMEOUT") or str(DEFAULT_VLM_TIMEOUT)
        )
        self.timeout = timeout_val

    def predict(
        self,
        image_input: str | Path | bytes,
        prompt: str,
        *,
        prompt_id: str | None = None,
        output: str = "json",
        max_retries: int = 1,
        retry_delay: float = 1.0,
    ) -> dict[str, Any] | str | None:
        """图片 + prompt → 模型返回内容. 失败 (HTTP/解析异常/重试耗尽) 返回 None.

        output:
        - "json" (默认): 解析后的 dict, 原样返回, 不做业务 schema 校验 (由调用方任务判断);
        - "text": 原始文本 (长文本/markdown 理解类任务用, 不做 JSON 解析)。
        """
        if not prompt or not str(prompt).strip():
            raise ValueError("VLMClient.predict 需要非空 prompt")
        if output not in ("json", "text"):
            raise ValueError(f"VLMClient.predict 不支持的 output: {output}")

        temp_file: Path | None = None
        if isinstance(image_input, bytes):
            import tempfile
            temp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
            temp.write(image_input)
            temp.close()
            temp_file = Path(temp.name)
            path_obj = temp_file
        else:
            path_obj = Path(image_input)

        if not path_obj.exists():
            logger.warning("[VLM] 待提取图片文件不存在: %s", image_input)
            return None

        try:
            for attempt in range(1, max_retries + 1):
                try:
                    status_code, raw_chunks = self._request_raw(path_obj, prompt, prompt_id)
                    if status_code == 200:
                        if output == "text":
                            text = "".join(raw_chunks).strip()
                            text = _SERVICE_MARKER_RE.sub("", text).strip()
                            if text:
                                return text
                        else:
                            result = safe_load_json(raw_chunks)
                            if isinstance(result, dict) and "parse_error" not in result:
                                return result
                except Exception as exc:  # noqa: BLE001
                    logger.warning("[VLM] 调用发生异常 (attempt=%d/%d): %s", attempt, max_retries, exc)

                if attempt < max_retries:
                    time.sleep(retry_delay * attempt)

            logger.info("[VLM] 视觉理解未获得有效结果, 返回 None 由调用方降级")
            return None
        finally:
            if temp_file and temp_file.exists():
                try:
                    temp_file.unlink()
                except Exception:
                    pass

    def _request_raw(
        self,
        image_path: Path,
        prompt: str,
        prompt_id: str | None,
    ) -> tuple[int, list[str]]:
        """发一次请求, 返回 (status_code, 模型文本分片列表)."""
        uuid_str = str(int(time.time()))
        url = f"{self.endpoint_url}?bId={self.b_id}&flowId={self.flow_id}&uuId={uuid_str}"
        translocation_id = f"jlq_{uuid_str}"[:63]

        img_b64 = img2b64_string(image_path)
        data: dict[str, Any] = {
            "translocationId": translocation_id,
            "inputFormat": "base64",
            "requestId": translocation_id,
            "image": img_b64,
            "prompt": prompt,
        }
        if prompt_id:
            data["promptId"] = prompt_id
        params = {
            "data": data,
            "meta": {
                "subId": "2",
                "bId": self.b_id,
                "flowId": self.flow_id,
                "uuId": uuid_str,
            },
            "version": "1.2",
        }

        params_str = json.dumps(params, indent=4, ensure_ascii=False)
        path = ["predict"]
        query = {"bId": self.b_id, "flowId": self.flow_id, "uuId": uuid_str}

        timestamp, sign = calc_sign(
            data=params_str,
            sign_key=self.sign_key,
            query_param=query,
            path=path,
            method="POST",
            app_id=self.app_id,
            mode="easy",
        )

        headers = {
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "Content-Type": "application/json;charset=UTF-8",
            "Accept": "text/event-stream;charset=UTF-8",
            "Authorization": (
                f'CLOUDSOA-HMAC-SHA256 appid={self.app_id}, timestamp={timestamp}, '
                f'signmode=easy, signature="{sign}"'
            ),
        }

        session = requests.Session()
        session.trust_env = False

        timeout_val = (min(3.0, float(self.timeout)), float(self.timeout))
        response = session.post(
            url,
            data=params_str.encode("utf-8"),
            headers=headers,
            timeout=timeout_val,
            verify=False,
        )

        if response.status_code != 200:
            return response.status_code, [response.text[:500]]

        pattern = r"\$@START_PREFIX@#\{[\s\S]*?\}\$@END_SUFFIX@#"
        ret_list = re.findall(pattern, response.text)
        results: list[str] = []

        if ret_list:
            for ret in ret_list:
                try:
                    payload = ret.replace("$@START_PREFIX@#", "").replace("$@END_SUFFIX@#", "")
                    res = json.loads(payload)
                    if isinstance(res, dict) and "text" in res and res["text"]:
                        results.append(res["text"])
                except Exception:
                    pass
            # 部分服务末帧为全文快照 (与前面增量拼接相同): 去重避免内容翻倍
            if len(results) > 1 and results[-1] == "".join(results[:-1]):
                results = results[:-1]

        return response.status_code, (results if results else [response.text])
