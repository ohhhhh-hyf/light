"""infra/ocr/client.py -- FOCUS OCR (CloudSOA) 客户端 (零旧代码依赖).

核心能力:
1. 从 .env 读取 OCR_* 配置, CloudSOA-HMAC-SHA256 (easy 模式) 签名鉴权;
2. 图片 EXIF 方向自适应转正后 Base64 转码;
3. 网络错误/5xx 有限重试 (3 次间隔 1s, 写死), 业务 code!=0 不重试;
4. 失效判定链: 解码失败(decode) / 硬失效(hard) 统一返回 OcrResult(ok=False);
5. 软失效(O 过小) 由 purity 模块负责, 本层不判断。

设计依据: img_summary_执行清单.md §6 (2026-12 冻结版), 请求/签名/解包
与已验证的 ocr_interface.py Demo 逐字段一致。
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import io
import json
import logging
import os
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import requests
from dotenv import load_dotenv

logger = logging.getLogger("infra.ocr.client")

_ROOT_ENV = Path(__file__).resolve().parents[2] / ".env"
if _ROOT_ENV.is_file():
    load_dotenv(_ROOT_ENV, override=False)
load_dotenv(override=False)

DEFAULT_OCR_ENDPOINT = "http://10.33.111.33:8080/service"
DEFAULT_OCR_APPID = "hiai"
DEFAULT_OCR_BID = "test_focusocr_fun"
DEFAULT_OCR_FLOWID = "test_focusocr_fun"
DEFAULT_OCR_TIMEOUT = 60

OCR_RETRY_TIMES = 3          # 写死: 网络错误/5xx 重试次数
OCR_RETRY_INTERVAL = 1.0     # 写死: 重试间隔 (秒)


@dataclass
class OcrResult:
    """OCR 调用统一结果契约.

    ok=False 时 raw_result 为 None, fail_type 为失效成因:
    - decode: 图片文件损坏/无法解码 (PIL 阶段抛错)
    - hard:   网络失败/重试耗尽/业务状态码非成功/结构缺失
    - soft:   (由 purity 判定, 本层不产生)
    """

    ok: bool
    raw_result: Optional[dict[str, Any]] = None
    fail_type: Optional[str] = None
    status_code: Optional[str] = None
    elapsed: float = 0.0
    message: str = ""
    meta: dict[str, Any] = field(default_factory=dict)


def img2b64_string(path: str | Path) -> str:
    """读取图片, EXIF 自动转正后输出 JPEG Base64 (解码失败抛异常)."""
    from PIL import Image, ImageOps

    try:
        pil_img = Image.open(path).convert("RGB")
        pil_img = ImageOps.exif_transpose(pil_img)
    except Exception:
        # 二次尝试: 无 EXIF 的损坏文件有时第一次 Image.open 成功但转置失败
        pil_img = Image.open(path).convert("RGB")
    with io.BytesIO() as buf:
        pil_img.save(buf, format="JPEG")
        return base64.b64encode(buf.getvalue()).decode("utf-8")


class OcrClient:
    """FOCUS OCR (CloudSOA) 同步客户端."""

    def __init__(
        self,
        endpoint: str | None = None,
        app_id: str | None = None,
        sign_key: str | None = None,
        b_id: str | None = None,
        flow_id: str | None = None,
        timeout: int | None = None,
    ) -> None:
        self.endpoint = (endpoint or os.getenv("OCR_ENDPOINT") or DEFAULT_OCR_ENDPOINT).strip()
        self.app_id = (app_id or os.getenv("OCR_APPID") or DEFAULT_OCR_APPID).strip()
        self.sign_key = (sign_key or os.getenv("OCR_SIGN_KEY") or "").strip()
        self.b_id = (b_id or os.getenv("OCR_BID") or DEFAULT_OCR_BID).strip()
        self.flow_id = (flow_id or os.getenv("OCR_FLOWID") or DEFAULT_OCR_FLOWID).strip()
        timeout_val = timeout if timeout is not None else _env_int("OCR_TIMEOUT", DEFAULT_OCR_TIMEOUT)
        self.timeout = timeout_val
        self.request_id = "img_summary"
        self.uuid = str(uuid.uuid4())

    # ── 签名 ──────────────────────────────────────────────────────────

    def _get_sign(self) -> tuple[int, str]:
        """CloudSOA-HMAC-SHA256 easy 模式签名 (与 Demo 逐字节一致)."""
        time_stamp = int(time.time() * 1000)
        sign_str = (
            f"{'POST'}&{'/service'}&{''}&{''}&appid={self.app_id}&timestamp={time_stamp}"
        )
        sign = base64.b64encode(
            hmac.new(
                self.sign_key.encode("utf-8"),
                sign_str.encode("utf-8"),
                digestmod=hashlib.sha256,
            ).digest()
        ).decode("utf-8")
        return time_stamp, sign

    # ── 请求与解包 ─────────────────────────────────────────────────────

    def _ocr_post(self, request_data: dict[str, Any]) -> tuple[Optional[dict[str, Any]], Optional[str]]:
        """单次 POST, 返回 (解包后 content[0], 失败状态码)。不抛异常。"""
        stamp, sign = self._get_sign()
        payload = {
            "data": request_data,
            "meta": {
                "subId": "2",
                "bId": self.b_id,
                "flowId": self.flow_id,
                "uuId": self.uuid,
            },
            "version": "1.2",
        }
        header = {
            "Content-Type": "application/json",
            "Authorization": (
                "CLOUDSOA-HMAC-SHA256 appid={}, timestamp={}, "
                'signmode=easy, signature="{}"'.format(self.app_id, stamp, sign)
            ),
        }
        try:
            response = requests.post(self.endpoint, json=payload, headers=header, timeout=self.timeout)
        except Exception as exc:
            logger.warning("[OCR:POST:ERROR] err=%s", exc)
            return None, f"network_error:{exc}"

        if response.status_code != 200:
            return None, f"http_{response.status_code}"

        try:
            response_data = response.json()
        except Exception:
            return None, "invalid_json"

        result = response_data.get("result")
        if not isinstance(result, dict):
            return None, "structure_missing:result"
        code = str(result.get("code", ""))
        if code != "0":
            return None, f"biz_code_{code}"

        content = result.get("content")
        if not isinstance(content, list) or not content:
            return None, "structure_missing:content"

        first = content[0]
        if isinstance(first, str):
            try:
                first = json.loads(first)
            except json.JSONDecodeError:
                return None, "content_parse_error"
        if not isinstance(first, dict):
            return None, "structure_missing:content_type"
        return first, None

    # ── 对外主入口 ─────────────────────────────────────────────────────

    def get_ocr(self, image_path: str | Path) -> OcrResult:
        """识别单张图片: 解码 → 有限重试调用 → 解包 → OcrResult。

        图片解码失败 (fail_type=decode) 与网络/结构失败 (fail_type=hard)
        统一返回 ok=False, 绝不抛异常。
        """
        start = time.perf_counter()
        image_path = Path(image_path)

        # 1. 解码 (损坏文件在此阶段抛错 → decode 失效)
        try:
            image_base64 = img2b64_string(image_path)
        except Exception as exc:
            logger.warning("[OCR:DECODE:ERROR] path=%s err=%s", image_path, exc)
            return OcrResult(
                ok=False,
                fail_type="decode",
                elapsed=round(time.perf_counter() - start, 2),
                message=f"图片无法解码: {exc}",
            )

        # 2. 有限重试 (仅网络错误/5xx; 业务码错不重试)
        request_data = {
            "image": image_base64,
            "ocrLanguage": "0",          # AUTO
            "textShape": "curve_enable",
            "requestId": self.request_id,
            "deviceId": "grey",
            "timeZone": "timeZone",
            "time": "time",
            "language": "language",
            "ext": "ext",
            "resize": "False",
            "enableFilter": "False",
        }
        last_fail: Optional[str] = None
        for attempt in range(1, OCR_RETRY_TIMES + 1):
            unpacked, fail = self._ocr_post(request_data)
            if unpacked is not None:
                return OcrResult(
                    ok=True,
                    raw_result=unpacked,
                    elapsed=round(time.perf_counter() - start, 2),
                    meta={"attempts": attempt},
                )
            last_fail = fail
            # 业务层失败 (非网络) 重试无意义, 直接失败返回
            if not str(fail).startswith("network_error"):
                break
            if attempt < OCR_RETRY_TIMES:
                time.sleep(OCR_RETRY_INTERVAL)

        logger.warning("[OCR:FAIL] path=%s fail=%s attempts=%d", image_path, last_fail, attempt)
        return OcrResult(
            ok=False,
            fail_type="hard",
            status_code=last_fail,
            elapsed=round(time.perf_counter() - start, 2),
            message=f"OCR 调用失败: {last_fail}",
        )


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        return int(str(raw).strip())
    except ValueError:
        return default
