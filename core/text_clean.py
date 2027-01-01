"""ASR 转写话轮规整：两行一话轮 → 单行一话轮「【说话人 时间戳】内容」。

场景：ASR 转写的标签行（说话人+时间戳）独立成行、内容在下一行。
入口处统一规整为单行话轮，标签合并为下一行内容的 ``【】`` 前缀：
- 有声纹（说话人x / 实名 / 发言者 1 / 主持人 等）→ ``【说话人 时间戳】内容``；
- 无声纹（机主）→ 去掉「机主」字样、**保留时间戳**，输出 ``【时间戳】内容``。
"""
from __future__ import annotations

import re

# ASR 话轮标签行：整行只有「说话人 + 时间戳」(说话人为不含标点的短文本，时间戳锚定行尾)。
# 时间戳兼容 MM:SS / HH:MM:SS / 带毫秒（00:00:00.06）；水平空白含半角/全角空格、Tab、NBSP。
_ASR_LABEL_RE = re.compile(
    r"^[ \t\u3000\xa0]*"
    r"(?:[•·▪◦‣\-*][ \t\u3000\xa0]*)?"  # 可选行首项目符号（消耗掉，不进入说话人）
    r"(?P<speaker>[^，。！？；：、,.!?;:…()（）【】\[\]\"'“”‘’]{1,40}?)"
    r"[ \t\u3000\xa0]+"
    r"(?P<ts>\d{1,2}:\d{2}(?::\d{2})?(?:\.\d+)?)"
    r"[ \t\u3000\xa0]*$"
)


def normalize_asr_transcript(text: str) -> str:
    """ASR 转写话轮规整：两行一话轮 → 单行一话轮「【说话人 时间戳】内容」。

    - 有声纹（说话人x / 实名 / 发言者 1 / 主持人 等）：标签行合并为下一行内容的
      ``【说话人 时间戳】内容`` 前缀；
    - 无声纹（机主）：去掉「机主」字样、**保留时间戳**，输出 ``【时间戳】内容``；
    - 多行内容话轮只把标签合并到首行，后续内容行原样保留；
    - 无内容标签行（标签行后紧跟标签行/空行/文尾）保留 ``【标签】`` 独立成行；
    - 已是 ``【…】`` 开头的行幂等跳过；正文里的时间词（如「明天下午2点」）不会误伤
      （仅匹配「非标点短文本 + 时间戳」且时间戳收尾的独立行）；
    - 压缩 3+ 连续空行为 1 个空行。

    覆盖：
    - ``说话人1 00:00:00\\n内容`` → ``【说话人1 00:00:00】内容``；
    - ``机主 00:00:00\\n内容`` → ``【00:00:00】内容``；
    - ``机主刚才提到……`` / ``明天下午2点开会`` → 原样保留（不误伤正文）。
    """
    out: list[str] = []
    pending: str | None = None
    for raw in (text or "").splitlines():
        line = raw.strip()
        if not line:
            if pending:
                out.append(pending)
                pending = None
            out.append("")
            continue
        if line.startswith("【"):  # 幂等：已规整行
            if pending:
                out.append(pending)
                pending = None
            out.append(line)
            continue
        m = _ASR_LABEL_RE.match(line)
        if m:  # 标签行 → 挂起，待与下一非空内容行合并
            if pending:
                out.append(pending)
            speaker, ts = m.group("speaker").strip(), m.group("ts")
            pending = f"【{ts}】" if speaker == "机主" else f"【{speaker} {ts}】"
            continue
        if pending:  # 标签 + 首行内容合并
            out.append(f"{pending}{line}")
            pending = None
        else:
            out.append(line)
    if pending:
        out.append(pending)
    return re.sub(r"(?:\r?\n){3,}", "\n\n", "\n".join(out)).strip()


__all__ = ["normalize_asr_transcript"]
