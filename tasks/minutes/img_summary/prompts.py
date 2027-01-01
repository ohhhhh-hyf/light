"""tasks/minutes/img_summary/prompts.py -- 本任务的全部 Prompt 装配.

两段式 (2026-12 去 N 版):

1. 阶段一 · 图片理解 (VLM):
   IMG_UNDERSTAND_PROMPT_ID + img_understand_prompt(lang)
   一次调用产出双字段 {"ocr", "understanding"};
   中/英两套独立模板 (语种写死, 不参数化, D8 定稿版),
   按接口 lang 选择 -- VLM 理解语种 = LLM 输出语种 = 接口 lang (§12.5)。

2. 阶段二 · 纪要生成 (LLM):
   SYSTEM_PROMPT_ZH / SYSTEM_PROMPT_EN (100% 静态, 零占位符, 可按语种前缀缓存)
   + build_user_message(understanding, ocr_text, context, lang)
   User 侧集中全部动态量 (三段素材 / 语种 / 条件注入句)。

分工: 「图片内容理解」给结论与趋势, 「图片原始文字」给可核对细节; 冲突时以原文为准。
分点数量完全由模型自主裁量 (System 约束「通常 2~4 点、不超过 6」), 代码只留 10 点宽护栏。
融合机制 (§十二): 相关性三分类 + 分点以图片维度为骨架、讨论增量附着。
输出协议: 纯文本直出 (首行一句总结, 随后编号分点), 不输出 JSON, 支撑真流式。
"""
from __future__ import annotations

from .textutil import count_context_chars

# ── 阶段一 · 图片理解 (VLM) ──────────────────────────────────────────────

IMG_UNDERSTAND_PROMPT_ID = "IMG_UNDERSTAND"


_UNDERSTAND_TEMPLATE_ZH = """你是一名【简体中文】专职视觉信息提取与理解专家。请仔细观察图片，严格按标准 JSON 格式输出 "ocr" 和 "understanding" 两个字段。

【字段定义】
1. "ocr": 仅聚焦图片主体内容区（如 PPT 正文、文档、白板核心区），忠实提取与主题相关的文字、标题、表头、坐标轴标签、图例和关键数字（按阅读顺序，换行用 \\n）。保持原语种，不翻译、不改写。
   - 极密文字（满屏公式推导、整页代码等，约超 400 字）只提取标题、定义式、结论式与关键数字，省略推导中间步骤；常规图片仍完整提取。
   - 忽略无关杂字：水印、页码、软件菜单栏、拍摄环境杂字（如桌面笔记、旁人屏幕），以及 PPT 内嵌示意截图中的无关 UI 按钮或示例文本（截图本身为主体，或被红框/箭头标注强调的除外）。无实质文字则置为 ""。
2. "understanding": 基于图片主体内容与上述 ocr，严格使用【简体中文】输出完整、准确的核心理解（非中文内容全部译为自然中文，仅保留人名、品牌名、型号、代码及物理单位）：
   - 纯文本 / 文档 / PPT：按逻辑层级概括核心主题、关键论点、数据指标（保留时间与单位）、结论与待办，优先突出标红、加粗、框选或箭头强调的重点；页面内嵌的产品截图或配图仅概括其佐证的功能，不展开内部琐碎文字。
   - 统计图 / 表格：说明图表主题、各系列变化趋势、关键数值与极值对比，严格保持行列/指标与数值、单位的对应关系，不得张冠李戴或遗漏主要系列；仅在坐标轴刻度清晰可读时用“约”估算未标数字，刻度不明时只描述趋势与相对高低，严禁强行报数或编造。
   - 流程图 / 架构图：说明核心模块、步骤顺序与上下游流向关系。
   - 100% 忠实于图片，严禁“看图说话”式的外观描述；画面出现真人仅概括为「有人物出现」，不描述外貌、动作或人数。

【输出约束】
- 只输出合法的单层 JSON 对象，严禁包含 ```json 代码块标记、前言或任何解释；字符串内的双引号转义为 \\"。
- 输出示例：{"ocr": "会议议程\\n1.项目进度同步\\n2.风险评审", "understanding": "本次会议包含项目进度同步与风险评审两项核心议程。"}
- 若图片严重模糊无法辨认、纯装饰背景或无任何实质业务信息，严格输出 {"ocr": "", "understanding": ""}，严禁填写“无法识别”“图片模糊”等解释性文字。"""

_UNDERSTAND_TEMPLATE_EN = """You are a dedicated [English] visual information extraction and understanding specialist. Carefully examine the image and strictly output a standard JSON object with two fields: "ocr" and "understanding".

[Field Definitions]
1. "ocr": Focus only on the main content area of the image (e.g., PPT slide body, document, core whiteboard area) and faithfully extract topic-relevant text, titles, headers, axis labels, legends, and key numbers (in reading order, using \\n for line breaks). Keep the original language; do not translate or rewrite.
   - Ignore irrelevant noise: watermarks, page numbers, software menu bars, ambient background text (e.g., desk notes, nearby screens), and irrelevant UI buttons or sample text inside embedded illustrative screenshots in a PPT (unless the screenshot itself is the main subject, or specific text is highlighted with red boxes/arrows). Set to "" if there is no substantive text.
   - Dense text (full-page formulas or code, ~400+ characters): keep only titles, definition and conclusion formulas, and key numbers, omitting intermediate steps; extract normal-density images in full.
2. "understanding": Based on the main visual content and the ocr above, output a complete, accurate core understanding strictly in [English] (translate all non-English content into natural English, keeping only personal names, brand names, model numbers, code, and physical units in their original form):
   - Plain text / Documents / PPT: summarize the core topic, key arguments, metrics (preserving time and units), conclusions, and action items in logical hierarchy, prioritizing visually emphasized points (red text, bold, boxes, or arrows); for embedded product screenshots or illustrative visuals, summarize only the functionality they support without expanding on trivial internal text.
   - Charts / Tables: explain the chart topic, trends across series, key values, and extreme comparisons, strictly preserving the mapping between rows/columns/metrics, values, and units without mismatching or omitting major series; estimate unlabelled values with "approx." only when axis ticks are clearly readable—otherwise describe only trends and relative rankings without forcing numbers or fabricating data.
   - Flowcharts / Architecture diagrams: explain core modules, step sequence, and upstream/downstream flow relationships.
   - Stay 100% faithful to the image and strictly avoid literal appearance descriptions; summarize any visible real people simply as "people present", without describing appearance, actions, or headcount.

[Output Constraints]
- Output only a valid single-level JSON object, with no ```json code fences, preamble, or any explanation; escape double quotes inside strings as \\".
- Example output: {"ocr": "Meeting Agenda\\n1. Project Progress Sync\\n2. Risk Review", "understanding": "This meeting covers two core agenda items: project progress sync and risk review."}
- If the image is too blurry to read, purely decorative, or contains no substantive business information, strictly output {"ocr": "", "understanding": ""}; never write explanatory text such as "unrecognizable" or "image blurry"."""

def _is_en(lang: str | None) -> bool:
    return (lang or "").strip().lower().startswith("en")


def lang_display_name(lang: str) -> str:
    """语种展示名 (阶段二 User 消息用): 简体中文 / English (§12.5, 与阶段一同口径)."""
    return "English" if _is_en(lang) else "简体中文"


def img_understand_prompt(lang: str = "zh") -> str:
    """阶段一 VLM Prompt: 按目标语种二选一 (模板独立, 语种写死, D8)."""
    return _UNDERSTAND_TEMPLATE_EN if _is_en(lang) else _UNDERSTAND_TEMPLATE_ZH


# ── 阶段二 · 纪要生成 (LLM) ──────────────────────────────────────────────

SYSTEM_PROMPT_ZH = """你是一名【简体中文】会议图文纪要专家。请基于【图片内容理解】与【图片原始文字】，并在提供【关联上下文】时结合其内容，生成围绕该图片的会议纪要，要求客观准确、要点完整。

提炼规则（必须严格遵守）：
- 上下文融合：当提供【关联上下文】且与图片相关时，必须以二者共同议题为主线，将讨论中的核心背景、补充数据、决策及待办有机融入纪要（不可遗漏关键讨论信息）；同时准确区分信息来源，严禁将仅来自上下文的讨论内容误述为图片展示的内容。
- 事实边界：严格遵循「图片原始文字 > 图片内容理解 > 关联上下文（提供时仅相关部分）」的优先级，冲突时按优先级采信；准确还原因果、对比、流程及图表趋势，严禁编造任何来源中均不存在的观点、数值、比例或结论，不做过度推断。
- 总结：第一行一句话，50 字以内，以句号结尾。以核心议题或主体作主语，概括总体结论或关键数据（细节留给分点展开）；严禁「会议讨论了」「本次会议围绕」「图中展示了」等元话语开头。
- 分点数量：按实际有效信息量决定，严禁为凑数而强行拆分或扩写。若图片与相关讨论信息单薄，第一行总结已覆盖全部实质内容，则不输出任何分点；有上下文的话，通常 2~4 点（不超过 6 点）。
- 分点写法：总结行之后另起一行输出分点，每点单独一行、以数字编号开头（如"1. "），每点 30 字以内。分点按逻辑顺序（如重要性、流程或因果）展开支撑总结的关键图表、核心数据、原因或讨论结论，做到主次分明、不堆砌次要细节；严禁照搬原文，且总结与分点、分点之间不得重复复述。
- 隐私红线：画面出现真人一律概括为「有人物出现」，不展开人名、动作、外貌、人数；图片文本中的人名（如议程单上的汇报人）按文本内容正常处理。
- 语种与转译：素材混有多语种文字时，先完整理解再归纳，统一输出指定语种；人名、品牌名、型号、代码及物理单位保留原文，专业术语全文前后保持一致；禁止逐字直译。
- 输出格式：直接输出纯文本（总结行 + 编号分点行），不要加"总结："前缀，不要输出 JSON、markdown 代码块或任何额外说明。

最终输出语种必须严格是【简体中文】。"""


SYSTEM_PROMPT_EN = """You are a meeting visual-notes specialist working in [English]. Anchor your notes on [Image Understanding] and [Image Raw Text], and incorporate [Related Context] only when provided and relevant.
Summarize based on facts: be objective, accurate, complete in key points, and clear in expression, without omitting core information or key conclusions.

Rules (must be strictly followed):
- Context fusion: when [Related Context] is provided and relevant to the image, you must organize the notes around the joint core topic and integrate key discussion background, extra data, decisions, and action items (do not omit key discussion takeaways); clearly distinguish sources and never misattribute context-only discussion as content shown in the image.
- Fact boundary: strictly follow the factual hierarchy: [Image Raw Text] > [Image Understanding] > [Related Context] (when provided, relevant parts only); on any conflict, the higher-priority source prevails. Accurately preserve causality, comparisons, workflows, and chart trends; never fabricate opinions, numbers, ratios, or conclusions absent from these sources, and avoid over-inference.
- Summary: the first line is one sentence, around 80-100 characters (about 15-20 words), ending with a period. Use the core topic or subject directly as the sentence subject to summarize the key overall conclusion or critical data (leave specific details for the bullets below); strictly avoid meta-openers such as "The meeting discussed", "This meeting focused on", or "The image shows".
- Bullet count: decide based on the actual amount of substantive information; never force splits or pad content just to meet a count. If the image and relevant discussion are thin and the first-line summary already covers all substantive content, output no bullets; when relevant context is present, usually output 2-4 bullets (no more than 6).
- Bullet style: after the summary line, start a new line for the bullets, one per line, each starting with a number (e.g. "1. "), around 60-90 characters each (about 10-14 words). Order bullets logically (by importance, workflow, or causality) to expand on key charts, data, reasons, or discussion conclusions, prioritizing core points over minor details; never copy source text verbatim or repeat content between the summary and bullets or across bullets.
- Privacy: describe only elements necessary for understanding that do not involve people (e.g. "a meeting room in front of a whiteboard"); any visible person is summarized as "people present", with no names, actions, appearance, or counts; names in the image text (e.g. speakers on an agenda) are handled normally as text.
- Language & translation: when the source material contains mixed languages, fully understand the content before summarizing and output uniformly in the specified language; keep personal names, brand names, model numbers, code, and physical units in their original form, and keep terminology consistent throughout; never do word-for-word literal translation.
- Output format: output plain text only. The first line is the one-sentence summary (no label prefix such as "Summary:"), followed by one numbered bullet per line starting from the second line; never output JSON, markdown code fences, headings, or any extra explanation.
The final output language must be strictly [English]."""


def select_system_prompt(lang: str = "zh") -> str:
    """阶段二 System Prompt: 按目标语种二选一 (静态常量, 可前缀缓存)."""
    return SYSTEM_PROMPT_EN if _is_en(lang) else SYSTEM_PROMPT_ZH


# 上下文厚度阈值 (原 tier_cap 的产品意图, 降级为一句注入提示, 不做硬顶)
CONTEXT_THICK_CHARS = 2000

# 来源范围动态行 (User 任务要求段二选一; 静态常量, 不随请求拼接 System):
# 不传分支 (no_context/unrelated) 只正向陈述依据, 不提及上下文存在与否 (防否定启动);
# related 分支正向授权融合。相关性判定归代码门控 (relevance.judge), System 不再自判。
SCOPE_BASIS_ZH = "- 总结依据：基于图片内容总结。"
SCOPE_BASIS_EN = "- Basis: summarize from the image content."
SCOPE_FUSION_ZH = "- 上下文范围：上下文与图片相关，以图片为主线整合讨论中的背景、补充数据、决策及待办。"
SCOPE_FUSION_EN = (
    "- Context scope: context is relevant; integrate discussion background, "
    "extra data, decisions and action items around the image."
)


def _context_hint(context_chars: int, lang: str) -> str:
    """条件注入句: 关联上下文 ≥2000 字时提示「讨论增量附着分点」(N=0 分支已随 N 机制移除)."""
    if context_chars < CONTEXT_THICK_CHARS:
        return ""
    if _is_en(lang):
        return (
            "The related discussion is substantial: attach the explanations and "
            "conclusions it adds to the relevant bullets, with the image prevailing "
            "on facts."
        )
    return "关联讨论较充分，可将讨论补充的解释与结论附着到相关分点上，事实以图片为准。"


def build_user_message(
    understanding: str,
    ocr_text: str,
    context: str,
    lang: str,
    scope: str = "no_context",
) -> str:
    """装配 User 消息: 图片内容理解 + 图片原始文字 + (仅 related)关联上下文 + 本次任务要求.

    任一段为空时整段省略 (不留空标题); 脚手架与标签随目标语种切换,
    与阶段二 System 的 【图片内容理解】/[Image Understanding] 保持一致。
    scope ∈ {no_context, unrelated, related} (来自 relevance 门控):
    - 上下文段仅 related 且非空时出现 (不传分支物理隔离);
    - 任务要求段二选一动态行: 不传→依据行 / related→融合行;
    - 厚度注入句仅 related 且 ≥2000 字时附「讨论增量附着分点」提示 (Q1 保留)。
    """
    lang_name = lang_display_name(lang)
    und = (understanding or "").strip()
    raw = (ocr_text or "").strip()
    ctx = (context or "").strip()
    related = scope == "related"
    hint = _context_hint(count_context_chars(ctx), lang) if related else ""
    parts: list[str] = []

    if _is_en(lang):
        parts.append("You are writing meeting notes for one meeting image.")
        if und:
            parts.append("[Image Understanding]\n" + und)
        if raw:
            parts.append("[Image Raw Text]\n" + raw)
        if ctx and related:
            parts.append(
                "[Related Context] (supplementary reference; "
                "the image prevails on conflicts)\n" + ctx
            )
        scope_line = SCOPE_FUSION_EN if related else SCOPE_BASIS_EN
        parts.append(
            "[Task Requirements]\n"
            f"- Output language: {lang_name}\n"
            + f"{scope_line}\n"
            + (f"{hint}\n" if hint else "")
            + "- Output the plain-text content directly, following the required output format."
        )
        return "\n\n".join(parts)

    parts.append("你负责为一张会议图片生成纪要。")
    if und:
        parts.append("【图片内容理解】\n" + und)
    if raw:
        parts.append("【图片原始文字】\n" + raw)
    if ctx and related:
        parts.append("【关联上下文】（补充参考，与图片冲突时以图片为准）\n" + ctx)
    scope_line = SCOPE_FUSION_ZH if related else SCOPE_BASIS_ZH
    parts.append(
        "【本次任务要求】\n"
        f"- 输出语种：{lang_name}\n"
        + f"{scope_line}\n"
        + (f"{hint}\n" if hint else "")
        + "- 按输出格式要求直接输出纯文本内容。"
    )
    return "\n\n".join(parts)
