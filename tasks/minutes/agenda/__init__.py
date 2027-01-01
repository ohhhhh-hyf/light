"""tasks.minutes.agenda package：会前既定议程结构化解析（人名清洗/纠偏、多形态议程文本解析）。

议程与实录的对齐（实质讨论判定、议题归属、开讲顺序）由大模型基于语义自行完成，
本地不再做任何 embedding/BM25/Viterbi 式的议题划分打标。
"""
from .parser import (
    AgendaItemParsed,
    AgendaMeta,
    AgendaPlan,
    agenda_plan_to_markdown,
    clean_presenter_names,
    ensure_agenda_plan,
    extract_speakers_from_transcript,
    parse_agenda_text,
)

__all__ = [
    "AgendaItemParsed",
    "AgendaMeta",
    "AgendaPlan",
    "agenda_plan_to_markdown",
    "clean_presenter_names",
    "ensure_agenda_plan",
    "extract_speakers_from_transcript",
    "parse_agenda_text",
]
