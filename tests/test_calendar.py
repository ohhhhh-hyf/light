# -*- coding: utf-8 -*-
"""会议日历模块单元测试（合并自 test_calendar_tool/b1b2/c1c2/h 四文件，表驱动零网络）。

覆盖四节：
1. 会议开始时间严格契约（normalize_meeting_start 合法/空值/非法输入）；
2. B1/B2 回归：会前会后+日期组合、裸月份确定性规则（基准 2026-12-18 15:41 周五）；
3. C1/C2 回归：模糊周/工作日收编 + 窄区间确定性规则（基准 2026-12-21 10:00 周一）；
4. H1-H6 及后续修复回归：周对齐/塌缩守卫/年年前后/Q初/裸年份/time_slot/窗口区间/
   零点切日/裸会后/裸相对时长/前缀路由/明早归一等工作日让路（基准 2026-12-22 16:00 周二）。
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest

from infra.calendar.fast_path import _HAS_CJK_RE, try_fast_extract
from infra.calendar.prompts import build_extraction_user_prompt, select_extraction_system_prompt
from infra.calendar.models import DateRule, DateSpec, DeadlineIR, TimeRule, TimeSpec
from infra.calendar.tool import MeetingTimeFormatError, normalize_meeting_start, resolve_deadline


# ────────────────────────────── 第 1 节：会议开始时间严格契约（原 test_calendar_tool.py） ──────────────────────────────
def test_meeting_time_format_error_is_value_error():
    """MeetingTimeFormatError 必须是 ValueError 子类，便于上层按 ValueError 兜底。"""
    assert issubclass(MeetingTimeFormatError, ValueError)


@pytest.mark.parametrize(
    "raw, expected",
    [
        # 仅接受 'YYYY-MM-DD HH:MM'，补齐秒并绑定 +08:00
        ("2026-11-13 14:00", "2026-11-13T14:00:00+08:00"),
        # 仅接受 'YYYY-MM-DD HH:MM:SS'
        ("2026-11-13 14:00:00", "2026-11-13T14:00:00+08:00"),
        # 前后空白先 strip 再校验
        ("  2026-11-13 14:00  ", "2026-11-13T14:00:00+08:00"),
        # 跨天/跨年边界
        ("2026-01-01 00:00", "2026-01-01T00:00:00+08:00"),
        ("2026-12-31 23:59:59", "2026-12-31T23:59:59+08:00"),
        # 闰年合法日期
        ("2024-02-29 08:30", "2024-02-29T08:30:00+08:00"),
    ],
)
def test_normalize_meeting_start_valid(raw: str, expected: str):
    """合法输入必须归一化为精确的 YYYY-MM-DDTHH:MM:SS+08:00 字符串。"""
    assert normalize_meeting_start(raw) == expected


@pytest.mark.parametrize("raw", ["", "   ", None])
def test_normalize_meeting_start_empty_returns_empty(raw):
    """空串 / 纯空白 / None 统一返回空串，表示未提供会议时间（态 B）。"""
    assert normalize_meeting_start(raw) == ""


@pytest.mark.parametrize(
    "raw",
    [
        # 斜杠日期
        "2026/11/13 14:00",
        # 纯日期
        "2026-11-13",
        # ISO T 分隔
        "2026-11-13T14:00:00",
        # 带 UTC 时区后缀
        "2026-11-13 14:00:00Z",
        # 带 +08:00 时区偏移
        "2026-11-13 14:00+08:00",
        "2026-11-13T14:00:00+08:00",
        # 中文日期
        "2026年11月13日 14:00",
        # 纯时间
        "14:00",
        # 非零填充
        "2026-1-3 9:00",
        "2026-01-3 09:00",
        # 形态合法但日期不存在
        "2026-02-30 10:00",
        "2026-13-01 10:00",
        "2026-11-13 24:00",
        "2026-11-13 14:60",
        "2026-11-13 14:00:60",
    ],
)
def test_normalize_meeting_start_invalid_raises(raw: str):
    """所有非法格式/非法日期都必须抛 MeetingTimeFormatError，不得静默降级。"""
    with pytest.raises(MeetingTimeFormatError):
        normalize_meeting_start(raw)

# ────────────────────────────── 第 2 节：B1/B2 回归（原 test_calendar_b1b2.py，基准 MEETING=2026-12-18 15:41 周五） ──────

MEETING = "2026-12-18 15:41:00"  # 周五────────────────────────
def _resolve(text: str):
    ir = try_fast_extract(0, text)
    assert ir is not None, f"fast_path 应命中: {text}"
    return ir, resolve_deadline(MEETING, ir)


class TestB1RelativeMeetingWithDate:
    def test_tomorrow_after_meeting_one_hour(self):
        ir, res = _resolve("明天会后一小时")
        assert ir.date.rule == DateRule.OFFSET_DAYS and ir.date.amount == 1
        assert ir.time.rule == TimeRule.RELATIVE_MEETING and ir.time.offset_minutes == 60
        assert res.deadline == "2026/12/19 16:41" and res.kind == "datetime"
        assert res.error is None

    def test_after_meeting_one_hour_same_day_backward_compat(self):
        ir, res = _resolve("会后一小时")
        assert ir.date.rule == DateRule.SAME_DAY
        assert res.deadline == "2026/12/18 16:41"

    def test_before_meeting_15min(self):
        _, res = _resolve("会前15分钟")
        assert res.deadline == "2026/12/18 15:26"

    def test_bare_friday_on_friday_is_today(self):
        _, res = _resolve("周五会后半小时")
        assert res.deadline == "2026/12/18 16:11"

    def test_next_friday_after_meeting(self):
        _, res = _resolve("下周五会后半小时")
        assert res.deadline == "2026/12/25 16:11"

    def test_ir_schema_accepts_combination(self):
        ir = DeadlineIR.model_validate(
            {"index": 0, "raw": "明天会后一小时", "rule": "offset_days", "amount": 1, "offset_minutes": 60}
        )
        assert ir.date.rule == DateRule.OFFSET_DAYS
        assert ir.time.rule == TimeRule.RELATIVE_MEETING


class TestB2BareMonth:
    def test_bare_december_meeting_in_december(self):
        ir, res = _resolve("12月")
        assert ir.date.rule == DateRule.MONTH_END and ir.date.target_month == 12
        assert res.deadline == "2026/12/31" and res.kind == "date"

    def test_bare_march_rolls_next_year(self):
        _, res = _resolve("3月")
        assert res.deadline == "2027/03/31"
        assert "year_inferred_next_year" in res.warnings

    def test_explicit_next_year_march(self):
        _, res = _resolve("明年3月")
        assert res.deadline == "2027/03/31"
        assert "year_inferred_next_year" not in res.warnings

    def test_december_before_new_year(self):
        _, res = _resolve("12月元旦之前")
        assert res.deadline == "2026/12/31"

    def test_month_day_not_swallowed(self):
        ir, res = _resolve("12月15号")
        assert ir.date.rule == DateRule.MONTH_DAY
        # 无显式年: 下一次出现 (会议 12-18 已过当年 12-15)
        assert res.deadline == "2027/12/15"

    def test_month_end_not_swallowed(self):
        ir, res = _resolve("12月底")
        assert ir.date.target_month is None and ir.date.month_offset == 0
        assert res.deadline == "2026/12/31"

    def test_offset_months_not_swallowed(self):
        ir, res = _resolve("3个月后")
        assert ir.date.rule == DateRule.OFFSET_MONTHS and ir.date.amount == 3
        assert res.deadline == "2027/03/18"

    def test_month_window_still_declined(self):
        assert try_fast_extract(0, "12月内") is None

# ────────────────────────────── 第 3 节：C1/C2 回归（原 test_calendar_c1c2.py，基准 MEETING_C12=2026-12-21 10:00 周一） ──

MEETING_C12 = "2026-12-21 10:00:00"  # 周一────────────────────────────
def _res_c12(text):
    ir = try_fast_extract(0, text)
    assert ir is not None, f"fast_path 应命中: {text}"
    return resolve_deadline(MEETING_C12, ir)


class TestC1FuzzyWeekWorkday:
    def test_expected_two_weeks(self):
        r = _res_c12("预计两周")
        assert r.deadline == "2027/01/03" and r.error is None

    def test_expected_three_weeks(self):
        assert _res_c12("预计三周").deadline == "2027/01/10"

    def test_expected_2_weeks_digit(self):
        assert _res_c12("预计2周").deadline == "2027/01/03"

    def test_expected_three_workdays(self):
        assert _res_c12("预计三个工作日").deadline == "2026/12/23"

    def test_expected_two_workdays(self):
        assert _res_c12("预计2个工作日").deadline == "2026/12/22"

    def test_fuzzy_days_backward(self):
        assert _res_c12("预计三天").deadline == "2026/12/23"

    def test_fuzzy_week_with_date_cue_declined(self):
        assert try_fast_extract(0, "明天预计两周") is None


class TestC2NarrowRange:
    def test_next_mon_to_next_fri(self):
        r = _res_c12("下周一到下周五")
        assert r.kind == "range"
        assert r.deadline_start == "2026/12/28" and r.deadline_end == "2027/01/01"

    def test_bare_mon_to_wed(self):
        r = _res_c12("周一到周三")
        assert r.deadline_start == "2026/12/21" and r.deadline_end == "2026/12/23"

    def test_this_mon_to_this_fri(self):
        r = _res_c12("本周一到本周五")
        assert r.deadline_start == "2026/12/21" and r.deadline_end == "2026/12/25"

    def test_tomorrow_to_day_after(self):
        r = _res_c12("明天到后天")
        assert r.deadline_start == "2026/12/22" and r.deadline_end == "2026/12/23"

    def test_today_to_tomorrow(self):
        r = _res_c12("今天到明天")
        assert r.deadline_start == "2026/12/21" and r.deadline_end == "2026/12/22"

    def test_candidates_still_declined(self):
        assert try_fast_extract(0, "周五或下周五") is None

    def test_non_narrow_range_still_declined(self):
        assert try_fast_extract(0, "下周一至周五") is None

# ────────────────────────────── 第 4 节：H1-H6 及后续修复回归（原 test_calendar_h.py，基准 MEETING_H=2026-12-22 16:00 周二）

MEETING_H = "2026-12-22 16:00:00"  # 周二 ──────────────────────────────
def _res(text):
    ir = try_fast_extract(0, text)
    assert ir is not None, f"fast_path 应命中: {text}"
    return resolve_deadline(MEETING_H, ir)


def _range(text, a, b):
    r = _res(text)
    assert r.kind == "range" and r.error is None, (text, r)
    assert r.deadline_start == a and r.deadline_end == b, (text, r.deadline_start, r.deadline_end)


def _date(text, d):
    r = _res(text)
    assert r.deadline == d and r.error is None, (text, r.deadline, r.error)


class TestH1RangeWeekAlign:
    def test_mon_to_wed(self):
        _range("周一到周三", "2026/12/28", "2026/12/30")

    def test_sat_to_tue(self):
        _range("周六到周二", "2026/12/26", "2026/12/29")

    def test_next_fri_to_next_mon(self):
        _range("下周五到下周一", "2027/01/01", "2027/01/04")

    def test_fri_to_mon(self):
        _range("周五到周一", "2026/12/25", "2026/12/28")


class TestH2Collapse:
    def test_today_to_this_fri(self):
        _range("今天到本周五", "2026/12/22", "2026/12/25")

    def test_tomorrow_to_next_wed(self):
        _range("明天到下周三", "2026/12/23", "2026/12/30")

    def test_guard_rejects_collapsed_ir(self):
        ir = DeadlineIR(
            index=0, raw="今天到本周五", status="resolved",
            date=DateSpec(rule=DateRule.OFFSET_DAYS, amount=0),
            time=TimeSpec(rule=TimeRule.ALL_DAY),
        )
        r = resolve_deadline(MEETING_H, ir)
        assert r.kind == "none" and r.error and "塌缩" in r.error

    def test_single_endpoint_not_guarded(self):
        # "截止到周五" 单端点: 守卫不命中, 正常解析为周五
        ir = DeadlineIR(
            index=0, raw="截止到周五", status="resolved",
            date=DateSpec(rule=DateRule.WEEKDAY, target_weekday=5, week_offset=None),
            time=TimeSpec(rule=TimeRule.ALL_DAY),
        )
        r = resolve_deadline(MEETING_H, ir)
        assert r.deadline == "2026/12/25" and r.error is None


class TestH3YearYear:
    def test_hou_nian_nian_chu(self):
        _date("后年年初", "2028/01/01")

    def test_ming_nian_nian_di(self):
        _date("明年年底", "2027/12/31")

    def test_qu_nian_nian_chu(self):
        _date("去年年初", "2025/01/01")


class TestH4DaQianTian:
    def test_da_qian_tian(self):
        _date("大前天", "2026/12/19")

    def test_qian_tian_unchanged(self):
        _date("前天", "2026/12/20")


class TestH5QuarterStart:
    def test_q1_chu(self):
        _date("Q1初", "2027/01/01")

    def test_q2_chu(self):
        _date("Q2初", "2027/04/01")

    def test_q4_chu(self):
        _date("Q4初", "2027/10/01")

    def test_q3_mo_unchanged(self):
        _date("Q3末", "2027/09/30")

    def test_di_san_ji_du_chu(self):
        _date("第三季度初", "2027/07/01")


class TestH6BareYear:
    def test_qu_nian(self):
        _date("去年", "2025/12/31")

    def test_qian_nian(self):
        _date("前年", "2024/12/31")

    def test_jin_nian(self):
        _date("今年", "2026/12/31")

    def test_ming_nian(self):
        _date("明年", "2027/12/31")

    def test_hou_nian(self):
        _date("后年", "2028/12/31")


class TestP1C4DateSlot:
    def test_ming_tian_xia_wu(self):
        r = _res("明天下午")
        assert r.deadline == "2026/12/23" and r.time_slot == "下午"

    def test_zhou_er_shang_wu_roll(self):
        r = _res("周二上午")
        assert r.deadline == "2026/12/29" and r.time_slot == "上午"

    def test_ming_tian_bang_wan(self):
        r = _res("明天傍晚")
        assert r.deadline == "2026/12/23" and r.time_slot == "下班前"

    def test_ben_zhou_wu_xia_wu(self):
        r = _res("本周五下午")
        assert r.deadline == "2026/12/25" and r.time_slot == "下午"

    def test_date_clock_still_llm(self):
        assert try_fast_extract(0, "明天下午3点") is None


class TestP1D5WindowRange:
    def test_san_tian_nei(self):
        _range("三天内", "2026/12/22", "2026/12/25")

    def test_ben_zhou_nei(self):
        _range("本周内", "2026/12/22", "2026/12/27")

    def test_ming_tian_zhi_nei(self):
        _range("明天之内", "2026/12/22", "2026/12/23")

    def test_jin_tian_zhi_nei(self):
        _range("今天之内", "2026/12/22", "2026/12/22")

    def test_ben_yue_nei(self):
        _range("本月内", "2026/12/22", "2026/12/31")

    def test_n_tian_hou_unchanged(self):
        _date("3天后", "2026/12/25")


class TestP1D2ZeroSplit:
    def test_jin_tian_ling_dian(self):
        _date("今天零点", "2026/12/23 00:00")

    def test_jin_wan_ling_dian(self):
        _date("今晚零点", "2026/12/23 00:00")

    def test_ming_tian_ling_dian(self):
        _date("明天零点", "2026/12/23 00:00")

    def test_hou_tian_ling_dian(self):
        _date("后天零点", "2026/12/24 00:00")

    def test_zhou_wu_ling_dian(self):
        _date("周五零点", "2026/12/25 00:00")

    def test_jin_wan_12_unchanged(self):
        _date("今晚12点", "2026/12/23 00:00")


class TestP1D4BareAfterMeeting:
    def test_hui_hou(self):
        r = _res("会后")
        assert r.deadline == "2026/12/22" and r.time_slot == "下班前"

    def test_jin_tian_hui_hou(self):
        r = _res("今天会后")
        assert r.deadline == "2026/12/22" and r.time_slot == "下班前"

    def test_hui_hou_one_hour_unchanged(self):
        r = _res("会后一小时")
        assert r.deadline == "2026/12/22 17:00"


class TestP1L11BareRelative:
    def test_ban_xiao_shi_hou(self):
        _date("半小时后", "2026/12/22 16:30")

    def test_liang_xiao_shi_hou(self):
        _date("两小时后", "2026/12/22 18:00")

    def test_15_fen_zhong_qian(self):
        _date("15分钟前", "2026/12/22 15:45")

    def test_ming_tian_liang_xiao_shi_hou(self):
        _date("明天两小时后", "2026/12/23 18:00")

    def test_3_tian_hou_unchanged(self):
        _date("3天后", "2026/12/25")


class TestBackwardCompat:
    def test_c2_next_mon_to_next_fri(self):
        _range("下周一到下周五", "2026/12/28", "2027/01/01")

    def test_b1_tomorrow_after_meeting(self):
        r = _res("明天会后一小时")
        assert r.deadline == "2026/12/23 17:00"

    def test_b2_bare_month(self):
        _date("12月", "2026/12/31")


class TestP0RangePrefix:
    """O4: 跨周区间右端点带前缀 → 正常让路 LLM（不再塌缩拒答）；同前缀仍确定性 range。"""

    def test_mixed_prefix_yields_llm(self):
        for t in ("本周一到下周三", "周一到下周三", "周五到下周一"):
            assert try_fast_extract(0, t) is None, t

    def test_same_prefix_still_range(self):
        _range("本周三到本周五", "2026/12/23", "2026/12/25")
        _range("下周一到下周五", "2026/12/28", "2027/01/01")

    def test_left_prefix_right_bare_yields(self):
        assert try_fast_extract(0, "下周一到周五") is None


class TestP0FuzzyRouting:
    """O1/O2/O3: fuzzy 与歧义/日期线索/内 的路由一致性。"""

    def test_fuzzy_plus_ambiguity_yields(self):
        for t in ("预计三天左右", "大概三天左右", "预计两周左右", "预计三天前后"):
            assert try_fast_extract(0, t) is None, t

    def test_fuzzy_plus_date_cue_yields(self):
        assert try_fast_extract(0, "预计三天明天开会") is None

    def test_fuzzy_nei_is_range(self):
        _range("预计三天内", "2026/12/22", "2026/12/25")

    def test_bare_nei_aligned(self):
        _range("三天内", "2026/12/22", "2026/12/25")

    def test_fuzzy_plain_unchanged(self):
        _date("预计三天", "2026/12/24")
        _date("大概三天", "2026/12/24")
        _date("预计两周", "2027/01/04")


class TestP1MingZaoAlign:
    """P1(a): 明早 归一为 明天早上，逐例同路由。"""

    def test_ming_zao_pure_slot(self):
        r = _res("明早")
        assert r.deadline == "2026/12/23" and r.time_slot == "上午"

    def test_ming_tian_zao_shang_aligned(self):
        r = _res("明天早上")
        assert r.deadline == "2026/12/23" and r.time_slot == "上午"

    def test_ming_zao_clock_yields(self):
        assert try_fast_extract(0, "明早8点") is None
        assert try_fast_extract(0, "明早六点") is None

    def test_ming_tian_zao_shang_clock_yields(self):
        assert try_fast_extract(0, "明天早上8点") is None


class TestP1WorkdayNeiYields:
    """P1: N个工作日内由 1.2 让路（D 内 alt 已移除，行为不变）。"""

    def test_workday_nei_yields(self):
        assert try_fast_extract(0, "3个工作日内") is None
        assert try_fast_extract(0, "三个工作日内") is None

    def test_workday_hou_unchanged(self):
        _date("3个工作日后", "2026/12/25")


class TestFixSlotMorning:
    """回归: slot_map 一早 误删 周一早上 的 一(周一)+早 → 周上 → IMPLICIT_DATE。"""

    def test_zhou_yi_zao_shang(self):
        r = _res("周一早上")
        assert r.deadline == "2026/12/28" and r.time_slot == "上午"

    def test_ben_zhou_yi_zao_shang(self):
        r = _res("本周一早上")
        assert r.deadline == "2026/12/21" and r.time_slot == "上午"

    def test_xia_zhou_yi_zao_shang(self):
        r = _res("下周一早上")
        assert r.deadline == "2026/12/28" and r.time_slot == "上午"

    def test_zhou_er_zao_shang(self):
        r = _res("周二早上")
        assert r.deadline == "2026/12/29" and r.time_slot == "上午"

    def test_ming_tian_yi_zao(self):
        r = _res("明天一早")
        assert r.deadline == "2026/12/23" and r.time_slot == "上午"

    def test_ben_zhou_wu_xia_wu_unchanged(self):
        r = _res("本周五下午")
        assert r.deadline == "2026/12/25" and r.time_slot == "下午"


class TestFixMonthBefore:
    """回归: J 把裸 X月之前 误判 X个月前(OFFSET_MONTHS 负)；应落 L2 月底。"""

    def test_ming_nian_wu_yue_xia_wu_zhi_qian(self):
        r = _res("明年5月下午之前")
        assert r.deadline == "2027/05/31" and r.time_slot == "下午"

    def test_ming_nian_jiu_yue_ling_dian_zhi_qian(self):
        _date("明年9月零点之前", "2027/09/30 00:00")

    def test_san_ge_yue_zhi_qian_unchanged(self):
        _date("三个月之前", "2026/09/22")

    def test_5_ge_yue_qian_unchanged(self):
        _date("5个月前", "2026/07/22")

    def test_san_ge_yue_hou_unchanged(self):
        _date("三个月后", "2027/03/22")


class TestThisTimeWeek:
    """周级'这个时候'族 → 相对整周偏移(保留会议周几), date-only 无钟点。"""

    def test_xia_zhou_zhe_ge_shi_hou(self):
        r = _res("下周这个时候")
        assert r.deadline == "2026/12/29" and r.kind == "date" and r.time_slot is None

    def test_shang_zhou_zhe_ge_shi_hou(self):
        r = _res("上周这个时候")
        assert r.deadline == "2026/12/15" and r.kind == "date"

    def test_ben_zhou_zhe_ge_shi_hou(self):
        r = _res("本周这个时候")
        assert r.deadline == "2026/12/22" and r.kind == "date"

    def test_xia_xia_zhou_zhe_ge_shi_hou(self):
        r = _res("下下周这个时候")
        assert r.deadline == "2027/01/05" and r.kind == "date"

    def test_xia_zhou_zhe_shi(self):
        r = _res("下周这时")
        assert r.deadline == "2026/12/29" and r.kind == "date"

    def test_xia_zhou_ci_shi(self):
        r = _res("下周此时")
        assert r.deadline == "2026/12/29" and r.kind == "date"

    def test_xia_zhou_tong_yi_shi_jian(self):
        r = _res("下周同一时间")
        assert r.deadline == "2026/12/29" and r.kind == "date"

    def test_ming_tian_zhe_ge_shi_hou_unchanged(self):
        r = _res("明天这个时候")
        assert r.deadline == "2026/12/23" and r.kind == "date"

    def test_hou_tian_zhe_ge_shi_hou_unchanged(self):
        r = _res("后天这个时候")
        assert r.deadline == "2026/12/24" and r.kind == "date"


# ══ 英文高频时间表达（fast_path 收编 + CalendarLLM 双语兜底，方案 C 混合）════════
class TestEnFastPathHighFreq:
    """英文高频纯日期/纯时段族命中（resolve_deadline 全链路，基准会议周二）。"""

    @pytest.mark.parametrize(
        ("text", "expect"),
        [
            # EOD / COB / end of day → 当天 + 下班前
            ("EOD", ("same_day", "18:00")),
            ("finish it by COB", ("same_day", "18:00")),
            ("end of day", ("same_day", "18:00")),
            # tonight / this+时段 → 当天 + 对应时段
            ("submit tonight", ("same_day", "23:59:59")),
            ("send it this morning", ("same_day", "12:00:00")),
            ("this afternoon", ("same_day", "18:00")),
            # today → 当天全天
            ("due today", ("same_day", "18:00")),
            # tomorrow(±时段) / day after tomorrow → 相对自然日
            ("by tomorrow", ("offset_days1", "18:00")),
            ("tomorrow morning", ("offset_days1", "12:00:00")),
            ("tomorrow evening", ("offset_days1", "23:59:59")),
            ("the day after tomorrow", ("offset_days2", "18:00")),
            ("day after tomorrow", ("offset_days2", "18:00")),  # 无 the 变体（防退回 tomorrow=1）
            ("day after tomorrow morning", ("offset_days1", "12:00:00")),  # 无 the 变体 + 时段
            # this/next/last + weekday；裸/by/on weekday（下一次出现）
            ("this Friday", ("weekday0_5", "18:00")),
            ("next Monday", ("weekday1_1", "18:00")),
            ("last Friday", ("weekday-1_5", "18:00")),
            ("on Friday", ("weekday_5", "18:00")),
            ("by Friday", ("weekday_5", "18:00")),
            ("Friday afternoon", ("weekday_5", "18:00")),
            ("Monday morning", ("weekday_1", "12:00:00")),
            # end of month / month-end
            ("by end of month", ("month_end0", "18:00")),
            ("end of this month", ("month_end0", "18:00")),
            ("end of next month", ("month_end1", "18:00")),
            # end of Q[1-4] / end of the/next quarter
            ("by end of Q1", ("quarter_t1", "18:00")),
            ("Q3 end", ("quarter_t3", "18:00")),
            ("end of the quarter", ("quarter_0", "18:00")),
            ("end of next quarter", ("quarter_1", "18:00")),
            # in N days/weeks / N days from now
            ("in 3 days", ("offset_days3", "18:00")),
            ("in two weeks", ("offset_weeks2", "18:00")),
            ("3 days from now", ("offset_days3", "18:00")),
            ("one week from now", ("offset_weeks1", "18:00")),
        ],
    )
    def test_en_high_freq(self, text, expect):
        rule_key, _ = expect
        # 只断言 fast_path 的 IR 语义（零网络，不依赖会议基准日期）
        ir = try_fast_extract(0, text)
        assert ir is not None, f"未命中: {text}"
        d = ir.date
        if rule_key == "same_day":
            assert d.rule == DateRule.SAME_DAY
        elif rule_key.startswith("offset_days"):
            assert d.rule == DateRule.OFFSET_DAYS and d.amount == int(rule_key[len("offset_days"):])
        elif rule_key.startswith("offset_weeks"):
            assert d.rule == DateRule.OFFSET_WEEKS and d.amount == int(rule_key[len("offset_weeks"):])
        elif rule_key.startswith("weekday"):
            wo_str = rule_key[len("weekday"):].split("_")[0]
            tw = int(rule_key.split("_")[1])
            assert d.rule == DateRule.WEEKDAY and d.target_weekday == tw
            if wo_str:
                assert d.week_offset == int(wo_str)
        elif rule_key.startswith("month_end"):
            assert d.rule == DateRule.MONTH_END and d.month_offset == int(rule_key[len("month_end"):])
        elif rule_key.startswith("quarter_t"):
            assert d.rule == DateRule.QUARTER_END and d.target_quarter == int(rule_key[len("quarter_t"):])
        elif rule_key.startswith("quarter_"):
            assert d.rule == DateRule.QUARTER_END and d.quarter_offset == int(rule_key[len("quarter_"):])


class TestEnFastPathYield:
    """英文长尾/歧义/钟点/组合多候选 → 让路 LLM（双语 prompt 兜底）。"""

    @pytest.mark.parametrize(
        "text",
        [
            "maybe tomorrow", "around Friday", "3pm", "at 3 o'clock", "15:00",
            "next week", "next month", "next quarter", "every Friday", "monthly",
            "weekly", "quarterly", "Monday 3pm", "tomorrow EOD", "today or Friday",
            "by Friday or Monday", "before the launch", "sometime next month",
            "roughly in 3 days", "Monday or Tuesday",
        ],
    )
    def test_en_yield_to_llm(self, text):
        assert try_fast_extract(0, text) is None


class TestEnFastPathNone:
    """英文无时间表达 → status=none（不让 LLM 空转）。"""

    @pytest.mark.parametrize("text", ["ASAP", "asap", "no deadline", "whenever"])
    def test_en_none(self, text):
        ir = try_fast_extract(0, text)
        assert ir is not None and ir.status == "none"


class TestEnFastPathCjkGuard:
    """语言分派守卫：含中文字符的文本不走英文链（中文回归由既有测试覆盖）。"""

    def test_mixed_text_not_routed_en(self):
        # 含中文 → 走中文链，"tomorrow" 不被英文链截走（组合让路/中文链自然处理）
        assert _HAS_CJK_RE.search("明天之前完成") is not None
        assert _HAS_CJK_RE.search("due tomorrow") is None


class TestEnPromptBilingual:
    """CalendarLLM deadline 提取双语 Prompt。"""

    def test_select_by_lang(self):
        zh = select_extraction_system_prompt("zh")
        en = select_extraction_system_prompt("en")
        assert "待办截止时间语义解析器" in zh and "deadline semantic parser" in en
        assert zh != en

    def test_user_prompt_by_lang(self):
        zh = build_extraction_user_prompt([{"index": 0, "text": "明天"}], lang="zh")
        en = build_extraction_user_prompt([{"index": 0, "text": "tomorrow"}], lang="en")
        assert "请解析" in zh and "Parse the deadline" in en

    def test_lang_propagation_default_zh(self):
        # 默认 lang=zh：不传 lang 时行为与旧版一致
        assert select_extraction_system_prompt() == select_extraction_system_prompt("zh")
