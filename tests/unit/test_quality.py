"""quality.py pieces that need no database."""
import pytest

from vendorkb import quality

GOOD = {"read": "right", "misleading": False, "filed": "loose", "target": "right", "note": ""}


@pytest.mark.parametrize("change, serious", [
    ({}, False), ({"read": "minor"}, False), ({"read": "wrong"}, True), ({"misleading": True}, True),
    ({"filed": "wrong"}, True), ({"target": "wrong"}, True)])
def test_what_makes_a_fact_serious(change, serious):
    assert quality.is_serious({**GOOD, **change}) is serious


@pytest.mark.parametrize("value, quote, found", [
    (99, "up to 99 years", True), (99, "up to 999 years", False), (10000, "10,000 items", True),
    (2.5, "every 2\\.5 hours", True), (2, "Two copies are kept", True), (1, "once a day", True),
    (20e9, "20 billion objects", True), (15, "every quarter of an hour", False)])
def test_whether_the_quote_holds_the_number(value, quote, found):
    assert quality.value_in_quote(value, quote) is found


def _run(serious=10, graded=100, **gauges):
    return {"serious": serious, "graded": graded, "gauges": {"claims": 5000, **gauges}}


def test_a_usual_week_raises_nothing():
    past = [_run(not_supported=x) for x in (.08, .10, .09, .11)]
    assert quality.alarms({"claims": 4000, "not_supported": .13},
                          {"new": (8, 60), "old": (4, 40)}, past) == []


def test_a_bad_batch_of_facts_alarms_even_without_history():
    [alarm] = quality.alarms({"claims": 10}, {"new": (17, 60), "old": (0, 0)}, [])[:1]
    assert "17 of 60 graded facts (new)" in alarm and "12% was usual" in alarm


def test_a_slow_decline_alarms_over_several_runs():
    before = [_run(serious=8) for _ in range(5)]
    recent = [_run(serious=13) for _ in range(3)]
    graded = {"new": (9, 60), "old": (5, 40)}  # no alarm by itself
    found = quality.alarms({"claims": 0}, graded, [*recent, *before])
    assert len(found) == 1 and "over the last 4 runs" in found[0]


def test_a_gauge_alarms_when_it_leaves_its_history():
    past = [_run(unfiled=x) for x in (.25, .27, .24, .26)]
    now = {"claims": 3000, "unfiled": .45}
    [alarm] = quality.alarms(now, {}, past)
    assert alarm.startswith("unfiled is 45.0% of the new claims")
    assert quality.alarms(now, {}, past[:3]) == []  # too little history
    assert quality.alarms({**now, "claims": 50}, {}, past) == []  # too few claims


def test_the_binomial_tail():
    assert quality.binomial_tail(0, 10, .3) == pytest.approx(1)
    assert quality.binomial_tail(10, 10, .5) == pytest.approx(.5 ** 10)
