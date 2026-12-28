"""The weekly quality check against a real Postgres, with a fake judge."""
import json
from datetime import timedelta
from types import SimpleNamespace

import pytest

from tests.integration.test_capabilities_v2 import _claim, _fresh
from vendorkb import quality
from vendorkb.config import VendorkbSettings
from vendorkb.db import connect
from vendorkb.metrics_db import snapshot
from vendorkb.taxonomy import capabilities

pytestmark = pytest.mark.asyncio(loop_scope="module")
GOOD = {"read": "right", "misleading": False, "filed": "right", "target": "right", "note": ""}


class Judge:
    """Message Batches that end at once; ``verdict(user text)`` is the reply (None: unusable)."""

    def __init__(self, verdict):
        self.verdict, self.requests = verdict, []
        self.messages = SimpleNamespace(batches=self)

    async def create(self, *, requests):
        self.requests.append(list(requests))
        return SimpleNamespace(id=f"batch_q{id(self)}_{len(self.requests)}")

    async def retrieve(self, batch_id):
        return SimpleNamespace(id=batch_id, processing_status="ended")

    async def results(self, batch_id):
        async def gen():
            for r in self.requests[int(batch_id.rsplit("_", 1)[1]) - 1]:
                v = self.verdict(r["params"]["messages"][0]["content"])
                message = SimpleNamespace(
                    content=[SimpleNamespace(type="text", text="?" if v is None else json.dumps(v))],
                    stop_reason="end_turn",
                    usage=SimpleNamespace(input_tokens=1000, output_tokens=100))
                yield SimpleNamespace(custom_id=r["custom_id"], result=SimpleNamespace(
                    type="succeeded", message=message))
        return gen()


async def _setup(conn, *, new: int, old: int):
    v = await _fresh(conn)
    await conn.execute("DELETE FROM quality_runs")
    await conn.execute("DELETE FROM llm_batches")
    await conn.execute("DELETE FROM llm_batch_items")
    for n in range(new + old):
        c = await _claim(conn, "coverage.backup", "okta", class_id="saas.identity",
                         capability=f"claim {n}", mapped_version=v, value=5, unit="days",
                         quote="kept for 5 days" if n % 2 else "kept for a while")
        if n >= new:
            await conn.execute("UPDATE raw_claims SET created_at = now() - %s WHERE claim_id = %s",
                               (timedelta(days=30), c))
    await capabilities.build(conn)


async def _go(conn, judge, **kw):
    return await quality.run(conn, client=judge, settings=VendorkbSettings(_env_file=None),
                             max_usd=5.0, poll_seconds=0, **{"new": 4, "old": 2, **kw})


async def test_a_run_measures_judges_and_stores(vkb_dsn):
    conn = await connect(vkb_dsn)
    try:
        await _setup(conn, new=6, old=5)
        judge = Judge(lambda user: GOOD)
        report = await _go(conn, judge)
        assert (report.sampled, report.graded, report.serious, report.alarms) == (6, 6, 0, [])
        assert report.gauges["claims"] == 6  # the claims of the last days only
        assert report.gauges["value_not_in_quote"] == 0.5
        assert report.spent_usd == pytest.approx(6 * (1000 * 4 + 100 * 20) / 2e6)
        [requests] = judge.requests
        user = requests[0]["params"]["messages"][0]["content"]
        assert requests[0]["params"]["model"] == "claude-opus-5-6"
        # the fact as an agent sees it, with its definition and its page section
        assert "    claim: claim " in user and "Dimension coverage.backup (" in user
        assert "<page_section>\nsynthetic text\n</page_section>" in user
        cur = await conn.execute("SELECT stratum, count(*) FROM quality_facts GROUP BY 1")
        assert dict(await cur.fetchall()) == {"new": 4, "old": 2}
        s = await snapshot(conn)
        assert (s.quality["graded_serious"], s.quality["new_claims"], s.quality_alarms) == (0, 6, 0)
        assert s.quality_ts is not None
        # the next run's "new" starts where this one did: a short week is filled with old facts
        again = await _go(conn, judge)
        assert again.gauges == {"claims": 0} and again.sampled == 6
    finally:
        await conn.close()


async def test_bad_facts_trip_the_alarm_and_are_listed(vkb_dsn):
    conn = await connect(vkb_dsn)
    try:
        await _setup(conn, new=6, old=2)
        bad = {**GOOD, "filed": "wrong", "note": "not about backup"}
        report = await _go(conn, Judge(lambda user: bad))
        assert report.serious == 6 and report.rates["filed_wrong"] == 1
        assert any("6 of 6 graded facts (all)" in a for a in report.alarms)
        assert report.worst[0]["note"] == "not about backup"
        assert (await snapshot(conn)).quality_alarms == len(report.alarms)
    finally:
        await conn.close()


async def test_replies_that_cannot_be_read_are_an_alarm_not_a_pass(vkb_dsn):
    conn = await connect(vkb_dsn)
    try:
        await _setup(conn, new=6, old=2)
        report = await _go(conn, Judge(lambda user: None))
        assert report.graded == 0 and report.alarms == ["only 0 of 6 sampled facts were graded"]
    finally:
        await conn.close()


async def test_no_grading_asks_nothing(vkb_dsn):
    conn = await connect(vkb_dsn)
    try:
        await _setup(conn, new=2, old=0)
        report = await _go(conn, None, new=0, old=0)
        assert report.sampled == 0 and report.gauges["claims"] == 2 and report.alarms == []
    finally:
        await conn.close()
