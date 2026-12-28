"""The negative check against a real Postgres, with a fake Message Batches client."""
import json
import re
from types import SimpleNamespace

import pytest

from tests.integration.test_capabilities_v2 import _claim, _fresh
from vendorkb.claims import negatives
from vendorkb.config import VendorkbSettings
from vendorkb.db import connect
from vendorkb.taxonomy import capabilities

pytestmark = pytest.mark.asyncio(loop_scope="module")


class Client:
    """Batches that end at once; ``answers``: capability -> [check, review] as (holds, extent)."""

    def __init__(self, answers):
        self.answers, self.batches_made = answers, []
        self.messages = SimpleNamespace(batches=self)

    async def create(self, *, requests):
        self.batches_made.append(list(requests))
        return SimpleNamespace(id=f"batch_{id(self)}_{len(self.batches_made)}")

    async def retrieve(self, batch_id):
        return SimpleNamespace(id=batch_id, processing_status="ended")

    async def results(self, batch_id):
        async def gen():
            for r in self.batches_made[int(batch_id.rsplit("_", 1)[1]) - 1]:
                user = r["params"]["messages"][0]["content"]
                cap = re.search(r"^Claim: NOT supported: ([^|\n]+)", user, re.M).group(1).strip()
                answer = self.answers[cap][0 if "sonnet" in r["params"]["model"] else 1]
                text = json.dumps({"holds": answer[0], "extent": answer[1]}) if answer else "?"
                yield SimpleNamespace(custom_id=r["custom_id"], result=SimpleNamespace(
                    type="succeeded", message=SimpleNamespace(
                        content=[SimpleNamespace(type="text", text=text)], stop_reason="end_turn",
                        usage=SimpleNamespace(input_tokens=1000, output_tokens=100))))
        return gen()

    def asked(self, model):
        return sorted(re.search(r"supported: ([^|\n]+)", r["params"]["messages"][0]["content"])
                      .group(1).strip() for b in self.batches_made for r in b
                      if model in r["params"]["model"])


async def _setup(conn):
    v = await _fresh(conn)
    for t in ("llm_batches", "llm_batch_items", "claim_negatives"):
        await conn.execute(f"DELETE FROM {t}")
    return v


async def _no(conn, v, capability, **kw):
    return str(await _claim(conn, "coverage.backup", "okta", class_id="saas.identity",
                            support="not_supported", capability=capability, mapped_version=v, **kw))


async def _run(conn, client, **kw):
    return await negatives.run(conn, client=client, settings=VendorkbSettings(_env_file=None),
                               poll_seconds=0, **{"check_max_usd": 1.0, "review_max_usd": 1.0, **kw})


async def test_negatives_are_checked_reviewed_and_published(vkb_dsn):
    conn = await connect(vkb_dsn)
    try:
        v = await _setup(conn)
        whole = await _no(conn, v, "whole")
        part = await _no(conn, v, "part", target_scope="guest users", quote="Guests: no")
        wrong = await _no(conn, v, "wrong")
        saved = await _no(conn, v, "saved")
        yes = str(await _claim(conn, "coverage.restore", "okta", class_id="saas.identity",
                               mapped_version=v))
        client = Client({"whole": [(True, "whole")], "part": [(True, "exception")],
                         "wrong": [(False, "whole"), (False, "whole")],
                         "saved": [(False, "exception"), (True, "exception")]})
        report = await _run(conn, client)
        assert (report.check.whole, report.check.exception, report.check.untrue) == (1, 1, 2)
        assert (report.review.untrue, report.review.exception, report.waiting) == (1, 1, 0)
        assert client.asked("opus") == ["saved", "wrong"]  # only what did not hold
        assert "scope: guest users" in client.batches_made[0][0]["params"]["messages"][0][
            "content"] + client.batches_made[0][1]["params"]["messages"][0]["content"] + str(
            client.batches_made[0])
        built = await capabilities.build(conn)
        assert built.support_excluded == 1
        cur = await conn.execute("SELECT claim_id::text, extent FROM capabilities")
        assert dict(await cur.fetchall()) == {whole: "whole", part: "exception",
                                              saved: "exception", yes: None}
        assert wrong not in {f.claim_id for f in (await capabilities.query(
            conn, capabilities.CapFilter(target="okta"))).facts}
        again = Client({})
        assert (await _run(conn, again)).check.claims == 0 and again.batches_made == []
    finally:
        await conn.close()


async def test_a_negative_beside_a_yes_is_an_exception_unless_it_comes_from_a_table(vkb_dsn):
    conn = await connect(vkb_dsn)
    try:
        v = await _setup(conn)
        await _claim(conn, "coverage.backup", "okta", class_id="saas.identity", mapped_version=v)
        prose = await _no(conn, v, "prose")
        row = await _no(conn, v, "row", quote="| Guests | No | Yes |")
        alone = await _no(conn, v, "alone", object_type="user")  # its own heading: no yes there
        client = Client({"row": [(True, "whole")], "alone": [(True, "whole")]})
        await _run(conn, client)
        assert client.asked("sonnet") == ["alone", "row"]
        await capabilities.build(conn)
        cur = await conn.execute("SELECT claim_id::text, extent FROM capabilities"
                                 " WHERE support = 'not_supported'")
        assert dict(await cur.fetchall()) == {prose: "exception", row: "whole", alone: "whole"}
    finally:
        await conn.close()


async def test_a_claim_filed_elsewhere_is_asked_again(vkb_dsn):
    conn = await connect(vkb_dsn)
    try:
        v = await _setup(conn)
        cid = await _no(conn, v, "moved")
        await _run(conn, Client({"moved": [(False, "whole"), (False, "whole")]}))
        await conn.execute("UPDATE raw_claims SET dimension_id = 'retention.maximum_period'"
                           " WHERE claim_id = %s", (cid,))
        assert await negatives.waiting(conn, v) == 1
        await _run(conn, Client({"moved": [(True, "whole")]}))
        cur = await conn.execute("SELECT heading, holds, extent, review_holds FROM claim_negatives")
        assert await cur.fetchall() == [("retention.maximum_period|okta|", True, "whole", None)]
    finally:
        await conn.close()


async def test_a_budget_and_a_bad_reply_leave_the_claim_waiting(vkb_dsn):
    conn = await connect(vkb_dsn)
    try:
        v = await _setup(conn)
        await _no(conn, v, "dear")
        report = await _run(conn, Client({}), check_max_usd=1e-6)
        assert (report.check.skipped_by_budget, report.waiting) == (1, 1)
        client = Client({"dear": [None, None]})
        await _run(conn, client, wait=False)  # submits
        report = await _run(conn, client, wait=False)  # collects "?", asks again
        assert (report.check.invalid, report.check.answered, report.check.claims) == (1, 0, 1)
    finally:
        await conn.close()


@pytest.mark.parametrize("text", [None, "", "{}", '{"holds": 1, "extent": "whole"}',
                                  '{"holds": true, "extent": "most"}'])
def test_an_unusable_reply_is_refused(text):
    with pytest.raises(ValueError):
        negatives.parse(text)
