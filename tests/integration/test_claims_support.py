"""The claim support check (claims.support) against a real Postgres, with fake clients.

Every vendor, phrase and quote here is invented for the tests."""
import asyncio
import json
import re
from pathlib import Path
from types import SimpleNamespace

import httpx
import openai
import psycopg
import pytest
import yaml

from tests.integration.test_capabilities_v2 import _claim
from vendorkb import task_runs
from vendorkb.claims import support
from vendorkb.config import VendorkbSettings
from vendorkb.db import connect, init_schema
from vendorkb.taxonomy import capabilities, llm, load

FIXTURE = Path(__file__).parent.parent / "fixtures" / "taxonomy_v2_small.yaml"
TOPIC = {"id": "loss", "name": "Data loss", "triggers": ["data loss"],
         "aspects": [
             {"id": "keeping", "name": "Keeping copies", "query": "How long copies are kept",
              "cues": ["Retention"],
              "dimensions": ["retention.maximum_period", "schedule.backup_frequency"]},
             {"id": "getting_back", "name": "Getting data back", "query": "Restoring objects",
              "dimensions": ["coverage.restore"]}]}
RETENTION, FREQUENCY, RESTORE = ("retention.maximum_period", "schedule.backup_frequency",
                                 "coverage.restore")
CHECKER = "anthropic/claude-haiku-5.5@high/support-v3"
REVIEWER = "anthropic/claude-opus-5.5@low/review-v2"


def _settings(**overrides) -> VendorkbSettings:
    return VendorkbSettings(_env_file=None, **{
        "support_backend": "openai", "support_model": "anthropic/claude-haiku-5.5",
        "support_review_model": "anthropic/claude-opus-5.5", **overrides})


class Fake:
    """OpenAI-shaped: the verdict for a claim is looked up by its capability text; an exception
    is raised, a string is returned as the reply text."""

    def __init__(self, verdicts: dict[str, object]):
        self.verdicts = verdicts
        self.calls: list[dict] = []
        self.chat = SimpleNamespace(completions=self)

    def asked(self, system: str | None = None) -> list[str]:
        """The capabilities asked about (with ``system``: by that step only), sorted."""
        return sorted(_capability(c) for c in self.calls
                      if system is None or c["messages"][0]["content"] == system)

    async def create(self, **params):
        self.calls.append(params)
        verdict = self.verdicts[_capability(params)]
        if isinstance(verdict, Exception):
            raise verdict
        text = verdict if isinstance(verdict, str) else json.dumps({"supported": verdict})
        message = SimpleNamespace(content=text, refusal=None)
        return SimpleNamespace(
            choices=[SimpleNamespace(finish_reason="stop", message=message)],
            usage=SimpleNamespace(prompt_tokens=300, completion_tokens=20, cost=0.0002))


def _capability(params: dict) -> str:
    return re.search(r"^Capability: (.*)$", params["messages"][1]["content"], re.M).group(1)


async def _fresh(conn, tmp_path: Path) -> str:
    await conn.execute("DROP TABLE IF EXISTS claim_support, capabilities, raw_claims,"
                       " rejected_claims, extractions, extract_batches, chunks, documents CASCADE")
    await init_schema(conn, embed_dim=8)
    doc = yaml.safe_load(FIXTURE.read_text(encoding="utf-8"))
    doc["topics"] = [TOPIC]
    path = tmp_path / "taxonomy.yaml"
    path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    await load.load_taxonomy(conn, path)
    version = await load.current_version(conn)
    assert version is not None
    return version


async def _fact(conn, version: str, dimension: str, capability: str, *, vendor="Alpha",
                text="synthetic text", **kw) -> str:
    kw.setdefault("mapped_version", version)
    claim_id = await _claim(conn, dimension, vendor=vendor, capability=capability, **kw)
    await conn.execute("UPDATE chunks SET text = %s WHERE chunk_id ="
                       " (SELECT chunk_id FROM raw_claims WHERE claim_id = %s)", (text, claim_id))
    return str(claim_id)


async def _verdict(conn, claim_id: str, supported: bool, review: bool | None = None) -> None:
    await conn.execute(
        "INSERT INTO claim_support (claim_id, supported, checker, review_supported, reviewer)"
        " VALUES (%s, %s, 'test', %s, %s)",
        (claim_id, supported, review, None if review is None else "test"))


async def _rows(conn) -> dict[str, tuple]:
    cur = await conn.execute("SELECT claim_id::text, supported, checker, review_supported,"
                             " reviewer, cost_usd FROM claim_support")
    return {row[0]: row[1:] for row in await cur.fetchall()}


async def _capability_ids(conn) -> set[str]:
    cur = await conn.execute("SELECT claim_id::text FROM capabilities")
    return {row[0] for row in await cur.fetchall()}


async def test_only_unchecked_positive_claims_on_topic_dimensions_are_due(vkb_dsn, tmp_path):
    conn = await connect(vkb_dsn)
    try:
        version = await _fresh(conn, tmp_path)
        due = {await _fact(conn, version, RETENTION, "kept for a year"),
               await _fact(conn, version, RESTORE, "restores users", support="partial")}
        await _fact(conn, version, RETENTION, "not kept", support="not_supported")
        await _fact(conn, version, "coverage.backup", "backs up users")  # no topic lists it
        await _fact(conn, version, FREQUENCY, "nightly", mapped_version="2-older")
        checked = await _fact(conn, version, FREQUENCY, "hourly")
        await _verdict(conn, checked, True)
        assert {r.claim_id for r in await support.due_for_check(conn, version)} == due
        assert len(await support.due_for_check(conn, version, limit=1)) == 1
    finally:
        await conn.close()


async def test_a_run_stores_each_verdict_once_and_asks_with_the_checker_settings(vkb_dsn,
                                                                                   tmp_path):
    conn = await connect(vkb_dsn)
    try:
        version = await _fresh(conn, tmp_path)
        good = await _fact(conn, version, RETENTION, "kept for a year")
        bad = await _fact(conn, version, RETENTION, "generic advice")
        fake = Fake({"kept for a year": True, "generic advice": False})
        report = await support.run(conn, client=fake, settings=_settings(), check_max_usd=1.0,
                                   review_max_usd=0.0)
        assert (report.check.claims, report.check.calls) == (2, 2)
        assert (report.check.supported, report.check.unsupported) == (1, 1)
        rows = await _rows(conn)
        assert rows[good][:2] == (True, CHECKER) and rows[bad][:2] == (False, CHECKER)
        assert rows[good][4] > 0  # the reported cost
        request = fake.calls[0]
        assert request["model"] == "anthropic/claude-haiku-5.5"
        assert request["extra_body"]["reasoning"] == {"effort": "high"}
        assert request["messages"][0]["content"] == support.CHECK_SYSTEM
        assert "Vendor: Alpha\nProduct: P\nPage title: Doc\n" in request["messages"][1]["content"]
        # no review budget: `bad` stays flagged (and in capabilities) until a later run
        assert report.review.skipped_by_budget == 1
        assert (report.flagged, report.rejected) == (1, 0)

        again = await support.run(conn, client=fake, settings=_settings(), check_max_usd=1.0,
                                  review_max_usd=1.0)
        assert again.check.claims == 0 and again.review.claims == 1
    finally:
        await conn.close()


async def test_support_reports_progress(vkb_dsn, tmp_path):
    conn = await connect(vkb_dsn)
    try:
        version = await _fresh(conn, tmp_path)
        await _fact(conn, version, RETENTION, "kept for a year")
        await _fact(conn, version, RETENTION, "generic advice")
        fake = Fake({"kept for a year": True, "generic advice": False})
        with task_runs.recording() as rec:
            report = await support.run(conn, client=fake, settings=_settings(),
                                       check_max_usd=1.0, review_max_usd=1.0)
        assert rec.calls
        done, total, spent = rec.calls[-1]
        assert done == total == report.check.claims + report.review.claims == 3
        assert spent == pytest.approx(report.check.spent_usd + report.review.spent_usd)
        assert spent > 0
    finally:
        await conn.close()

async def test_a_failed_or_unusable_call_writes_no_verdict(vkb_dsn, tmp_path):
    conn = await connect(vkb_dsn)
    try:
        version = await _fresh(conn, tmp_path)
        broken = await _fact(conn, version, RETENTION, "provider error")
        garbled = await _fact(conn, version, RETENTION, "garbled reply")
        fake = Fake({"provider error": RuntimeError("upstream 502"),
                     "garbled reply": '{"supported": "maybe"}'})
        report = await support.run(conn, client=fake, settings=_settings(), check_max_usd=1.0,
                                   review_max_usd=0.0)
        assert report.check.invalid == 2 and len(report.check.errors) == 2
        assert await _rows(conn) == {}
        assert {r.claim_id for r in await support.due_for_check(conn, version)} == {broken,
                                                                                   garbled}
    finally:
        await conn.close()


async def test_the_budget_stops_a_step_before_it_spends(vkb_dsn, tmp_path):
    conn = await connect(vkb_dsn)
    try:
        version = await _fresh(conn, tmp_path)
        for n in range(3):
            await _fact(conn, version, RETENTION, f"kept {n}")
        fake = Fake({})
        report = await support.run(conn, client=fake, settings=_settings(),
                                   check_max_usd=0.000001, review_max_usd=0.0)
        assert report.check.stopped_by_budget and report.check.skipped_by_budget == 3
        assert fake.calls == [] and await _rows(conn) == {}
    finally:
        await conn.close()


async def test_flagged_claims_stay_until_reviewed_and_only_rejected_ones_are_left_out(
        vkb_dsn, tmp_path):
    conn = await connect(vkb_dsn)
    try:
        version = await _fresh(conn, tmp_path)
        alpha_ok = await _fact(conn, version, RETENTION, "alpha ok")
        alpha_flag = await _fact(conn, version, RETENTION, "alpha flagged")
        beta_flag = await _fact(conn, version, RETENTION, "beta flagged", vendor="Beta")
        gamma_flag = await _fact(conn, version, RESTORE, "gamma flagged", vendor="Gamma")
        await _verdict(conn, alpha_ok, True)
        for flagged in (alpha_flag, beta_flag, gamma_flag):
            await _verdict(conn, flagged, False)
        assert await support.flagged_ids(conn) == sorted([alpha_flag, beta_flag, gamma_flag])
        # a flag alone never costs a fact
        built = await capabilities.build(conn)
        assert built.support_excluded == 0
        assert {alpha_ok, alpha_flag, beta_flag, gamma_flag} <= await _capability_ids(conn)

        fake = Fake({"alpha flagged": False, "beta flagged": False, "gamma flagged": True})
        report = await support.run(conn, client=fake, settings=_settings(), check_max_usd=1.0,
                                   review_max_usd=1.0)
        assert fake.asked(support.CHECK_SYSTEM) == []
        assert fake.asked(support.REVIEW_SYSTEM) == ["alpha flagged", "beta flagged",
                                                     "gamma flagged"]
        request = fake.calls[-1]
        assert request["model"] == "anthropic/claude-opus-5.5"
        assert request["extra_body"]["reasoning"] == {"effort": "low"}
        assert request["messages"][0]["content"] == support.REVIEW_SYSTEM
        assert (report.review.calls, report.review.supported, report.review.unsupported) == (
            3, 1, 2)
        rows = await _rows(conn)
        assert rows[beta_flag][2:4] == (False, REVIEWER)
        assert rows[gamma_flag][2:4] == (True, REVIEWER)
        assert (report.flagged, report.rejected) == (0, 2)

        # the rejected claims are left out: Beta's only fact goes, so Beta loses the dimension
        built = await capabilities.build(conn)
        assert built.support_excluded == 2
        ids = await _capability_ids(conn)
        assert {alpha_ok, gamma_flag} <= ids and not {alpha_flag, beta_flag} & ids
        cur = await conn.execute("SELECT count(*) FROM capabilities WHERE vendor = 'Beta'")
        assert (await cur.fetchone())[0] == 0

        # a verdict is per claim: without the topics the rejected claims stay out
        doc = yaml.safe_load(FIXTURE.read_text(encoding="utf-8"))
        path = tmp_path / "no-topics.yaml"
        path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
        await load.load_taxonomy(conn, path)
        assert await load.current_version(conn) == version  # topics are not in the version
        assert await support.topic_dimensions(conn) == []
        assert (await capabilities.build(conn)).support_excluded == 2
        assert not {alpha_flag, beta_flag} & await _capability_ids(conn)
        again = await support.run(conn, client=fake, settings=_settings(), check_max_usd=1.0,
                                  review_max_usd=1.0)
        assert (again.check.claims, again.review.claims) == (0, 0) and len(fake.calls) == 3
    finally:
        await conn.close()


async def test_a_held_lock_does_nothing(vkb_dsn, tmp_path):
    conn = await connect(vkb_dsn)
    other = await connect(vkb_dsn)
    try:
        version = await _fresh(conn, tmp_path)
        await _fact(conn, version, RETENTION, "kept for a year")
        await other.execute("SELECT pg_advisory_lock(%s)", (support.LOCK_KEY,))
        fake = Fake({})
        report = await support.run(conn, client=fake, settings=_settings(), check_max_usd=1.0,
                                   review_max_usd=1.0)
        assert report.locked and fake.calls == []
    finally:
        await other.execute("SELECT pg_advisory_unlock(%s)", (support.LOCK_KEY,))
        await other.close()
        await conn.close()


async def test_without_topics_nothing_is_in_scope(vkb_dsn):
    conn = await connect(vkb_dsn)
    try:
        await conn.execute("DROP TABLE IF EXISTS claim_support, capabilities, raw_claims,"
                           " rejected_claims, extractions, extract_batches, chunks, documents"
                           " CASCADE")
        await init_schema(conn, embed_dim=8)
        await load.load_taxonomy(conn, FIXTURE)
        version = await load.current_version(conn)
        await _fact(conn, version, RETENTION, "kept for a year")
        assert await support.due_for_check(conn, version) == []
        assert await support.topic_dimensions(conn) == []
        assert (await capabilities.build(conn)).support_excluded == 0
    finally:
        await conn.close()


class Status(Exception):
    """An API error with an HTTP status, as both SDKs' errors carry it."""

    def __init__(self, status_code: int):
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


async def test_a_claim_deleted_while_asked_is_skipped_and_the_run_finishes(vkb_dsn, tmp_path):
    conn = await connect(vkb_dsn)
    other = await connect(vkb_dsn)
    try:
        version = await _fresh(conn, tmp_path)
        doomed = await _fact(conn, version, RETENTION, "deleted meanwhile")
        kept = await _fact(conn, version, RETENTION, "kept for a year")

        class Deleting(Fake):
            async def create(self, **params):
                if _capability(params) == "deleted meanwhile":
                    await other.execute("DELETE FROM raw_claims WHERE claim_id = %s", (doomed,))
                return await super().create(**params)

        fake = Deleting({"deleted meanwhile": True, "kept for a year": True})
        report = await support.run(conn, client=fake, settings=_settings(), check_max_usd=1.0,
                                   review_max_usd=1.0)
        assert (report.check.calls, report.check.vanished, report.check.supported) == (2, 1, 1)
        assert set(await _rows(conn)) == {kept}
        cur = await other.execute("SELECT pg_try_advisory_lock(%s)", (support.LOCK_KEY,))
        assert (await cur.fetchone())[0]  # released after every call finished
        await other.execute("SELECT pg_advisory_unlock(%s)", (support.LOCK_KEY,))
    finally:
        await other.close()
        await conn.close()


@pytest.mark.parametrize("error", [Status(401), Status(402), Status(403), Status(404),
                                   TypeError("Could not resolve authentication method")])
async def test_an_error_no_retry_can_fix_stops_the_step(vkb_dsn, tmp_path, error):
    conn = await connect(vkb_dsn)
    try:
        version = await _fresh(conn, tmp_path)
        for n in range(4):
            await _fact(conn, version, RETENTION, f"kept {n}")
        fake = Fake({f"kept {n}": error for n in range(4)})
        with pytest.raises(type(error)):
            await support.run(conn, client=fake, settings=_settings(support_concurrency=1),
                              check_max_usd=1.0, review_max_usd=1.0)
        assert len(fake.calls) == 1 and await _rows(conn) == {}
    finally:
        await conn.close()


async def test_a_transient_status_fails_only_its_claim(vkb_dsn, tmp_path):
    conn = await connect(vkb_dsn)
    try:
        version = await _fresh(conn, tmp_path)
        for n in range(4):
            await _fact(conn, version, RETENTION, f"kept {n}")
        fake = Fake({f"kept {n}": Status(503) for n in range(4)})
        report = await support.run(conn, client=fake, settings=_settings(), check_max_usd=1.0,
                                   review_max_usd=1.0)
        assert report.check.invalid == 4 and len(fake.calls) == 4
    finally:
        await conn.close()


def _bad_request(message: str) -> openai.BadRequestError:
    response = httpx.Response(400, request=httpx.Request("POST", "http://router.test/v1"))
    return openai.BadRequestError(message, response=response, body=None)


async def test_a_bad_request_stops_the_step_but_a_rate_limit_fails_only_its_claim(
        vkb_dsn, tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "RATE_LIMIT_BACKOFF_S", 0.0)
    conn = await connect(vkb_dsn)
    try:
        version = await _fresh(conn, tmp_path)
        for n in range(3):
            await _fact(conn, version, RETENTION, f"kept {n}")
        fake = Fake({f"kept {n}": _bad_request("invalid schema") for n in range(3)})
        with pytest.raises(openai.BadRequestError):
            await support.run(conn, client=fake, settings=_settings(support_concurrency=1),
                              check_max_usd=1.0, review_max_usd=1.0)
        assert len(fake.calls) == 1
        fake = Fake({f"kept {n}": _bad_request("rate limit exceeded") for n in range(3)})
        report = await support.run(conn, client=fake, settings=_settings(), check_max_usd=1.0,
                                   review_max_usd=1.0)
        assert report.check.invalid == 3 and await _rows(conn) == {}
    finally:
        await conn.close()


async def test_a_claim_deleted_by_an_open_transaction_is_skipped(vkb_dsn, tmp_path):
    """The deleter's transaction is still open when the verdict is written: the foreign key
    check waits for it, then fails, and the claim counts as vanished."""
    conn = await connect(vkb_dsn)
    deleter = await psycopg.AsyncConnection.connect(vkb_dsn)  # not autocommit
    try:
        version = await _fresh(conn, tmp_path)
        doomed = await _fact(conn, version, RETENTION, "deleted meanwhile")
        kept = await _fact(conn, version, RETENTION, "kept for a year")
        commits = []

        async def commit_later():
            await asyncio.sleep(0.5)
            await deleter.commit()
            commits.append(True)

        class Deleting(Fake):
            async def create(self, **params):
                if _capability(params) == "deleted meanwhile":
                    await deleter.execute("DELETE FROM raw_claims WHERE claim_id = %s",
                                          (doomed,))
                    asyncio.get_running_loop().create_task(commit_later())
                return await super().create(**params)

        fake = Deleting({"deleted meanwhile": True, "kept for a year": True})
        report = await support.run(conn, client=fake, settings=_settings(), check_max_usd=1.0,
                                   review_max_usd=1.0)
        assert commits == [True]
        assert (report.check.calls, report.check.vanished, report.check.supported) == (2, 1, 1)
        assert set(await _rows(conn)) == {kept}
    finally:
        await deleter.close()
        await conn.close()


async def test_a_claim_deleted_before_its_review_is_skipped(vkb_dsn, tmp_path):
    conn = await connect(vkb_dsn)
    try:
        version = await _fresh(conn, tmp_path)
        doomed = await _fact(conn, version, RETENTION, "deleted meanwhile")
        await _verdict(conn, doomed, False)

        class Deleting(Fake):
            async def create(self, **params):
                await conn.execute("DELETE FROM raw_claims WHERE claim_id = %s", (doomed,))
                return await super().create(**params)

        report = await support.run(conn, client=Deleting({"deleted meanwhile": False}),
                                   settings=_settings(), check_max_usd=1.0, review_max_usd=1.0)
        assert (report.review.calls, report.review.vanished, report.review.unsupported) == (
            1, 1, 0)
    finally:
        await conn.close()


async def test_a_stopped_check_still_lets_the_review_run(vkb_dsn, tmp_path):
    conn = await connect(vkb_dsn)
    try:
        version = await _fresh(conn, tmp_path)
        await _fact(conn, version, RETENTION, "never checked")
        flagged = await _fact(conn, version, RETENTION, "flagged earlier")
        await _verdict(conn, flagged, False)
        fake = Fake({"never checked": Status(404), "flagged earlier": False})
        with pytest.raises(Status):
            await support.run(conn, client=fake, settings=_settings(), check_max_usd=1.0,
                              review_max_usd=1.0)
        assert fake.asked(support.REVIEW_SYSTEM) == ["flagged earlier"]
        assert (await _rows(conn))[flagged][2] is False
    finally:
        await conn.close()


class FakeAnthropic:
    """Anthropic-shaped: ``messages.create`` with token usage and no reported cost."""

    def __init__(self, verdicts: dict[str, bool]):
        self.verdicts = verdicts
        self.calls: list[dict] = []
        self.messages = self

    async def create(self, **params):
        self.calls.append(params)
        capability = re.search(r"^Capability: (.*)$", params["messages"][0]["content"],
                               re.M).group(1)
        text = json.dumps({"supported": self.verdicts[capability]})
        return SimpleNamespace(
            content=[SimpleNamespace(type="thinking", thinking=""),
                     SimpleNamespace(type="text", text=text)],
            stop_reason="end_turn", usage=SimpleNamespace(input_tokens=500, output_tokens=100))


async def test_the_default_anthropic_backend_prices_each_step_from_tokens(vkb_dsn, tmp_path):
    conn = await connect(vkb_dsn)
    try:
        version = await _fresh(conn, tmp_path)
        claim = await _fact(conn, version, RETENTION, "generic advice")
        fake = FakeAnthropic({"generic advice": False})
        settings = VendorkbSettings(_env_file=None)  # the defaults: Anthropic, Sonnet then Opus
        report = await support.run(conn, client=fake, settings=settings, check_max_usd=1.0,
                                   review_max_usd=1.0)
        check, review = fake.calls
        assert (check["model"], review["model"]) == ("claude-sonnet-5-6", "claude-opus-5-6")
        assert check["output_config"]["effort"] == "high"
        assert review["output_config"]["effort"] == "low"
        assert check["output_config"]["format"] == {"type": "json_schema",
                                                    "schema": support.REPLY_SCHEMA}
        assert (check["system"], review["system"]) == (support.CHECK_SYSTEM,
                                                       support.REVIEW_SYSTEM)
        assert check["max_tokens"] == support.MAX_TOKENS
        sonnet = (500 * 2.00 + 100 * 10.00) / 1e6
        opus = (500 * 4.00 + 100 * 20.00) / 1e6
        assert report.check.spent_usd == pytest.approx(sonnet)
        assert report.review.spent_usd == pytest.approx(opus)
        row = (await _rows(conn))[claim]
        assert row[0] is False and row[2] is False
        assert row[4] == pytest.approx(sonnet + opus)
    finally:
        await conn.close()


async def test_an_unpriced_support_model_says_where_to_add_its_price(vkb_dsn, tmp_path):
    conn = await connect(vkb_dsn)
    try:
        version = await _fresh(conn, tmp_path)
        await _fact(conn, version, RETENTION, "kept for a year")
        settings = _settings(support_model="vendor/unpriced-model",
                             extract_price_in_per_mtok=2.0, extract_price_out_per_mtok=10.0)
        with pytest.raises(ValueError, match="PRICES_PER_MTOK"):
            await support.run(conn, client=Fake({}), settings=settings, check_max_usd=1.0,
                              review_max_usd=1.0)
    finally:
        await conn.close()


# --- batch mode (BACKLOG 37) -------------------------------------------------------------

class FakeBatchAPI:
    """Anthropic-shaped batches: a result's verdict is looked up by the claim's capability and
    the step (``("check", cap)`` or ``("review", cap)``); a batch ends when ``auto_end`` or
    once ``end()`` is called."""

    def __init__(self, verdicts, *, auto_end=True):
        self.verdicts, self.auto_end = verdicts, auto_end
        self.created: list[tuple[str, list]] = []
        self.ended: set[str] = set()
        self.messages = SimpleNamespace(batches=self)

    def end(self):
        self.ended.update(f"b{n}" for n in range(1, len(self.created) + 1))

    def steps(self):
        return [(step, sorted(_capability_of(r) for r in reqs)) for step, reqs in self.created]

    async def create(self, *, requests):
        step = "check" if requests[0]["params"]["system"] == support.CHECK_SYSTEM else "review"
        self.created.append((step, list(requests)))
        return SimpleNamespace(id=f"b{len(self.created)}")

    async def retrieve(self, batch_id):
        done = self.auto_end or batch_id in self.ended
        return SimpleNamespace(processing_status="ended" if done else "in_progress")

    async def results(self, batch_id):
        step, requests = self.created[int(batch_id[1:]) - 1]

        async def gen():
            for r in requests:
                verdict = self.verdicts[(step, _capability_of(r))]
                text = verdict if isinstance(verdict, str) else json.dumps({"supported": verdict})
                msg = SimpleNamespace(content=[SimpleNamespace(type="text", text=text)],
                                      stop_reason="end_turn",
                                      usage=SimpleNamespace(input_tokens=300, output_tokens=40))
                yield SimpleNamespace(custom_id=r["custom_id"],
                                      result=SimpleNamespace(type="succeeded", message=msg))
        return gen()


def _capability_of(request) -> str:
    return re.search(r"^Capability: (.*)$", request["params"]["messages"][0]["content"],
                     re.M).group(1)


def _batch_settings():
    return VendorkbSettings(_env_file=None, support_backend="anthropic",
                            support_model="claude-haiku-5-5",
                            support_review_model="claude-opus-5-5")


async def _batch_fresh(conn, tmp_path):
    await conn.execute("DROP TABLE IF EXISTS llm_batches, llm_batch_items CASCADE")
    return await _fresh(conn, tmp_path)


async def test_batch_mode_checks_then_reviews_the_flagged_and_waits_for_both(vkb_dsn, tmp_path):
    conn = await connect(vkb_dsn)
    try:
        version = await _batch_fresh(conn, tmp_path)
        good = await _fact(conn, version, RETENTION, "kept for a year")
        kept = await _fact(conn, version, FREQUENCY, "hourly")
        bad = await _fact(conn, version, RESTORE, "restores users")
        api = FakeBatchAPI({("check", "kept for a year"): True, ("check", "hourly"): False,
                            ("check", "restores users"): False, ("review", "hourly"): True,
                            ("review", "restores users"): False})
        report = await support.run(conn, client=api, settings=_batch_settings(),
                                   check_max_usd=1.0, review_max_usd=1.0, mode="batch",
                                   poll_seconds=0)
        assert api.steps() == [("check", ["hourly", "kept for a year", "restores users"]),
                               ("review", ["hourly", "restores users"])]
        rows = await _rows(conn)
        assert rows[good][:1] == (True,) and rows[kept][:3] == (False, rows[kept][1], True)
        assert rows[bad][0] is False and rows[bad][2] is False
        assert rows[good][1] == "claude-haiku-5-5@high/support-v3"
        assert rows[bad][3] == "claude-opus-5-5@low/review-v2"
        assert (report.check.supported, report.check.unsupported) == (1, 2)
        assert (report.review.supported, report.review.unsupported) == (1, 1)
        assert (report.flagged, report.rejected, report.in_flight) == (0, 1, 0)
        # the batch price: half of 300 in / 40 out at Haiku's $0.10 / $0.50 per MTok
        assert report.check_batch.spent_usd == pytest.approx(3 * (300 * 0.10 + 40 * 0.50)
                                                             / 1e6 * 0.5)
        assert report.check_batch.submitted == 3 and report.review_batch.submitted == 2
        await capabilities.build(conn)
        assert await _capability_ids(conn) == {good, kept}  # the rejected one is left out
    finally:
        await conn.close()


async def test_batch_mode_without_waiting_carries_on_across_runs_and_never_asks_twice(
        vkb_dsn, tmp_path):
    conn = await connect(vkb_dsn)
    try:
        version = await _batch_fresh(conn, tmp_path)
        flagged = await _fact(conn, version, RETENTION, "kept for a year")
        api = FakeBatchAPI({("check", "kept for a year"): False,
                            ("review", "kept for a year"): False}, auto_end=False)

        async def once():
            return await support.run(conn, client=api, settings=_batch_settings(),
                                     check_max_usd=1.0, review_max_usd=1.0, mode="batch",
                                     wait=False)

        first = await once()  # submits the check, returns at once
        assert api.steps() == [("check", ["kept for a year"])] and first.in_flight == 1
        await once()  # the check batch is still open: nothing asked again
        assert len(api.created) == 1
        api.end()
        second = await once()  # collects the flag, submits the review
        assert api.steps()[1] == ("review", ["kept for a year"])
        assert (second.flagged, second.in_flight) == (1, 1)
        api.end()
        third = await once()  # collects the review
        assert (third.flagged, third.rejected, third.in_flight) == (0, 1, 0)
        assert (await _rows(conn))[flagged][2] is False
        assert len(api.created) == 2
    finally:
        await conn.close()


async def test_batch_mode_unusable_replies_are_asked_again_and_the_budget_caps_a_run(
        vkb_dsn, tmp_path):
    conn = await connect(vkb_dsn)
    try:
        version = await _batch_fresh(conn, tmp_path)
        await _fact(conn, version, RETENTION, "kept for a year")
        await _fact(conn, version, FREQUENCY, "hourly")
        api = FakeBatchAPI({("check", "kept for a year"): "not json",
                            ("check", "hourly"): True})
        report = await support.run(conn, client=api, settings=_batch_settings(),
                                   check_max_usd=1.0, review_max_usd=1.0, mode="batch",
                                   poll_seconds=0)
        # asked until the attempt cap, then left alone
        assert [s for s, _ in api.steps()] == ["check"] * 3
        assert report.check.invalid == 3 and report.check_batch.failed == 1
        assert report.in_flight == 0

        again = FakeBatchAPI({})
        await support.run(conn, client=again, settings=_batch_settings(), check_max_usd=1.0,
                          review_max_usd=1.0, mode="batch", wait=False)
        assert again.created == []  # the failed claim is held: never asked again
        await _fact(conn, version, RESTORE, "restores users")
        await _fact(conn, version, RESTORE, "restores groups")
        capped = await support.run(conn, client=FakeBatchAPI({}, auto_end=False),
                                   settings=_batch_settings(), check_max_usd=1e-7,
                                   review_max_usd=1.0, mode="batch", wait=False)
        assert capped.check.stopped_by_budget and capped.check.skipped_by_budget == 2
        assert capped.check_batch.submitted == 0
    finally:
        await conn.close()


async def test_batch_mode_needs_the_anthropic_backend(vkb_dsn, tmp_path):
    conn = await connect(vkb_dsn)
    try:
        await _batch_fresh(conn, tmp_path)
        with pytest.raises(ValueError, match="anthropic backend"):
            await support.run(conn, client=None, settings=_settings(), check_max_usd=1.0,
                              review_max_usd=1.0, mode="batch")
    finally:
        await conn.close()


async def test_both_steps_read_the_page_section_of_the_quote(vkb_dsn, tmp_path):
    conn = await connect(vkb_dsn)
    try:
        version = await _fresh(conn, tmp_path)
        await _fact(conn, version, RETENTION, "bare", text="External vault\n\n* vSphere only.")
        fake = Fake({"bare": False})
        await support.run(conn, client=fake, settings=_settings(), check_max_usd=1.0,
                          review_max_usd=1.0)
        assert len(fake.calls) == 2
        for call in fake.calls:
            assert ("<page_section>\nExternal vault\n\n* vSphere only.\n</page_section>"
                    in call["messages"][1]["content"])
    finally:
        await conn.close()


async def test_recheck_asks_only_the_claims_an_earlier_prompt_rejected(vkb_dsn, tmp_path):
    conn = await connect(vkb_dsn)
    try:
        version = await _fresh(conn, tmp_path)
        old = await _fact(conn, version, RETENTION, "rejected before")
        new = await _fact(conn, version, RETENTION, "rejected now")
        kept = await _fact(conn, version, RETENTION, "kept by the review")
        passed = await _fact(conn, version, RETENTION, "passed")
        other = await _fact(conn, version, RESTORE, "out of scope",
                            mapped_version="2-older")
        for claim, ok, review in ((old, False, False), (new, False, False), (kept, False, True),
                                  (passed, True, None), (other, False, False)):
            await _verdict(conn, claim, ok, review)
        await conn.execute("UPDATE claim_support SET reviewer = %s WHERE claim_id = %s",
                           (REVIEWER, new))
        assert await support.reset_rejected(conn) == 1
        assert set(await _rows(conn)) == {new, kept, passed, other}
        assert await support.waiting(conn, version) == 1  # so no build publishes it unchecked

        fake = Fake({"rejected before": True})
        report = await support.run(conn, client=fake, settings=_settings(), check_max_usd=1.0,
                                   review_max_usd=1.0)
        assert (report.check.supported, report.rejected) == (1, 2)
        assert await support.reset_rejected(conn) == 0
    finally:
        await conn.close()
