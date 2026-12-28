"""``vendorkb refresh`` (claims.refresh) against a real Postgres, with fake clients.

Every phrase here is invented for the tests; none comes from vendor documentation."""
import json
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import yaml
from pgvector import Vector

from vendorkb.claims import extract, refresh
from vendorkb.config import VendorkbSettings
from vendorkb.db import connect, init_schema
from vendorkb.taxonomy import load

FIXTURE = Path(__file__).parent.parent / "fixtures" / "taxonomy_v2_small.yaml"
NOW = datetime(2026, 11, 8, 12, 0, tzinfo=UTC)
TEXT = "Okta protection\n\nNightly Okta jobs keep backed up objects such as users for a year."
CLAIM = {"kind": "capability", "capability": "backed up objects", "target": "Okta",
         "target_scope": "users", "support": "supported", "offering": None, "edition": None,
         "availability": "unstated", "default_state": None, "value": None, "unit": None,
         "bound": None, "conditions": None,
         "evidence_quote": "Nightly Okta jobs keep backed up objects such as users"}


@pytest.fixture(autouse=True)
def _test_dsn(_no_dotenv_file, vkb_dsn, monkeypatch):
    """The refresh records its task runs at ``settings.vendorkb_dsn``: point it at the test
    container, never at the default local database."""
    monkeypatch.setenv("VENDORKB_DSN", vkb_dsn)


def _settings(**overrides) -> VendorkbSettings:
    return VendorkbSettings(_env_file=None, **overrides, extract_backend="openai",
                            extract_model="vendorkb-test", extract_price_in_per_mtok=1e-6,
                            extract_price_out_per_mtok=1e-6, map_backend="openai",
                            map_model="anthropic/claude-haiku-5.5")


class FakeExtract:
    """OpenAI-shaped: every chunk yields CLAIM."""

    def __init__(self):
        self.calls: list[dict] = []
        self.chat = SimpleNamespace(completions=self)

    async def create(self, **params):
        self.calls.append(params)
        message = SimpleNamespace(content=json.dumps({"claims": [CLAIM]}), refusal=None)
        return SimpleNamespace(
            choices=[SimpleNamespace(finish_reason="stop", message=message)],
            usage=SimpleNamespace(prompt_tokens=1000, completion_tokens=100, cost=0.0))


class NoCalls:
    """A client or embedder that must not be used (the claim maps through aliases)."""

    def __init__(self):
        self.chat = SimpleNamespace(completions=self)

    async def create(self, **params):
        raise AssertionError("unexpected adjudication")

    async def embed(self, texts, *, input_type="document"):
        raise AssertionError("unexpected embedding")


class Ready:
    def __init__(self, fail: bool = False):
        self.calls = 0
        self.fail = fail

    async def __call__(self):
        self.calls += 1
        if self.fail:
            raise TimeoutError("the extraction endpoint did not answer in time")


async def _fresh(conn) -> None:
    await conn.execute("DROP TABLE IF EXISTS capabilities, raw_claims, rejected_claims, "
                       "extractions, extract_batches, chunks, documents CASCADE")
    await init_schema(conn, embed_dim=8)
    await load.load_taxonomy(conn, FIXTURE)


async def _chunk(conn, *, fetched_at=NOW - timedelta(hours=3), text=TEXT) -> str:
    doc_id, chunk_id = str(uuid.uuid4()), str(uuid.uuid4())
    await conn.execute(
        "INSERT INTO documents (doc_id, vendor, product, source, title, url, content_hash,"
        " fetched_at) VALUES (%s,'examplevendor','P','S','Doc','http://docs/x',%s,%s)",
        (doc_id, doc_id, fetched_at))
    await conn.execute(
        "INSERT INTO chunks (chunk_id, doc_id, section_path, ordinal, text, token_count,"
        " embedding) VALUES (%s,%s,%s,0,%s,20,%s)",
        (chunk_id, doc_id, ["Okta protection"], text, Vector([0.1] * 8)))
    return chunk_id


async def _run(conn, client=None, ready=None, *, settle=60, limit=100, release=None):
    return await refresh.refresh(
        conn, settings=_settings(), extract_client=client or FakeExtract(),
        map_client=NoCalls(), support_client=NoCalls(), embedder=NoCalls(),
        ready=ready or Ready(),
        settle_minutes=settle, extract_limit=limit, map_max_usd=1.0, now=NOW, release=release)


class Release:
    """The refresh's release callback: counts its calls, records how many extractions
    existed when it ran (so a test can see it ran after the extraction)."""

    def __init__(self, conn=None, fail: bool = False):
        self.calls = 0
        self.conn = conn
        self.fail = fail
        self.extractions_seen = None

    async def __call__(self):
        self.calls += 1
        if self.conn is not None:
            self.extractions_seen = await _count(self.conn, "SELECT count(*) FROM extractions")
        if self.fail:
            raise RuntimeError("Vast said no")
        return [42]


async def _count(conn, sql) -> int:
    cur = await conn.execute(sql)
    return (await cur.fetchone())[0]


async def test_nothing_new_contacts_nothing(vkb_dsn):
    conn = await connect(vkb_dsn)
    try:
        await _fresh(conn)
        client, ready = FakeExtract(), Ready()
        report = await _run(conn, client, ready)
        assert (report.new_chunks, report.due) == (0, False)
        assert client.calls == [] and ready.calls == 0
        assert report.extract is None and report.map is None
        assert report.capabilities_rows is None
        await conn.execute("DELETE FROM task_runs")
        await _run(conn)
        assert await _count(conn, "SELECT count(*) FROM task_runs WHERE kind = 'refresh'") == 1
    finally:
        await conn.close()


async def test_new_chunks_skip_superseded_chunks(vkb_dsn):
    """An earlier version of a page, kept for its claims, never triggers a run."""
    conn = await connect(vkb_dsn)
    try:
        await _fresh(conn)
        superseded = await _chunk(conn, fetched_at=NOW - timedelta(minutes=5))
        await conn.execute("UPDATE chunks SET superseded_at = now() WHERE chunk_id = %s",
                           (superseded,))
        assert await refresh.new_chunks(conn) == (0, None)
        client, ready = FakeExtract(), Ready()
        report = await _run(conn, client, ready)
        assert (report.new_chunks, report.due) == (0, False)
        assert client.calls == [] and ready.calls == 0

        await _chunk(conn, fetched_at=NOW - timedelta(hours=3))
        assert await refresh.new_chunks(conn) == (1, NOW - timedelta(hours=3))
    finally:
        await conn.close()


async def test_a_recent_burst_waits_for_the_feed_to_settle(vkb_dsn):
    conn = await connect(vkb_dsn)
    try:
        await _fresh(conn)
        await _chunk(conn, fetched_at=NOW - timedelta(hours=3))
        await _chunk(conn, fetched_at=NOW - timedelta(minutes=10))  # the feed is still busy
        client, ready = FakeExtract(), Ready()
        report = await _run(conn, client, ready, settle=60)
        assert (report.new_chunks, report.due) == (2, False)
        assert "settling" in report.reason
        assert client.calls == [] and ready.calls == 0
    finally:
        await conn.close()


async def test_a_backlog_that_fills_a_run_does_not_wait(vkb_dsn):
    conn = await connect(vkb_dsn)
    try:
        await _fresh(conn)
        for _ in range(3):
            await _chunk(conn, fetched_at=NOW - timedelta(minutes=5))
        client = FakeExtract()
        report = await _run(conn, client, settle=60, limit=2)
        assert report.due and report.extract["chunks"] == 2 and len(client.calls) == 2
    finally:
        await conn.close()


async def test_errored_chunks_never_trigger_a_run(vkb_dsn):
    conn = await connect(vkb_dsn)
    try:
        await _fresh(conn)
        cid = await _chunk(conn)
        await conn.execute(
            "INSERT INTO extractions (extraction_id, chunk_id, extractor_model, prompt_version,"
            " status, error, attempts) VALUES (%s,%s,'vendorkb-test',%s,'errored','length',1)",
            (str(uuid.uuid4()), cid, extract.PROMPT_VERSION))
        client, ready = FakeExtract(), Ready()
        report = await _run(conn, client, ready)
        assert (report.new_chunks, report.due) == (0, False)
        assert client.calls == [] and ready.calls == 0
    finally:
        await conn.close()


async def test_an_endpoint_that_never_answers_fails_before_extracting(vkb_dsn):
    conn = await connect(vkb_dsn)
    try:
        await _fresh(conn)
        await _chunk(conn)
        client = FakeExtract()
        with pytest.raises(TimeoutError):
            await _run(conn, client, Ready(fail=True))
        assert client.calls == []
        assert await _count(conn, "SELECT count(*) FROM extractions") == 0
    finally:
        await conn.close()


async def test_a_due_run_releases_the_endpoint_after_extracting(vkb_dsn):
    conn = await connect(vkb_dsn)
    try:
        await _fresh(conn)
        await _chunk(conn)
        release = Release(conn)
        report = await _run(conn, release=release)
        assert report.extract["done"] == 1
        assert release.calls == 1 and release.extractions_seen == 1  # after the extraction
        assert report.released == [42]
    finally:
        await conn.close()


async def test_an_endpoint_that_never_answers_is_still_released(vkb_dsn):
    conn = await connect(vkb_dsn)
    try:
        await _fresh(conn)
        await _chunk(conn)
        release = Release()
        with pytest.raises(TimeoutError):
            await _run(conn, ready=Ready(fail=True), release=release)
        assert release.calls == 1  # a worker still loading is not left behind
    finally:
        await conn.close()


async def test_a_failed_release_never_fails_the_run(vkb_dsn):
    conn = await connect(vkb_dsn)
    try:
        await _fresh(conn)
        await _chunk(conn)
        release = Release(fail=True)
        report = await _run(conn, release=release)
        assert release.calls == 1 and report.released is None
        assert report.extract["done"] == 1 and not refresh.failed(report)
        assert report.capabilities_rows and report.capabilities_rows > 0
    finally:
        await conn.close()


async def test_a_run_that_extracts_nothing_releases_nothing(vkb_dsn):
    conn = await connect(vkb_dsn)
    try:
        await _fresh(conn)
        release = Release()
        assert not (await _run(conn, release=release)).due
        await _chunk(conn, fetched_at=NOW)  # still settling
        assert not (await _run(conn, release=release)).due
        assert release.calls == 0
    finally:
        await conn.close()


async def test_a_due_run_extracts_maps_and_rebuilds_capabilities(vkb_dsn):
    conn = await connect(vkb_dsn)
    try:
        await _fresh(conn)
        new = await _chunk(conn)
        # an errored chunk rides along with the run that new data triggered
        errored = await _chunk(conn)
        await conn.execute(
            "INSERT INTO extractions (extraction_id, chunk_id, extractor_model, prompt_version,"
            " status, error, attempts) VALUES (%s,%s,'vendorkb-test',%s,'errored','length',1)",
            (str(uuid.uuid4()), errored, extract.PROMPT_VERSION))
        client, ready = FakeExtract(), Ready()
        report = await _run(conn, client, ready)
        assert (report.new_chunks, report.due, ready.calls) == (1, True, 1)
        assert report.extract["done"] == 2 and len(client.calls) == 2
        assert report.map["claims"] == 2 and report.map["dimension_alias"] == 2
        assert report.capabilities_rows and report.capabilities_rows > 0
        version = await load.current_version(conn)
        assert await _count(conn, "SELECT count(*) FROM raw_claims WHERE mapped_version IS"
                                  f" DISTINCT FROM '{version}'") == 0
        assert new and await _count(conn, "SELECT count(*) FROM capabilities") > 0

        again = await _run(conn, client, ready)  # nothing new: the endpoint is left alone
        assert (again.due, ready.calls, len(client.calls)) == (False, 1, 2)
    finally:
        await conn.close()


class LoopingExtract(FakeExtract):
    """Like FakeExtract, but a chunk marked #loop runs to max_tokens (a degenerate loop)."""

    async def create(self, **params):
        reply = await super().create(**params)
        if "#loop" in params["messages"][-1]["content"]:
            reply.choices[0].finish_reason = "length"
        return reply


def _fallback_client(*chunk_ids):
    from tests.integration.test_claims_extract import FakeBatches, FakeClient, _message

    return FakeClient(batches=FakeBatches({
        cid: ("succeeded", _message({"claims": [CLAIM]})) for cid in chunk_ids}))


async def _run_with_fallback(conn, client, fallback, ready=None, release=None, **over):
    return await refresh.refresh(
        conn, settings=_settings(extract_fallback_model="claude-opus-5-5", **over),
        extract_client=client, map_client=NoCalls(), support_client=NoCalls(),
        embedder=NoCalls(), ready=ready or Ready(), settle_minutes=60, extract_limit=100,
        map_max_usd=1.0, now=NOW, fallback_client=fallback, release=release)


async def test_a_looping_chunk_goes_to_the_fallback_model(vkb_dsn, monkeypatch):
    monkeypatch.setattr(refresh, "BATCH_POLL_S", 0)
    conn = await connect(vkb_dsn)
    try:
        await _fresh(conn)
        await _chunk(conn)
        looping = await _chunk(conn, text=TEXT + " #loop")
        fallback = _fallback_client(looping)
        report = await _run_with_fallback(conn, LoopingExtract(), fallback)
        assert report.extract["done"] == 1 and report.extract["errored"] == 1
        assert report.fallback["done"] == 1 and report.unresolved == 0
        assert not refresh.failed(report)  # the loop was rescued: a clean Job
        [requests] = fallback.messages.batches.created
        assert [r["custom_id"] for r in requests] == [looping]
        assert requests[0]["params"]["model"] == "claude-opus-5-5"
        assert requests[0]["params"]["max_tokens"] == 16000
        assert await _count(conn, "SELECT count(*) FROM extractions WHERE status = 'done'"
                                  " AND extractor_model = 'claude-opus-5-5'") == 1
        # priced as Opus, not at the extractor's nominal GPU-host prices
        assert await _count(conn, "SELECT count(*) FROM extract_batches WHERE extractor_model"
                                  " = 'claude-opus-5-5' AND est_cost_usd > 0.001") == 1
        assert report.capabilities_rows and report.capabilities_rows > 0
    finally:
        await conn.close()


async def test_a_looping_backlog_alone_runs_the_fallback_without_waking_the_extractor(
        vkb_dsn, monkeypatch):
    monkeypatch.setattr(refresh, "BATCH_POLL_S", 0)
    conn = await connect(vkb_dsn)
    try:
        await _fresh(conn)
        cid = await _chunk(conn)
        await conn.execute(
            "INSERT INTO extractions (extraction_id, chunk_id, extractor_model, prompt_version,"
            " status, error, attempts) VALUES (%s,%s,'vendorkb-test',%s,'failed','length',3)",
            (str(uuid.uuid4()), cid, extract.PROMPT_VERSION))
        client, ready, release = FakeExtract(), Ready(), Release()
        report = await _run_with_fallback(conn, client, _fallback_client(cid), ready, release)
        assert (report.new_chunks, report.fallback_due, report.due) == (0, 1, True)
        assert client.calls == [] and ready.calls == 0 and report.extract is None
        assert release.calls == 0  # the extractor was never woken
        assert report.fallback["done"] == 1 and report.unresolved == 0

        again = await _run_with_fallback(conn, client, _fallback_client(), ready)
        assert (again.due, again.fallback_due) == (False, 0)
    finally:
        await conn.close()


async def test_a_fallback_capped_by_its_budget_leaves_the_job_failed(vkb_dsn, monkeypatch):
    monkeypatch.setattr(refresh, "BATCH_POLL_S", 0)
    conn = await connect(vkb_dsn)
    try:
        await _fresh(conn)
        looping = await _chunk(conn, text=TEXT + " #loop")
        report = await _run_with_fallback(conn, LoopingExtract(), _fallback_client(looping),
                                          extract_fallback_max_usd=0.0)
        assert report.fallback is None or report.fallback["stopped_by_budget"]
        assert report.unresolved == 1 and refresh.failed(report)
    finally:
        await conn.close()


class SupportVerdicts:
    """OpenAI-shaped support checker: every claim is supported. Taxonomy-map adjudications
    must not reach it (the claims map through aliases)."""

    def __init__(self):
        self.calls: list[dict] = []
        self.chat = SimpleNamespace(completions=self)

    async def create(self, **params):
        assert params["response_format"]["json_schema"]["name"] == "support_verdict"
        self.calls.append(params)
        message = SimpleNamespace(content=json.dumps({"supported": True}), refusal=None)
        return SimpleNamespace(
            choices=[SimpleNamespace(finish_reason="stop", message=message)],
            usage=SimpleNamespace(prompt_tokens=300, completion_tokens=20, cost=0.0002))


async def test_a_due_run_support_checks_the_new_claims_of_topic_dimensions(vkb_dsn, tmp_path):
    conn = await connect(vkb_dsn)
    try:
        await _fresh(conn)
        doc = yaml.safe_load(FIXTURE.read_text(encoding="utf-8"))
        doc["topics"] = [{"id": "everything", "name": "Everything", "triggers": ["everything"],
                          "aspects": [{"id": "all", "name": "All", "query": "All",
                                       "dimensions": [d["id"] for d in doc["dimensions"]]}]}]
        path = tmp_path / "taxonomy.yaml"
        path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
        await load.load_taxonomy(conn, path)
        await _chunk(conn)
        checker = SupportVerdicts()
        report = await refresh.refresh(
            conn, settings=_settings(support_backend="openai"), extract_client=FakeExtract(),
            map_client=NoCalls(), support_client=checker, embedder=NoCalls(), ready=Ready(), settle_minutes=60, extract_limit=100,
            map_max_usd=1.0, support_max_usd=1.0, support_review_max_usd=1.0, now=NOW)
        assert report.map["claims"] == 1 and report.map["llm_calls"] == 0
        assert report.support["check"]["calls"] == 1 and len(checker.calls) == 1
        assert report.support["review"]["claims"] == 0
        assert await _count(conn, "SELECT count(*) FROM claim_support WHERE supported") == 1
        assert report.capabilities_rows == 1
    finally:
        await conn.close()


async def test_a_failed_support_step_still_builds_what_was_mapped(vkb_dsn, tmp_path):
    conn = await connect(vkb_dsn)
    try:
        await _fresh(conn)
        doc = yaml.safe_load(FIXTURE.read_text(encoding="utf-8"))
        doc["topics"] = [{"id": "everything", "name": "Everything", "triggers": ["everything"],
                          "aspects": [{"id": "all", "name": "All", "query": "All",
                                       "dimensions": [d["id"] for d in doc["dimensions"]]}]}]
        path = tmp_path / "taxonomy.yaml"
        path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
        await load.load_taxonomy(conn, path)
        await _chunk(conn)

        class Unknown(SupportVerdicts):
            async def create(self, **params):
                error = RuntimeError("model not found")
                error.status_code = 404  # type: ignore[attr-defined]
                raise error

        report = await refresh.refresh(
            conn, settings=_settings(support_backend="openai"), extract_client=FakeExtract(),
            map_client=NoCalls(), support_client=Unknown(), embedder=NoCalls(), ready=Ready(), settle_minutes=60, extract_limit=100,
            map_max_usd=1.0, support_max_usd=1.0, support_review_max_usd=1.0, now=NOW)
        assert report.support == {"error": "RuntimeError: model not found"}
        assert report.capabilities_rows == 1
    finally:
        await conn.close()


async def test_rejections_stored_before_a_support_failure_are_built(vkb_dsn, tmp_path):
    """A due run whose extraction and mapping change nothing still builds when its reviewer
    rejected a claim before the support step failed."""
    conn = await connect(vkb_dsn)
    try:
        await _fresh(conn)
        doc = yaml.safe_load(FIXTURE.read_text(encoding="utf-8"))
        doc["topics"] = [{"id": "everything", "name": "Everything", "triggers": ["everything"],
                          "aspects": [{"id": "all", "name": "All", "query": "All",
                                       "dimensions": [d["id"] for d in doc["dimensions"]]}]}]
        path = tmp_path / "taxonomy.yaml"
        path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
        await load.load_taxonomy(conn, path)
        await _chunk(conn)
        await _chunk(conn)
        first = await refresh.refresh(
            conn, settings=_settings(support_backend="openai"), extract_client=FakeExtract(),
            map_client=NoCalls(), support_client=SupportVerdicts(), embedder=NoCalls(),
            ready=Ready(), settle_minutes=60, extract_limit=100, map_max_usd=1.0,
            support_max_usd=1.0, support_review_max_usd=0.0, now=NOW)
        assert first.capabilities_rows == 2
        await conn.execute("UPDATE claim_support SET supported = false")  # both flagged
        # a new chunk whose extraction errors: the run is due but extracts and maps nothing
        await _chunk(conn, text="Unrelated text.")

        class Broken(FakeExtract):
            async def create(self, **params):  # an unusable reply: the chunk is errored
                message = SimpleNamespace(content="not json", refusal=None)
                return SimpleNamespace(
                    choices=[SimpleNamespace(finish_reason="stop", message=message)],
                    usage=SimpleNamespace(prompt_tokens=1000, completion_tokens=100, cost=0.0))

        class RejectThenFail(SupportVerdicts):
            async def create(self, **params):
                if self.calls:
                    error = RuntimeError("model not found")
                    error.status_code = 404  # type: ignore[attr-defined]
                    raise error
                self.calls.append(params)
                message = SimpleNamespace(content=json.dumps({"supported": False}),
                                          refusal=None)
                return SimpleNamespace(
                    choices=[SimpleNamespace(finish_reason="stop", message=message)],
                    usage=SimpleNamespace(prompt_tokens=300, completion_tokens=20, cost=0.002))

        # the review rejects the first flagged claim, then the second one hits a 404
        second = await refresh.refresh(
            conn, settings=_settings(support_backend="openai", support_concurrency=1),
            extract_client=Broken(), map_client=NoCalls(), support_client=RejectThenFail(),
            embedder=NoCalls(), ready=Ready(), settle_minutes=60, extract_limit=100,
            map_max_usd=1.0, support_max_usd=1.0, support_review_max_usd=1.0, now=NOW)
        assert second.extract["done"] == 0 and "error" in second.support
        assert await _count(conn, "SELECT count(*) FROM claim_support"
                                  " WHERE NOT review_supported") == 1
        assert second.capabilities_rows == 1  # the rejected claim left capabilities
    finally:
        await conn.close()


async def test_wait_until_ready_polls_until_the_endpoint_answers():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((str(request.url), request.headers["authorization"]))
        return httpx.Response(200 if len(seen) >= 3 else 503)

    await refresh.wait_until_ready("http://serve.test/v1/", "k", timeout_s=60, poll_s=0,
                                   transport=httpx.MockTransport(handler))
    assert seen == [("http://serve.test/v1/models", "Bearer k")] * 3

    with pytest.raises(TimeoutError):
        await refresh.wait_until_ready("http://serve.test/v1", "k", timeout_s=0, poll_s=0,
                                       transport=httpx.MockTransport(
                                           lambda r: httpx.Response(503)))


# --- batch mode (BACKLOG 37) -------------------------------------------------------------

def _batch_settings() -> VendorkbSettings:
    return VendorkbSettings(_env_file=None, extract_backend="openai",
                            extract_model="vendorkb-test", extract_price_in_per_mtok=1e-6,
                            extract_price_out_per_mtok=1e-6, map_backend="anthropic",
                            map_model="claude-haiku-5-5", support_backend="anthropic",
                            support_model="claude-haiku-5-5",
                            support_review_model="claude-opus-5-5")


async def _with_topic(conn, tmp_path) -> None:
    doc = yaml.safe_load(FIXTURE.read_text(encoding="utf-8"))
    doc["topics"] = [{"id": "everything", "name": "Everything", "triggers": ["everything"],
                      "aspects": [{"id": "all", "name": "All", "query": "All",
                                   "dimensions": [d["id"] for d in doc["dimensions"]]}]}]
    path = tmp_path / "taxonomy.yaml"
    path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    await load.load_taxonomy(conn, path)


async def test_batch_mode_publishes_new_facts_only_once_checked_and_reviewed(vkb_dsn, tmp_path):
    from tests.integration.test_claims_support import FakeBatchAPI

    conn = await connect(vkb_dsn)
    try:
        await _fresh(conn)
        await conn.execute("DROP TABLE IF EXISTS llm_batches, llm_batch_items, claim_support"
                           " CASCADE")
        await init_schema(conn, embed_dim=8)
        await _with_topic(conn, tmp_path)
        await _chunk(conn)
        api = FakeBatchAPI({("check", "backed up objects"): False,  # flagged by the checker,
                            ("review", "backed up objects"): True},  # kept by the reviewer
                           auto_end=False)
        ready, extractor = Ready(), FakeExtract()

        async def run(extract_new):
            return await refresh.refresh(
                conn, settings=_batch_settings(), extract_client=extractor, map_client=NoCalls(),
                support_client=api, embedder=NoCalls(), ready=ready, settle_minutes=60,
                extract_limit=100, map_max_usd=1.0, support_max_usd=1.0,
                support_review_max_usd=1.0, batch=True, extract_new=extract_new, now=NOW)

        first = await run(True)  # the weekly run: extract, map (aliases), submit the check
        assert (first.mode, first.due, ready.calls, first.extract["done"]) == ("batch", True, 1, 1)
        assert first.support["check_batch"]["submitted"] == 1
        assert first.capabilities_deferred and first.capabilities_rows is None
        assert await _count(conn, "SELECT count(*) FROM capabilities") == 0

        hourly = await run(False)  # the check is open: due, but no extraction, no wake
        assert (hourly.due, hourly.open_batches, hourly.extract) == (True, 1, None)
        assert ready.calls == 1
        # nothing landed: nothing to build, nothing asked again
        assert hourly.capabilities_rows is None and len(api.created) == 1

        api.end()
        second = await run(False)  # the check lands (flagged): the review is submitted
        assert api.steps()[1] == ("review", ["backed up objects"])
        assert second.capabilities_deferred
        assert await _count(conn, "SELECT count(*) FROM capabilities") == 0

        api.end()
        third = await run(False)  # the review lands (kept): quiescent, the fact is published
        assert not third.capabilities_deferred and third.capabilities_rows == 1
        assert await _count(conn, "SELECT count(*) FROM capabilities") == 1

        idle = await run(False)  # nothing open, nothing new
        assert (idle.due, idle.reason) == (False, "no new chunks")
        assert len(extractor.calls) == 1 and ready.calls == 1
    finally:
        await conn.close()


async def test_the_collect_run_never_extracts_new_chunks(vkb_dsn):
    conn = await connect(vkb_dsn)
    try:
        await _fresh(conn)
        await conn.execute("DROP TABLE IF EXISTS llm_batches, llm_batch_items CASCADE")
        await init_schema(conn, embed_dim=8)
        await _chunk(conn)
        ready = Ready()
        report = await refresh.refresh(
            conn, settings=_batch_settings(), extract_client=FakeExtract(),
            map_client=NoCalls(), support_client=NoCalls(), embedder=NoCalls(), ready=ready,
            settle_minutes=60, extract_limit=100, map_max_usd=1.0, batch=True,
            extract_new=False, now=NOW)
        assert (report.new_chunks, report.due, ready.calls) == (1, False, 0)
        assert report.reason == "extraction is left to the extracting run"
    finally:
        await conn.close()


def _claude(**over) -> VendorkbSettings:
    """The extractor on the Anthropic API: the refresh's default in the chart."""
    return VendorkbSettings(_env_file=None, extract_backend="anthropic",
                            extract_model="claude-haiku-5-5", extract_effort="high",
                            extract_max_tokens=16000, map_backend="openai",
                            map_model="anthropic/claude-haiku-5.5", **over)


async def _run_claude(conn, client, *, extract_new=True, fallback=None, **over):
    return await refresh.refresh(
        conn, settings=_claude(**over), extract_client=client, map_client=NoCalls(),
        support_client=NoCalls(), embedder=NoCalls(), ready=Ready(), settle_minutes=60,
        extract_limit=100, map_max_usd=1.0, now=NOW, extract_new=extract_new,
        fallback_client=fallback)


async def test_the_anthropic_backend_extracts_in_message_batches(vkb_dsn, monkeypatch):
    monkeypatch.setattr(refresh, "BATCH_POLL_S", 0)
    conn = await connect(vkb_dsn)
    try:
        await _fresh(conn)
        ids = [await _chunk(conn), await _chunk(conn)]
        client = _fallback_client(*ids)
        report = await _run_claude(conn, client, extract_run_max_usd=1.0)
        assert report.extract["done"] == 2 and not refresh.failed(report)
        [requests] = client.messages.batches.created  # one batch, no direct call
        assert {r["custom_id"] for r in requests} == set(ids)
        params = requests[0]["params"]
        assert params["system"][0]["text"] == extract.SYSTEM_PROMPTS["claims-v3.2"]
        assert params["output_config"]["effort"] == "high" and params["max_tokens"] == 16000
        assert await _count(conn, "SELECT count(*) FROM raw_claims"
                                  " WHERE prompt_version = 'claims-v3.2'") == 2
        assert report.capabilities_rows and report.capabilities_rows > 0
    finally:
        await conn.close()


async def test_a_run_cap_holds_new_spend_on_the_anthropic_backend(vkb_dsn, monkeypatch):
    monkeypatch.setattr(refresh, "BATCH_POLL_S", 0)
    conn = await connect(vkb_dsn)
    try:
        await _fresh(conn)
        client = _fallback_client(await _chunk(conn))
        # earlier spend does not count against the run's own cap ...
        await conn.execute("INSERT INTO extract_batches (batch_id, extractor_model,"
                           " prompt_version, chunk_ids, est_cost_usd, status)"
                           " VALUES ('sync-old','m','p','{}',5,'processed')")
        refused = await _run_claude(conn, client, extract_run_max_usd=1e-6)
        assert refused.extract["stopped_by_budget"] and client.messages.batches.created == []
        # ... but it does against the overall budget
        over = await _run_claude(conn, client, extract_run_max_usd=1.0, extract_budget_usd=5.0)
        assert over.extract["stopped_by_budget"] and client.messages.batches.created == []
        assert (await _run_claude(conn, client, extract_run_max_usd=1.0)).extract["done"] == 1
    finally:
        await conn.close()


async def test_the_collect_run_stores_a_batch_a_stopped_run_left_open(vkb_dsn, monkeypatch):
    monkeypatch.setattr(refresh, "BATCH_POLL_S", 0)
    conn = await connect(vkb_dsn)
    try:
        await _fresh(conn)
        client = _fallback_client(await _chunk(conn))

        async def killed():
            raise RuntimeError("the Job reached its deadline")
        client.messages.batches.on_retrieve = killed
        with pytest.raises(RuntimeError, match="deadline"):
            await _run_claude(conn, client)
        assert await _count(conn, "SELECT count(*) FROM extractions") == 0

        client.messages.batches.on_retrieve = None
        report = await _run_claude(conn, client, extract_new=False)
        assert report.due and report.open_extract_batches == 1
        assert report.extract["resumed_batches"] == 1 and report.extract["done"] == 1
        assert len(client.messages.batches.created) == 1  # paid for once
        assert report.capabilities_rows and report.capabilities_rows > 0
        assert not (await _run_claude(conn, client, extract_new=False)).due
    finally:
        await conn.close()


async def test_a_reply_cut_off_at_max_tokens_goes_to_the_fallback(vkb_dsn, monkeypatch):
    from tests.integration.test_claims_extract import FakeBatches, FakeClient, _message

    monkeypatch.setattr(refresh, "BATCH_POLL_S", 0)
    conn = await connect(vkb_dsn)
    try:
        await _fresh(conn)
        cid = await _chunk(conn)
        client = FakeClient(batches=FakeBatches({
            cid: ("succeeded", _message({"claims": []}, stop_reason="max_tokens"))}))
        fallback = _fallback_client(cid)
        fallback.messages.batches.created.append([])  # its batch is batch_2: ids are unique
        report = await _run_claude(conn, client, fallback=fallback,
                                   extract_fallback_model="claude-opus-5-5")
        assert report.extract["errored"] == 1 and report.fallback["done"] == 1
        assert report.unresolved == 0 and not refresh.failed(report)
    finally:
        await conn.close()
