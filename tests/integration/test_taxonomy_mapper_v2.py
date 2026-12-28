"""``taxonomy map`` (v2, with LLM adjudication) against a real Postgres, with a fake client and
embedder. The fixture taxonomy is extended here with a few synthetic entries.

Every phrase here is invented for the tests; none comes from vendor documentation."""
import hashlib
import json
import math
import uuid
from pathlib import Path
from types import SimpleNamespace

import httpx
import openai
import pytest
import yaml
from pgvector import Vector

from vendorkb import task_runs
from vendorkb.config import VendorkbSettings
from vendorkb.db import connect, init_schema
from vendorkb.taxonomy import llm, load, mapper

FIXTURE = Path(__file__).parent.parent / "fixtures" / "taxonomy_v2_small.yaml"
DIM = 32


def _axis(i: int, wobble: float = 0.0, j: int | None = None) -> list[float]:
    v = [0.0] * DIM
    v[i] = 1.0
    if j is not None:
        v[j] = wobble
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v]


def _hashed(text: str) -> list[float]:
    """A deterministic pseudo-random unit vector: unrelated strings are near-orthogonal."""
    raw = hashlib.sha256(text.encode()).digest()
    v = [(b - 127.5) for b in raw[:DIM]]
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v]


VECTORS = {
    "okta": _axis(0),
    "okta workforce": _axis(0, 0.05, 10),
    "skip automations during restore": _axis(1),
    "hold off workflows during restore": _axis(1, 0.05, 11),
    "longest retention": _axis(2),
    "keep copies for ages": _axis(2, 0.05, 12),
}


class FakeEmbedder:
    def __init__(self, table: dict[str, list[float]] | None = None):
        self.table = VECTORS if table is None else table
        self.calls: list[tuple[list[str], str]] = []

    async def embed(self, texts, *, input_type="document"):
        self.calls.append((list(texts), input_type))
        return [self.table.get(t, _hashed(t)) for t in texts]


def _phrase(user: str) -> str:
    return user.split("Phrase: ", 1)[1].split("\n", 1)[0]


def _kind(user: str) -> str:
    return user.split("Kind: ", 1)[1].split("\n", 1)[0]


def _candidates(user: str) -> list[str]:
    """The candidate ids, in their numbered order (1..k)."""
    block = user.split("Candidates (number. id | name | details):\n", 1)[1]
    lines = block.split("\n\n", 1)[0].splitlines()
    for n, line in enumerate(lines, 1):
        assert line.startswith(f"{n}. ")
    return [line.split(". ", 1)[1].split(" | ", 1)[0] for line in lines]


def _number(choice, candidates: list[str]) -> int:
    """A reply's choice: an id becomes its number, "none" 0; an int is sent as it is."""
    if isinstance(choice, int):
        return choice
    return 0 if choice == "none" else candidates.index(choice) + 1


def _chat(payload, *, cost):
    message = SimpleNamespace(content=json.dumps(payload), refusal=None)
    usage = SimpleNamespace(prompt_tokens=400, completion_tokens=20, cost=cost)
    return SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=message)],
                           usage=usage)


def _pick(wanted: str):
    """Choose ``wanted`` when it is a candidate, else none."""
    return lambda candidates: wanted if wanted in candidates else "none"


REPLIES = {
    "okta workforce": _pick("okta"),
    "hold off workflows during restore": _pick("recovery.automation_bypass"),
    "keep copies for ages": _pick("retention.maximum_period"),
    "the dashboard thing": lambda candidates: "none",
    "mystery platform": lambda candidates: "none",
    "made up answer": lambda candidates: 99,  # out of range
    "negative answer": lambda candidates: -1,
}


class FakeCompletions:
    def __init__(self, replies, cost):
        self.replies = replies
        self.cost = cost
        self.calls: list[dict] = []

    async def create(self, **params):
        self.calls.append(params)
        user = params["messages"][-1]["content"]
        choose = self.replies.get(_phrase(user))
        if choose is None:
            raise AssertionError(f"unexpected adjudication: {_phrase(user)!r}")
        candidates = _candidates(user)
        return _chat({"choice": _number(choose(candidates), candidates)}, cost=self.cost)


class FakeOpenAI:
    def __init__(self, replies=None, cost=0.0005):
        self.chat = SimpleNamespace(completions=FakeCompletions(
            REPLIES if replies is None else replies, cost))

    @property
    def calls(self) -> list[dict]:
        return self.chat.completions.calls


def _settings(**kw) -> VendorkbSettings:
    return VendorkbSettings(_env_file=None, **{"map_backend": "openai",
                                               "map_model": "anthropic/claude-haiku-5.5"} | kw)


def _extended(tmp_path) -> Path:
    """The fixture plus FSx (with variants), Azure and Azure SQL, and a second offering of
    examplevendor that also has a Premium edition (edition id ``premium`` in both offerings;
    the alias "premium plus" only in the second)."""
    doc = yaml.safe_load(FIXTURE.read_text())
    doc["targets"] += [
        {"id": "aws.fsx", "name": "Amazon FSx", "class": "cloud", "aliases": ["FSx"],
         "variants": [{"id": "lustre", "name": "FSx for Lustre", "aliases": []},
                      {"id": "windows", "name": "FSx for Windows File Server",
                       "aliases": []}]},
        {"id": "azure", "name": "Microsoft Azure", "class": "cloud", "aliases": ["Azure"]},
        {"id": "azure.sql", "name": "Azure SQL Database", "class": "cloud.database",
         "aliases": []},
    ]
    doc["offerings"].append({
        "vendor": "examplevendor", "id": "examplevendor.onprem", "name": "Example On-Prem",
        "aliases": [], "editions": [{"id": "premium", "name": "Premium",
                                     "aliases": ["premium edition", "premium plus"]}]})
    out = tmp_path / "taxonomy.yaml"
    out.write_text(yaml.safe_dump(doc, sort_keys=False))
    return out


async def _fresh(conn, tmp_path) -> None:
    await conn.execute("DROP TABLE IF EXISTS embedding_cache, map_decisions, raw_claims, rejected_claims,"
                       " extractions, "
                       "extract_batches, chunks, documents CASCADE")
    await init_schema(conn, embed_dim=8)
    await load.load_taxonomy(conn, _extended(tmp_path))


async def _claim(conn, capability="some capability", target=None, *, vendor="examplevendor",
                 target_scope=None, offering=None, edition=None,
                 prompt_version="claims-v3.1") -> uuid.UUID:
    doc_id, chunk_id, ext_id, claim_id = (uuid.uuid4() for _ in range(4))
    await conn.execute(
        "INSERT INTO documents (doc_id, vendor, product, source, title, url, content_hash,"
        " fetched_at) VALUES (%s,%s,'P','S','Doc','http://docs/x',%s, now())",
        (doc_id, vendor, str(doc_id)))
    await conn.execute(
        "INSERT INTO chunks (chunk_id, doc_id, section_path, ordinal, text, token_count,"
        " embedding) VALUES (%s,%s,%s,0,'synthetic text',10,%s)",
        (chunk_id, doc_id, ["A"], Vector([0.1] * 8)))
    await conn.execute(
        "INSERT INTO extractions (extraction_id, chunk_id, extractor_model, prompt_version,"
        " status) VALUES (%s,%s,'m',%s,'done')", (ext_id, chunk_id, prompt_version))
    await conn.execute(
        "INSERT INTO raw_claims (claim_id, extraction_id, chunk_id, vendor, product,"
        " capability_raw, target_raw, target_scope, offering, edition, support,"
        " evidence_quote, gate, extractor_model, prompt_version) VALUES"
        " (%s,%s,%s,%s,'P',%s,%s,%s,%s,%s,'supported','synthetic quote','exact','m',%s)",
        (claim_id, ext_id, chunk_id, vendor, capability, target, target_scope, offering,
         edition, prompt_version))
    return claim_id


COLUMNS = ("dimension_id", "dimension_method", "class_id", "target_id", "target_method",
           "variant_id", "object_type_id", "offering_id", "edition_id", "mapped_version")


async def _mapping(conn, claim_id) -> dict:
    cur = await conn.execute(f"SELECT {', '.join(COLUMNS)} FROM raw_claims WHERE claim_id=%s",
                             (claim_id,))
    return dict(zip(COLUMNS, await cur.fetchone()))


async def _run(conn, client=None, embedder=None, max_usd=1.0, remap=False, vendor=None,
               seed=False, reask=frozenset(), **settings):
    return await mapper.map_claims(conn, embedder=embedder or FakeEmbedder(),
                                   client=client or FakeOpenAI(),
                                   settings=_settings(**settings), max_usd=max_usd, remap=remap,
                                   vendor=vendor, seed=seed, reask=reask)


async def test_alias_hits_make_no_llm_call(vkb_dsn, tmp_path):
    conn = await connect(vkb_dsn)
    try:
        await _fresh(conn, tmp_path)
        cid = await _claim(conn, "Backed  up objects", "Okta", target_scope="users",
                           offering="ECS", edition="premium edition")
        dim_only = await _claim(conn, "longest retention")  # no target: product-wide
        client, embedder = FakeOpenAI(), FakeEmbedder()
        report = await _run(conn, client, embedder)
        assert client.calls == [] and embedder.calls == []  # nothing to adjudicate
        version = await load.current_version(conn)
        assert await _mapping(conn, cid) == {
            "dimension_id": "coverage.backup", "dimension_method": "alias",
            "class_id": "saas.identity", "target_id": "okta", "target_method": "alias",
            "variant_id": None, "object_type_id": "user",
            "offering_id": "examplevendor.cloud_suite", "edition_id": "premium",
            "mapped_version": version}
        m = await _mapping(conn, dim_only)
        assert (m["dimension_id"], m["target_id"], m["target_method"], m["class_id"]) == (
            "retention.maximum_period", None, None, None)
        assert (report.claims, report.dimension_alias, report.target_alias,
                report.target_none, report.object_type, report.llm_calls) == (2, 2, 1, 1, 1, 0)
        assert report.spent_usd == 0.0 and report.taxonomy_version == version
    finally:
        await conn.close()


async def test_llm_choice_and_none(vkb_dsn, tmp_path):
    conn = await connect(vkb_dsn)
    try:
        await _fresh(conn, tmp_path)
        chosen = await _claim(conn, "keep copies for ages", "Okta Workforce")
        none = await _claim(conn, "the dashboard thing", "Okta")
        client = FakeOpenAI()
        report = await _run(conn, client)
        m = await _mapping(conn, chosen)
        assert (m["target_id"], m["target_method"], m["class_id"]) == (
            "okta", "llm", "saas.identity")
        assert (m["dimension_id"], m["dimension_method"]) == ("retention.maximum_period", "llm")
        m = await _mapping(conn, none)
        assert (m["dimension_id"], m["dimension_method"]) == (None, "unmapped")
        assert (m["target_id"], m["target_method"]) == ("okta", "alias")
        assert (report.target_llm, report.dimension_llm, report.dimension_unmapped) == (1, 1, 1)
        assert (report.llm_calls, report.llm_none, report.llm_invalid) == (3, 1, 0)
        assert abs(report.spent_usd - 0.0015) < 1e-9  # the reported costs, summed

        req = next(c for c in client.calls
                   if _phrase(c["messages"][-1]["content"]) == "okta workforce")
        assert req["model"] == "anthropic/claude-haiku-5.5"
        assert req["response_format"]["json_schema"]["strict"] is True
        schema = req["response_format"]["json_schema"]["schema"]
        assert schema["required"] == ["choice"] and schema["additionalProperties"] is False
        user = req["messages"][-1]["content"]
        candidates = _candidates(user)
        assert len(candidates) == 5 and candidates[0] == "okta"  # nearest first
        assert schema == mapper.REPLY_SCHEMA == {
            "type": "object", "properties": {"choice": {"type": "integer"}},
            "required": ["choice"], "additionalProperties": False}
        assert _kind(user) == "target"
        # the claim's capability, target, target scope, vendor and evidence quote are the context
        assert "Claims (capability | target | target scope | vendor | evidence quote):" in user
        assert ("keep copies for ages | Okta Workforce | - | examplevendor | synthetic quote"
                in user)
    finally:
        await conn.close()


async def test_map_reports_progress(vkb_dsn, tmp_path):
    conn = await connect(vkb_dsn)
    try:
        await _fresh(conn, tmp_path)
        await _claim(conn, "keep copies for ages", "Okta Workforce")
        await _claim(conn, "the dashboard thing", "Okta")
        with task_runs.recording() as rec:
            report = await _run(conn, FakeOpenAI())
        assert rec.calls
        done, total, spent = rec.calls[-1]
        assert total == report.claims == 2
        assert done == report.claims - report.claims_to_retry == 2
        assert any(0 < d < total for d, _, _ in rec.calls)  # progress while it works
        assert all(d <= total for d, t, _ in rec.calls if t is not None)
        assert spent == pytest.approx(report.spent_usd) and spent > 0
    finally:
        await conn.close()

async def test_target_scope_resolution(vkb_dsn, tmp_path):
    conn = await connect(vkb_dsn)
    try:
        await _fresh(conn, tmp_path)
        lustre = await _claim(conn, "longest retention", "Amazon FSx",
                              target_scope="FSx for Lustre")
        oracle = await _claim(conn, "longest retention", "RDS", target_scope="RDS for Oracle")
        oracle_from_aws = await _claim(conn, "longest retention", "AWS",
                                       target_scope="RDS for Oracle")
        users = await _claim(conn, "longest retention", "Okta", target_scope="Users")
        sign_on = await _claim(conn, "longest retention", "Okta",
                               target_scope="sign-on policies")
        no_target = await _claim(conn, "longest retention", None,
                                 target_scope="RDS for Oracle")
        unrelated = await _claim(conn, "longest retention", "AWS",
                                 target_scope="Azure SQL Database")
        same = await _claim(conn, "longest retention", "Salesforce", target_scope="SFDC")
        # a target text that did not map: the scope is not taken as the target
        unmapped_target = await _claim(conn, "longest retention", "Mystery Platform",
                                       target_scope="RDS for Oracle")
        report = await _run(conn)

        def picked(m):
            return m["target_id"], m["class_id"], m["variant_id"], m["object_type_id"]

        assert picked(await _mapping(conn, lustre)) == ("aws.fsx", "cloud", "lustre", None)
        assert picked(await _mapping(conn, oracle)) == (
            "aws.rds.oracle", "cloud.database", None, None)
        assert picked(await _mapping(conn, oracle_from_aws)) == (
            "aws.rds.oracle", "cloud.database", None, None)
        assert picked(await _mapping(conn, users)) == ("okta", "saas.identity", None, "user")
        assert picked(await _mapping(conn, sign_on)) == (
            "okta", "saas.identity", None, "access_policy")
        m = await _mapping(conn, no_target)
        assert picked(m) == ("aws.rds.oracle", "cloud.database", None, None)
        assert m["target_method"] == "alias"
        # Review Focus 5: an unrelated target named in the scope is never taken as a child
        assert picked(await _mapping(conn, unrelated)) == ("aws", "cloud", None, None)
        # the target itself again is not a child of itself
        assert picked(await _mapping(conn, same)) == ("salesforce", "saas.crm", None, None)
        m = await _mapping(conn, unmapped_target)
        assert picked(m) == (None, None, None, None) and m["target_method"] == "unmapped"
        assert (report.child_target, report.scope_target, report.variant,
                report.object_type, report.scope_unmapped) == (2, 1, 1, 2, 3)
    finally:
        await conn.close()


async def test_dimension_candidates_only_from_applicable_dimensions(vkb_dsn, tmp_path):
    conn = await connect(vkb_dsn)
    try:
        await _fresh(conn, tmp_path)
        phrase = "hold off workflows during restore"
        identity = await _claim(conn, phrase, "Okta")
        identity_again = await _claim(conn, phrase, "Entra")  # same class: cached
        crm = await _claim(conn, phrase, "Salesforce")
        cloud = await _claim(conn, phrase, "AWS")
        client = FakeOpenAI()
        report = await _run(conn, client)
        by_class = {}
        for c in client.calls:
            user = c["messages"][-1]["content"]
            assert _kind(user) == "dimension"
            by_class[user.split("Workload class: ", 1)[1].split("\n", 1)[0]] = _candidates(user)
        assert len(client.calls) == 3  # one per distinct candidate set
        # one fixed reply schema whatever the candidates (the API compiles one grammar)
        schemas = [c["response_format"]["json_schema"]["schema"] for c in client.calls]
        assert all(sc == schemas[0] for sc in schemas)
        assert len({tuple(v) for v in by_class.values()}) == 3
        assert by_class["saas.crm"][0] == "recovery.automation_bypass"
        assert "recovery.automation_bypass" not in by_class["saas.identity"]
        assert "recovery.automation_bypass" not in by_class["cloud"]
        assert "schedule.backup_frequency" not in by_class["cloud"]  # applies to saas only
        assert (await _mapping(conn, crm))["dimension_id"] == "recovery.automation_bypass"
        for cid in (identity, identity_again, cloud):
            assert (await _mapping(conn, cid))["dimension_method"] == "unmapped"
        assert report.adjudications == 3
    finally:
        await conn.close()


async def test_null_target_draws_from_every_dimension(vkb_dsn, tmp_path):
    conn = await connect(vkb_dsn)
    try:
        await _fresh(conn, tmp_path)
        cid = await _claim(conn, "hold off workflows during restore")
        client = FakeOpenAI()
        await _run(conn, client)
        user = client.calls[0]["messages"][-1]["content"]
        assert "Workload class: (none)" in user
        assert _candidates(user)[0] == "recovery.automation_bypass"
        assert (await _mapping(conn, cid))["dimension_id"] == "recovery.automation_bypass"
    finally:
        await conn.close()


async def test_coverage_needs_an_object_type(vkb_dsn, tmp_path):
    conn = await connect(vkb_dsn)
    try:
        await _fresh(conn, tmp_path)
        bare = await _claim(conn, "backed up objects", "Okta")
        with_type = await _claim(conn, "backed up objects", "Okta", target_scope="groups")
        report = await _run(conn)
        m = await _mapping(conn, bare)
        assert (m["dimension_id"], m["object_type_id"]) == ("coverage.backup", None)  # kept
        assert (await _mapping(conn, with_type))["object_type_id"] == "group"
        assert report.coverage_without_object_type == 1
    finally:
        await conn.close()


async def test_offering_and_edition_per_vendor(vkb_dsn, tmp_path):
    conn = await connect(vkb_dsn)
    try:
        await _fresh(conn, tmp_path)
        both = await _claim(conn, "longest retention", offering="the SaaS  offering",
                            edition="Premium edition")
        unique_edition = await _claim(conn, "longest retention", edition="standard edition")
        ambiguous = await _claim(conn, "longest retention", edition="premium")
        other_case = await _claim(conn, "longest retention", vendor="ExampleVendor",
                                  offering="ECS", edition="standard")
        unknown = await _claim(conn, "longest retention", offering="mystery cloud",
                               edition="gold")
        onprem = await _claim(conn, "longest retention", offering="Example On-Prem",
                              edition="premium")
        # an offering text that did not map: no vendor-wide edition search
        unmapped_offering = await _claim(conn, "longest retention", offering="mystery cloud",
                                         edition="standard edition")
        # edition id "premium" is in both offerings, the alias in one: unique by (offering,
        # edition), never ambiguous by edition id
        shared_id = await _claim(conn, "longest retention", edition="premium plus")
        report = await _run(conn)

        async def pair(cid):
            m = await _mapping(conn, cid)
            return m["offering_id"], m["edition_id"]

        assert await pair(both) == ("examplevendor.cloud_suite", "premium")
        assert await pair(unique_edition) == ("examplevendor.cloud_suite", "standard")
        assert await pair(ambiguous) == (None, None)
        assert await pair(other_case) == (None, None)  # vendor text matches exactly
        assert await pair(unknown) == (None, None)
        assert await pair(onprem) == ("examplevendor.onprem", "premium")
        assert await pair(unmapped_offering) == (None, None)
        assert await pair(shared_id) == ("examplevendor.onprem", "premium")
        assert (report.offering_mapped, report.offering_unmapped, report.offering_none,
                report.offering_from_edition) == (2, 3, 3, 2)
        assert (report.edition_mapped, report.edition_unmapped) == (4, 4)
    finally:
        await conn.close()


async def test_budget_stop_leaves_claims_unmapped(vkb_dsn, tmp_path):
    conn = await connect(vkb_dsn)
    try:
        await _fresh(conn, tmp_path)
        first = await _claim(conn, "keep copies for ages", "Okta")
        second = await _claim(conn, "the dashboard thing", "Okta Workforce")
        aliased = await _claim(conn, "longest retention", "Okta")
        client = FakeOpenAI(cost=0.0005)
        # one call fits (its estimate is ~0.0006), the next would pass the cap
        report = await _run(conn, client, max_usd=0.0009, extract_concurrency=1)
        assert len(client.calls) == 1 and report.stopped_by_budget
        assert report.skipped_by_budget == 2 and report.llm_calls == 1
        assert report.claims_skipped_by_budget == 2
        maps = [await _mapping(conn, c) for c in (first, second)]
        assert sum(m["dimension_method"] == "unmapped" or m["target_method"] == "unmapped"
                   for m in maps) == 2
        assert all(m["mapped_version"] is None for m in maps)  # left for the next run
        assert report.claims_to_retry == 2
        version = await load.current_version(conn)
        assert (await _mapping(conn, aliased))["mapped_version"] == version
        assert (await _mapping(conn, aliased))["dimension_id"] == "retention.maximum_period"

        nothing = FakeOpenAI()
        report = await _run(conn, nothing, max_usd=0.0)
        # the target decision paid in the first run is reused; both dimension calls are skipped
        assert nothing.calls == [] and report.skipped_by_budget == 2
        assert report.decisions_reused == 1
        assert (report.claims, report.claims_already_mapped) == (2, 1)
        assert (await _mapping(conn, first))["dimension_method"] == "unmapped"

        report = await _run(conn)  # budget enough now: the two left over get mapped
        assert (report.claims, report.claims_to_retry, report.stopped_by_budget) == (2, 0, False)
        maps = [await _mapping(conn, c) for c in (first, second)]
        assert all(m["mapped_version"] == version for m in maps)
        assert (await _mapping(conn, first))["dimension_id"] == "retention.maximum_period"
    finally:
        await conn.close()


async def test_invalid_reply_is_unmapped_and_counted(vkb_dsn, tmp_path):
    conn = await connect(vkb_dsn)
    try:
        await _fresh(conn, tmp_path)
        cid = await _claim(conn, "made up answer", "Okta")
        negative = await _claim(conn, "negative answer", "Okta")
        report = await _run(conn)
        assert (await _mapping(conn, cid))["dimension_method"] == "unmapped"
        assert (await _mapping(conn, negative))["dimension_method"] == "unmapped"
        assert report.llm_invalid == 2 and report.llm_calls == 2
        # no decision was made: both are retried by the next run
        assert (await _mapping(conn, cid))["mapped_version"] is None
        assert (await _mapping(conn, negative))["mapped_version"] is None
        assert report.claims_to_retry == 2
        assert any("made up answer" in e and "99" in e for e in report.errors)
    finally:
        await conn.close()


async def test_bad_request_writes_nothing(vkb_dsn, tmp_path):
    conn = await connect(vkb_dsn)
    try:
        await _fresh(conn, tmp_path)
        cid = await _claim(conn, "keep copies for ages", "Okta")

        class Broken:
            async def create(self, **params):
                raise openai.BadRequestError(
                    "bad model", response=httpx.Response(
                        400, request=httpx.Request("POST", "http://x")), body=None)

        client = SimpleNamespace(chat=SimpleNamespace(completions=Broken()))
        with pytest.raises(openai.BadRequestError):
            await _run(conn, client)
        assert (await _mapping(conn, cid))["mapped_version"] is None
    finally:
        await conn.close()


async def test_claims_mapped_at_this_version_are_left_alone(vkb_dsn, tmp_path):
    conn = await connect(vkb_dsn)
    try:
        await _fresh(conn, tmp_path)
        old = await _claim(conn, "keep copies for ages", "Okta")
        await _run(conn)
        version = await load.current_version(conn)
        # stands in for an earlier adjudicator's decision, which a later run must keep
        await conn.execute("UPDATE raw_claims SET dimension_id='recovery.automation_bypass'"
                           " WHERE claim_id=%s", (old,))
        stale = await _claim(conn, "longest retention", "Okta")
        await conn.execute("UPDATE raw_claims SET mapped_version='2-stale000'"
                           " WHERE claim_id=%s", (stale,))
        new = await _claim(conn, "the dashboard thing", "Okta")
        client = FakeOpenAI()
        report = await _run(conn, client)
        assert (report.claims, report.claims_already_mapped) == (2, 1)
        assert [_phrase(c["messages"][-1]["content"]) for c in client.calls] == [
            "the dashboard thing"]
        assert (await _mapping(conn, old))["dimension_id"] == "recovery.automation_bypass"
        assert (await _mapping(conn, stale))["mapped_version"] == version
        assert (await _mapping(conn, new))["mapped_version"] == version
    finally:
        await conn.close()


async def test_vendor_maps_only_that_vendors_claims(vkb_dsn, tmp_path):
    conn = await connect(vkb_dsn)
    try:
        await _fresh(conn, tmp_path)
        mine = await _claim(conn, "longest retention", "Okta")
        theirs = await _claim(conn, "longest retention", "Okta", vendor="othervendor")
        report = await _run(conn, vendor="examplevendor")
        assert (report.claims, report.claims_already_mapped) == (1, 0)
        assert (await _mapping(conn, mine))["mapped_version"] is not None
        assert (await _mapping(conn, theirs))["mapped_version"] is None
        report = await _run(conn, vendor="othervendor")
        assert (report.claims, report.claims_already_mapped) == (1, 0)
        assert (await _mapping(conn, theirs))["mapped_version"] is not None
    finally:
        await conn.close()


async def test_remap_maps_every_claim(vkb_dsn, tmp_path):
    conn = await connect(vkb_dsn)
    try:
        await _fresh(conn, tmp_path)
        old = await _claim(conn, "keep copies for ages", "Okta")
        await _run(conn)
        await conn.execute("UPDATE raw_claims SET dimension_id='recovery.automation_bypass'"
                           " WHERE claim_id=%s", (old,))
        new = await _claim(conn, "the dashboard thing", "Okta")
        client = FakeOpenAI()
        report = await _run(conn, client, remap=True)
        assert (report.claims, report.claims_already_mapped) == (2, 0)
        # the old claim's adjudication is answered from map_decisions; only the new one is paid
        assert len(client.calls) == 1 and report.decisions_reused == 1
        assert (await _mapping(conn, old))["dimension_id"] == "retention.maximum_period"
        assert (await _mapping(conn, new))["mapped_version"] is not None
    finally:
        await conn.close()


async def test_context_quote_is_collapsed_and_capped(vkb_dsn, tmp_path):
    conn = await connect(vkb_dsn)
    try:
        await _fresh(conn, tmp_path)
        cid = await _claim(conn, "keep copies for ages", "Okta")
        await conn.execute("UPDATE raw_claims SET evidence_quote=%s WHERE claim_id=%s",
                           ("Copies  are\nkept " + "x" * 500, cid))
        client = FakeOpenAI()
        await _run(conn, client)
        [user] = [c["messages"][-1]["content"] for c in client.calls]
        line = next(x for x in user.splitlines() if x.startswith("- keep copies for ages"))
        quote = line.rsplit(" | ", 1)[1]
        assert quote.startswith("Copies are kept xxx") and len(quote) == mapper.QUOTE_CHARS
    finally:
        await conn.close()


async def test_decisions_are_reused_by_later_runs(vkb_dsn, tmp_path):
    conn = await connect(vkb_dsn)
    try:
        await _fresh(conn, tmp_path)
        await conn.execute("TRUNCATE map_decisions")
        first = await _claim(conn, "keep copies for ages", "Okta Workforce")
        client = FakeOpenAI()
        report = await _run(conn, client)
        assert (len(client.calls), report.decisions_reused) == (2, 0)  # target + dimension
        cur = await conn.execute("SELECT kind, phrase, choice, source FROM map_decisions"
                                 " ORDER BY kind")
        assert await cur.fetchall() == [
            ("dimension", "keep copies for ages", "retention.maximum_period", "llm"),
            ("target", "okta workforce", "okta", "llm")]
        # the same phrases again, in a new claim and in a full re-map: no call is paid
        again = await _claim(conn, "keep copies for ages", "Okta Workforce")
        client = FakeOpenAI()
        report = await _run(conn, client)
        assert client.calls == [] and report.decisions_reused == 2
        assert (await _mapping(conn, again))["dimension_id"] == "retention.maximum_period"
        report = await _run(conn, client, remap=True)
        assert client.calls == [] and report.claims == 2
        assert (await _mapping(conn, first))["target_id"] == "okta"
    finally:
        await conn.close()


async def test_a_decision_is_keyed_on_the_model_family_and_candidates(vkb_dsn, tmp_path):
    conn = await connect(vkb_dsn)
    try:
        await _fresh(conn, tmp_path)
        await conn.execute("TRUNCATE map_decisions")
        await _claim(conn, "keep copies for ages", "Okta")
        await _run(conn, FakeOpenAI(), map_model="anthropic/claude-haiku-5.5")
        client = FakeOpenAI()
        # the same model under its Anthropic name reuses it; a different model does not
        await _run(conn, client, remap=True, map_model="claude-haiku-5-5")
        assert client.calls == []
        await _run(conn, client, remap=True, map_model="claude-opus-5-5")
        assert len(client.calls) == 1
        # a candidate the earlier question did not offer makes it a new question
        await conn.execute("TRUNCATE map_decisions")
        await _run(conn, FakeOpenAI(), map_candidates=3)
        client = FakeOpenAI()
        await _run(conn, client, remap=True, map_candidates=5)
        assert len(client.calls) == 1
    finally:
        await conn.close()


async def test_a_previous_answer_is_carried_when_nothing_new_is_offered(vkb_dsn, tmp_path):
    conn = await connect(vkb_dsn)
    try:
        await _fresh(conn, tmp_path)
        cid = await _claim(conn, "keep copies for ages", "Okta")
        none = await _claim(conn, "the dashboard thing", "Okta")
        await _run(conn, FakeOpenAI(), map_candidates=5)
        # fewer candidates (a subset) still holding the earlier answer: carried, no call; a
        # "none" is carried too, since no candidate is new
        client = FakeOpenAI()
        report = await _run(conn, client, remap=True, map_candidates=3)
        assert client.calls == [] and report.decisions_carried == 2
        assert (await _mapping(conn, cid))["dimension_id"] == "retention.maximum_period"
        assert (await _mapping(conn, none))["dimension_method"] == "unmapped"
        # answers decided under other prompt rules are never carried
        await conn.execute("UPDATE map_decisions SET rules = 'older-rules'")
        client = FakeOpenAI()
        await _run(conn, client, remap=True, map_candidates=4)
        assert len(client.calls) == 2
    finally:
        await conn.close()


async def test_an_answer_no_longer_among_the_candidates_is_asked_again(vkb_dsn, tmp_path):
    conn = await connect(vkb_dsn)
    try:
        await _fresh(conn, tmp_path)
        await _claim(conn, "keep copies for ages", "Okta")
        await _run(conn, FakeOpenAI())
        # the stored answer points at a dimension the new question cannot offer (it does not
        # apply to the claim's class, so it is not kept on offer either)
        await conn.execute("UPDATE map_decisions SET choice = 'recovery.automation_bypass',"
                           " candidates = array_append(candidates, 'recovery.automation_bypass')"
                           " WHERE kind = 'dimension'")
        client = FakeOpenAI()
        report = await _run(conn, client, remap=True, map_candidates=3)
        assert len(client.calls) == 1 and report.decisions_carried == 0
    finally:
        await conn.close()


async def test_a_reasked_target_keeps_its_earlier_answer_over_none(vkb_dsn, tmp_path):
    conn = await connect(vkb_dsn)
    try:
        await _fresh(conn, tmp_path)
        cid = await _claim(conn, "keep copies for ages", "Okta Workforce")
        await _run(conn, FakeOpenAI(), map_candidates=3)
        # new candidates are offered, so both questions are asked again; both replies are none
        nones = {"okta workforce": lambda c: "none", "keep copies for ages": lambda c: "none"}
        client = FakeOpenAI(nones)
        report = await _run(conn, client, remap=True, map_candidates=5)
        assert len(client.calls) == 2 and report.decisions_kept == 1
        m = await _mapping(conn, cid)
        # the target keeps "okta", still offered; a dimension's none stands
        assert (m["target_id"], m["target_method"]) == ("okta", "llm")
        assert m["dimension_method"] == "unmapped"
        cur = await conn.execute("SELECT choice FROM map_decisions WHERE kind = 'target'"
                                 " ORDER BY decided_at DESC LIMIT 1")
        assert (await cur.fetchone())[0] == "okta"  # stored as kept
        # a none stored by an older run is read as the earlier answer, without a call
        await conn.execute("UPDATE map_decisions SET choice = NULL WHERE kind = 'target'"
                           " AND cardinality(candidates) = 5")
        client = FakeOpenAI({})
        report = await _run(conn, client, remap=True, map_candidates=5)
        assert client.calls == [] and report.decisions_kept == 1
        assert (await _mapping(conn, cid))["target_id"] == "okta"
        # an earlier answer the question no longer offers is not kept
        await conn.execute("UPDATE map_decisions SET choice = 'azure.sql' WHERE kind = 'target'"
                           " AND cardinality(candidates) = 3")
        report = await _run(conn, client, remap=True, map_candidates=5)
        assert report.decisions_kept == 0
        assert (await _mapping(conn, cid))["target_method"] == "unmapped"
    finally:
        await conn.close()


async def test_lookup_aliases_map_exactly_and_leave_candidates_alone(vkb_dsn, tmp_path):
    conn = await connect(vkb_dsn)
    try:
        await _fresh(conn, tmp_path)
        near = await _claim(conn, "keep copies for ages", "Okta")
        exact = await _claim(conn, "keep copies forever", "Okta")
        table = {**VECTORS, "keep copies forever": _axis(2, 0.02, 14)}
        replies = {**REPLIES, "keep copies forever": lambda c: "none"}
        await _run(conn, FakeOpenAI(replies), FakeEmbedder(table), map_candidates=2)

        def with_alias(key: str) -> Path:
            doc = yaml.safe_load(_extended(tmp_path).read_text())
            backup = next(d for d in doc["dimensions"] if d["id"] == "coverage.backup")
            backup[key] = ["keep copies forever"]
            out = tmp_path / f"{key}.yaml"
            out.write_text(yaml.safe_dump(doc, sort_keys=False))
            return out

        # a lookup alias maps its phrase exactly and is no candidate-search key: the near
        # phrase keeps its candidates, so nothing is asked again
        await load.load_taxonomy(conn, with_alias("lookup_aliases"))
        client = FakeOpenAI(replies)
        report = await _run(conn, client, FakeEmbedder(table), map_candidates=2)
        assert client.calls == [] and report.claims == 2
        assert (await _mapping(conn, exact))["dimension_id"] == "coverage.backup"
        assert (await _mapping(conn, exact))["dimension_method"] == "alias"
        assert (await _mapping(conn, near))["dimension_id"] == "retention.maximum_period"
        # the same alias as a search key pulls coverage.backup into the near phrase's
        # candidates, and that question is asked again
        await load.load_taxonomy(conn, with_alias("aliases"))
        client = FakeOpenAI(replies)
        await _run(conn, client, FakeEmbedder(table), map_candidates=2)
        assert [_phrase(c["messages"][-1]["content"]) for c in client.calls] == [
            "keep copies for ages"]
    finally:
        await conn.close()


async def test_an_earlier_pick_stays_among_the_candidates(vkb_dsn, tmp_path):
    conn = await connect(vkb_dsn)
    try:
        await _fresh(conn, tmp_path)
        cid = await _claim(conn, "keep copies for ages", "Okta")
        await _run(conn, FakeOpenAI(), map_candidates=2)
        assert (await _mapping(conn, cid))["dimension_id"] == "retention.maximum_period"
        # two new keys closer to the phrase than any retention key push retention.maximum_period
        # out of the top two; the earlier pick is offered again in place of the second
        doc = yaml.safe_load(_extended(tmp_path).read_text())
        for d in doc["dimensions"]:
            if d["id"] == "coverage.backup":
                d["aliases"].append("ages of copies")
            if d["id"] == "coverage.restore":
                d["aliases"].append("copies for ages")
        out = tmp_path / "pushed.yaml"
        out.write_text(yaml.safe_dump(doc, sort_keys=False))
        await load.load_taxonomy(conn, out)
        near = VECTORS["keep copies for ages"]
        table = {**VECTORS, "ages of copies": near, "copies for ages": near}
        client = FakeOpenAI()
        await _run(conn, client, FakeEmbedder(table), map_candidates=2)
        dimension_calls = [c["messages"][-1]["content"] for c in client.calls
                           if _kind(c["messages"][-1]["content"]) == "dimension"]
        assert len(dimension_calls) == 1
        offered = _candidates(dimension_calls[0])
        assert len(offered) == 2 and offered[1] == "retention.maximum_period"
        assert offered[0] in ("coverage.backup", "coverage.restore")
        assert (await _mapping(conn, cid))["dimension_id"] == "retention.maximum_period"
        # the pinned question is a stored question like any other: the next run asks nothing
        client = FakeOpenAI({})
        await _run(conn, client, FakeEmbedder(table), map_candidates=2, remap=True)
        assert client.calls == []
    finally:
        await conn.close()


async def test_a_lookup_only_dimension_is_never_offered_even_as_an_earlier_pick(vkb_dsn,
                                                                               tmp_path):
    conn = await connect(vkb_dsn)
    try:
        await _fresh(conn, tmp_path)
        cid = await _claim(conn, "keep copies for ages", "Okta")
        await _run(conn, FakeOpenAI())
        assert (await _mapping(conn, cid))["dimension_id"] == "retention.maximum_period"
        doc = yaml.safe_load(_extended(tmp_path).read_text())
        for d in doc["dimensions"]:
            if d["id"] == "retention.maximum_period":
                d["lookup_only"] = True
        out = tmp_path / "lookup-only.yaml"
        out.write_text(yaml.safe_dump(doc, sort_keys=False))
        await load.load_taxonomy(conn, out)
        client = FakeOpenAI()
        await _run(conn, client)
        [call] = [c["messages"][-1]["content"] for c in client.calls
                  if _kind(c["messages"][-1]["content"]) == "dimension"]
        assert "retention.maximum_period" not in _candidates(call)
        assert (await _mapping(conn, cid))["dimension_method"] == "unmapped"
    finally:
        await conn.close()


async def test_reask_asks_again_the_questions_answered_with_an_entity(vkb_dsn, tmp_path):
    conn = await connect(vkb_dsn)
    try:
        await _fresh(conn, tmp_path)
        await conn.execute("TRUNCATE map_decisions")
        cid = await _claim(conn, "keep copies for ages", "Okta Workforce")
        await _run(conn, FakeOpenAI())
        # the stored dimension answer names the entity: asked again, and the new answer replaces
        # it; the target question is reused
        reask = frozenset({"retention.maximum_period"})
        client = FakeOpenAI({"keep copies for ages": lambda c: "none"})
        report = await _run(conn, client, remap=True, reask=reask)
        assert len(client.calls) == 1
        assert (report.decisions_reasked, report.decisions_reused) == (1, 1)
        assert (await _mapping(conn, cid))["dimension_method"] == "unmapped"
        cur = await conn.execute("SELECT choice, source FROM map_decisions"
                                 " WHERE kind = 'dimension'")
        assert await cur.fetchall() == [(None, "llm")]
        client = FakeOpenAI({})
        await _run(conn, client, remap=True)  # later runs reuse the replacement
        assert client.calls == []
        # an earlier answer naming the entity is not carried either
        await conn.execute("TRUNCATE map_decisions")
        await _run(conn, FakeOpenAI(), remap=True, map_candidates=5)
        client = FakeOpenAI({"keep copies for ages": lambda c: "none"})
        report = await _run(conn, client, remap=True, map_candidates=3, reask=reask)
        assert len(client.calls) == 1
        assert (report.decisions_reasked, report.decisions_carried) == (1, 1)  # target carried
    finally:
        await conn.close()


async def test_failed_and_skipped_adjudications_are_not_stored(vkb_dsn, tmp_path):
    conn = await connect(vkb_dsn)
    try:
        await _fresh(conn, tmp_path)
        await conn.execute("TRUNCATE map_decisions")
        await _claim(conn, "made up answer", "Okta")  # an invalid reply
        await _claim(conn, "keep copies for ages", "Okta Workforce")
        await _run(conn, max_usd=0.0009, extract_concurrency=1)  # one call fits the budget
        cur = await conn.execute("SELECT count(*) FROM map_decisions")
        stored = (await cur.fetchone())[0]
        assert stored <= 1  # at most the one valid decision the budget allowed
        cur = await conn.execute("SELECT count(*) FROM map_decisions WHERE phrase ="
                                 " 'made up answer'")
        assert (await cur.fetchone())[0] == 0
    finally:
        await conn.close()


async def test_seed_records_the_decisions_current_mappings_imply(vkb_dsn, tmp_path):
    conn = await connect(vkb_dsn)
    try:
        await _fresh(conn, tmp_path)
        await conn.execute("TRUNCATE map_decisions")
        await _claim(conn, "keep copies for ages", "Okta Workforce")
        await _claim(conn, "the dashboard thing", "Okta")  # adjudicated to none
        await _run(conn)
        await conn.execute("TRUNCATE map_decisions")
        client = FakeOpenAI()
        report = await _run(conn, client, seed=True)
        assert client.calls == [] and report.decisions_seeded == 3
        cur = await conn.execute("SELECT phrase, choice, source FROM map_decisions ORDER BY 1")
        assert await cur.fetchall() == [("keep copies for ages", "retention.maximum_period", "seed"),
                                        ("okta workforce", "okta", "seed"),
                                        ("the dashboard thing", None, "seed")]
        report = await _run(conn, client, seed=True)  # counts only rows actually inserted
        assert report.decisions_seeded == 0
        before = {c: await _mapping(conn, c) for c in await _ids(conn)}
        report = await _run(conn, client, remap=True)  # every decision comes from the seed
        assert client.calls == [] and report.decisions_reused == 3
        assert {c: await _mapping(conn, c) for c in before} == before
    finally:
        await conn.close()


async def _ids(conn):
    cur = await conn.execute("SELECT claim_id FROM raw_claims")
    return [r[0] for r in await cur.fetchall()]


async def test_inflected_phrases_hit_the_alias_without_a_call(vkb_dsn, tmp_path):
    conn = await connect(vkb_dsn)
    try:
        await _fresh(conn, tmp_path)
        plural = await _claim(conn, "Longest retentions", "Okta")
        verb = await _claim(conn, "skipping automations during restores", "Okta")
        client = FakeOpenAI()
        report = await _run(conn, client)
        assert client.calls == [] and report.dimension_alias == 2
        assert (await _mapping(conn, plural))["dimension_id"] == "retention.maximum_period"
        assert (await _mapping(conn, verb))["dimension_id"] == "recovery.automation_bypass"
        assert mapper.fold_inflections("malware scanning") == mapper.fold_inflections(
            "malware scan")
    finally:
        await conn.close()


async def test_a_variant_named_as_the_target_maps_to_its_target(vkb_dsn, tmp_path):
    conn = await connect(vkb_dsn)
    try:
        await _fresh(conn, tmp_path)
        cid = await _claim(conn, "longest retention", "FSx for Windows File Server")
        client = FakeOpenAI()
        report = await _run(conn, client)
        m = await _mapping(conn, cid)
        assert client.calls == [] and report.variant_target == 1
        assert (m["target_id"], m["variant_id"], m["target_method"]) == (
            "aws.fsx", "windows", "alias")
    finally:
        await conn.close()


async def test_the_product_named_as_the_target_is_no_target(vkb_dsn, tmp_path):
    conn = await connect(vkb_dsn)
    try:
        await _fresh(conn, tmp_path)
        # every test document's product is "P": a claim naming it as its target is about the
        # product itself, not a workload; its scope may still name the target
        cid = await _claim(conn, "longest retention", "P", target_scope="Okta")
        offered = await _claim(conn, "longest retention", offering="P")
        client = FakeOpenAI()
        report = await _run(conn, client)
        m = await _mapping(conn, cid)
        assert client.calls == [] and report.target_product == 1
        assert (m["target_id"], m["target_method"]) == ("okta", "alias")  # from the scope
        assert (report.offering_product, report.offering_unmapped) == (1, 0)
        assert (await _mapping(conn, offered))["offering_id"] is None
    finally:
        await conn.close()


async def test_embeddings_are_reused_by_later_runs(vkb_dsn, tmp_path):
    conn = await connect(vkb_dsn)
    try:
        await _fresh(conn, tmp_path)
        cid = await _claim(conn, "keep copies for ages", "Okta Workforce")
        first = FakeEmbedder()
        report = await _run(conn, embedder=first)
        embedded = [t for texts, _ in first.calls for t in texts]
        assert embedded and report.embeddings_new == len(embedded) == report.embedded_strings
        cur = await conn.execute("SELECT count(*) FROM embedding_cache")
        assert (await cur.fetchone())[0] == len(embedded)
        before = await _mapping(conn, cid)
        # a full re-map embeds nothing: every vector comes from the cache, bit for bit
        again = FakeEmbedder()
        report = await _run(conn, embedder=again, remap=True)
        assert again.calls == [] and report.embeddings_cached == len(embedded)
        assert await _mapping(conn, cid) == before
        # a new phrase is the only text embedded
        await _claim(conn, "the dashboard thing", "Okta")
        third = FakeEmbedder()
        await _run(conn, embedder=third)
        assert [t for texts, _ in third.calls for t in texts] == ["the dashboard thing"]
        # a string over 1,000 characters is embedded every time, never cached
        await _claim(conn, " ".join(["retention"] * 120), "Okta")
        for _ in range(2):
            embedder = FakeEmbedder()
            await _run(conn, embedder=embedder, remap=True)
            assert [len(t) for texts, _ in embedder.calls for t in texts] == [1199]
        cur = await conn.execute("SELECT max(length(text)) FROM embedding_cache")
        assert (await cur.fetchone())[0] < 1000
        # another embedding model shares nothing
        fourth = FakeEmbedder()
        await _run(conn, embedder=fourth, remap=True, embed_model="other-model")
        assert len([t for texts, _ in fourth.calls for t in texts]) > 1
    finally:
        await conn.close()


async def test_keys_embedded_once_as_float32(vkb_dsn, tmp_path, monkeypatch):
    conn = await connect(vkb_dsn)
    try:
        await _fresh(conn, tmp_path)
        await _claim(conn, "keep copies for ages", "Okta Workforce")
        await _claim(conn, "the dashboard thing", "Okta Workforce", target_scope="nope")
        embedder = FakeEmbedder()
        seen = []
        real = mapper._embed_all

        async def spy(*args, **kwargs):
            out = await real(*args, **kwargs)
            seen.append(out.dtype)
            return out

        monkeypatch.setattr(mapper, "_embed_all", spy)
        report = await _run(conn, embedder=embedder)
        assert len(embedder.calls) == 1
        texts = embedder.calls[0][0]
        assert len(texts) == len(set(texts)) == report.embedded_strings
        assert "okta" in texts and "okta workforce" in texts and "the dashboard thing" in texts
        assert seen and all(str(d) == "float32" for d in seen)
    finally:
        await conn.close()


async def test_other_prompt_versions_untouched(vkb_dsn, tmp_path):
    conn = await connect(vkb_dsn)
    try:
        await _fresh(conn, tmp_path)
        old = [await _claim(conn, "longest retention", "Okta", prompt_version=v)
               for v in ("claims-v1", "claims-v2")]
        await conn.execute("UPDATE raw_claims SET target_id='legacy', target_method='nn',"
                           " mapped_version='1-old'")
        v3 = await _claim(conn, "longest retention", "Okta", prompt_version="claims-v3")
        report = await _run(conn)
        assert report.claims == 1
        for cid in old:
            m = await _mapping(conn, cid)
            assert (m["target_id"], m["target_method"], m["mapped_version"],
                    m["dimension_id"]) == ("legacy", "nn", "1-old", None)
        assert (await _mapping(conn, v3))["target_id"] == "okta"
    finally:
        await conn.close()


async def test_anthropic_backend_uses_the_map_model(vkb_dsn, tmp_path):
    conn = await connect(vkb_dsn)
    try:
        await _fresh(conn, tmp_path)
        await _claim(conn, "keep copies for ages", "Okta")
        calls = []

        class Messages:
            async def create(self, **params):
                calls.append(params)
                text = json.dumps({"choice": 1})
                return SimpleNamespace(
                    content=[SimpleNamespace(type="text", text=text)], stop_reason="end_turn",
                    usage=SimpleNamespace(input_tokens=300, output_tokens=10))

        report = await mapper.map_claims(
            conn, embedder=FakeEmbedder(), client=SimpleNamespace(messages=Messages()),
            settings=VendorkbSettings(_env_file=None, extract_model="claude-opus-5-5"),
            max_usd=1.0)
        assert calls[0]["model"] == "claude-haiku-5-5"
        fmt = calls[0]["output_config"]["format"]
        assert fmt["type"] == "json_schema"
        assert fmt["schema"] == mapper.REPLY_SCHEMA
        assert _candidates(calls[0]["messages"][-1]["content"])[0] == "retention.maximum_period"
        assert report.dimension_llm == 1
        assert abs(report.spent_usd - (300 * 0.10 + 10 * 0.50) / 1e6) < 1e-12
    finally:
        await conn.close()


async def test_no_taxonomy_refuses(vkb_dsn):
    conn = await connect(vkb_dsn)
    try:
        await init_schema(conn, embed_dim=8)
        await conn.execute("DELETE FROM taxonomy_meta")
        with pytest.raises(RuntimeError, match="no taxonomy"):
            await _run(conn)
    finally:
        await conn.close()


async def test_schema_checks_are_idempotent(vkb_dsn):
    conn = await connect(vkb_dsn)
    try:
        await init_schema(conn, embed_dim=8)
        await init_schema(conn, embed_dim=8)
        cur = await conn.execute(
            "SELECT conname, pg_get_constraintdef(oid) FROM pg_constraint"
            " WHERE conrelid = 'raw_claims'::regclass AND conname LIKE '%method_check'")
        checks = dict(await cur.fetchall())
        assert "llm" in checks["raw_claims_target_method_check"]
        assert "nn" in checks["raw_claims_target_method_check"]
        assert "llm" in checks["raw_claims_dimension_method_check"]
    finally:
        await conn.close()


async def test_map_price_ignores_an_extract_override_for_a_listed_model(vkb_dsn, tmp_path):
    cheap = dict(extract_price_in_per_mtok=0.01, extract_price_out_per_mtok=0.02)
    assert mapper.map_price(_settings(**cheap)) == (0.10, 0.50)  # Haiku's table price
    unlisted = _settings(map_model="some/unlisted-model", **cheap)
    assert mapper.map_price(unlisted) == (0.01, 0.02)  # the override, for an unlisted model
    with pytest.raises(ValueError, match="no price"):
        mapper.map_price(_settings(map_model="some/unlisted-model"))
    conn = await connect(vkb_dsn)
    try:
        await _fresh(conn, tmp_path)
        await _claim(conn, "keep copies for ages", "Okta")
        client = FakeOpenAI(cost=0.0001)
        # Haiku's estimate (~0.0006) passes 0.0003; the override's (~0.00002) would not
        report = await _run(conn, client, max_usd=0.0003, **cheap)
        assert client.calls == [] and report.skipped_by_budget == 1
    finally:
        await conn.close()


async def test_blank_capability_is_unmapped_without_a_call(vkb_dsn, tmp_path):
    conn = await connect(vkb_dsn)
    try:
        await _fresh(conn, tmp_path)
        cid = await _claim(conn, "   ", "Okta")
        client, embedder = FakeOpenAI(), FakeEmbedder()
        report = await _run(conn, client, embedder)
        assert client.calls == [] and embedder.calls == []
        m = await _mapping(conn, cid)
        assert (m["dimension_id"], m["dimension_method"], m["target_id"]) == (
            None, "unmapped", "okta")
        assert report.dimension_unmapped == 1
    finally:
        await conn.close()


async def test_embedding_in_slices_gives_the_same_mapping(vkb_dsn, tmp_path, monkeypatch):
    conn = await connect(vkb_dsn)
    try:
        await _fresh(conn, tmp_path)
        cid = await _claim(conn, "keep copies for ages", "Okta Workforce")
        monkeypatch.setattr(mapper, "_EMBED_SLICE", 7)
        embedder = FakeEmbedder()
        report = await _run(conn, embedder=embedder)
        assert len(embedder.calls) == math.ceil(report.embedded_strings / 7) > 1
        assert all(len(texts) <= 7 for texts, _ in embedder.calls)
        m = await _mapping(conn, cid)
        assert (m["target_id"], m["dimension_id"]) == ("okta", "retention.maximum_period")
    finally:
        await conn.close()


def _bad_request(message: str) -> openai.BadRequestError:
    return openai.BadRequestError(message, response=httpx.Response(
        400, request=httpx.Request("POST", "http://x")), body=None)


async def test_rate_limited_400_is_retried(vkb_dsn, tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "RATE_LIMIT_BACKOFF_S", 0.0)
    conn = await connect(vkb_dsn)
    try:
        await _fresh(conn, tmp_path)
        cid = await _claim(conn, "keep copies for ages", "Okta")
        client = FakeOpenAI()
        real = client.chat.completions.create
        failures = []

        async def flaky(**params):
            if len(failures) < 2:
                failures.append(params)
                raise _bad_request("Grammar compilation rate limit exceeded: 50 compilations"
                                   " per minute")
            return await real(**params)

        client.chat.completions.create = flaky
        report = await _run(conn, client)
        assert len(failures) == 2 and report.llm_calls == 1 and report.llm_invalid == 0
        assert (await _mapping(conn, cid))["dimension_id"] == "retention.maximum_period"
    finally:
        await conn.close()


async def test_persistent_rate_limit_fails_only_that_adjudication(vkb_dsn, tmp_path,
                                                                   monkeypatch):
    monkeypatch.setattr(llm, "RATE_LIMIT_BACKOFF_S", 0.0)
    conn = await connect(vkb_dsn)
    try:
        await _fresh(conn, tmp_path)
        limited = await _claim(conn, "keep copies for ages", "Okta")
        fine = await _claim(conn, "the dashboard thing", "Okta")
        client = FakeOpenAI()
        real = client.chat.completions.create
        attempts = []

        async def limited_for_one(**params):
            if _phrase(params["messages"][-1]["content"]) == "keep copies for ages":
                attempts.append(1)
                raise _bad_request("rate limit exceeded")
            return await real(**params)

        client.chat.completions.create = limited_for_one
        report = await _run(conn, client)
        assert len(attempts) == llm.RATE_LIMIT_RETRIES + 1
        assert report.llm_invalid == 1 and report.llm_calls == 1
        assert (await _mapping(conn, limited))["dimension_method"] == "unmapped"
        assert (await _mapping(conn, limited))["mapped_version"] is None  # retried next run
        assert (await _mapping(conn, fine))["mapped_version"] is not None  # run completed
        assert report.claims_to_retry == 1
    finally:
        await conn.close()


async def test_genuine_bad_request_is_not_retried(vkb_dsn, tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "RATE_LIMIT_BACKOFF_S", 0.0)
    conn = await connect(vkb_dsn)
    try:
        await _fresh(conn, tmp_path)
        await _claim(conn, "keep copies for ages", "Okta")
        attempts = []

        class Broken:
            async def create(self, **params):
                attempts.append(1)
                raise _bad_request("output_config.format.schema: invalid schema")

        client = SimpleNamespace(chat=SimpleNamespace(completions=Broken()))
        with pytest.raises(openai.BadRequestError):
            await _run(conn, client)
        assert len(attempts) == 1
    finally:
        await conn.close()


# --- batch mode (BACKLOG 37) -------------------------------------------------------------

class FakeBatchAPI:
    """Anthropic-shaped batches answering with REPLIES; batches end when ``auto_end`` or once
    ``end()`` is called."""

    def __init__(self, replies=None, *, auto_end=True):
        self.replies = REPLIES if replies is None else replies
        self.auto_end = auto_end
        self.created: list[list] = []
        self.ended: set[str] = set()
        self.messages = SimpleNamespace(batches=self)

    def end(self):
        self.ended.update(f"b{n}" for n in range(1, len(self.created) + 1))

    def asked(self) -> list[list[tuple[str, str]]]:
        """Per batch: the (kind, phrase) questions, sorted."""
        return [sorted((_kind(u), _phrase(u)) for u in
                       (r["params"]["messages"][0]["content"] for r in reqs))
                for reqs in self.created]

    async def create(self, *, requests):
        self.created.append(list(requests))
        return SimpleNamespace(id=f"b{len(self.created)}")

    async def retrieve(self, batch_id):
        done = self.auto_end or batch_id in self.ended
        return SimpleNamespace(processing_status="ended" if done else "in_progress")

    async def results(self, batch_id):
        requests = self.created[int(batch_id[1:]) - 1]

        async def gen():
            for r in requests:
                user = r["params"]["messages"][0]["content"]
                candidates = _candidates(user)
                choice = _number(self.replies[_phrase(user)](candidates), candidates)
                msg = SimpleNamespace(
                    content=[SimpleNamespace(type="text", text=json.dumps({"choice": choice}))],
                    stop_reason="end_turn",
                    usage=SimpleNamespace(input_tokens=400, output_tokens=20))
                yield SimpleNamespace(custom_id=r["custom_id"],
                                      result=SimpleNamespace(type="succeeded", message=msg))
        return gen()


def _batch_settings():
    return _settings(map_backend="anthropic", map_model="claude-haiku-5-5")


async def _batch_run(conn, api, **kw):
    return await mapper.map_claims(conn, embedder=FakeEmbedder(), client=api,
                                   settings=_batch_settings(), max_usd=1.0, mode="batch",
                                   poll_seconds=0, **kw)


async def _batch_fresh(conn, tmp_path):
    await conn.execute("DROP TABLE IF EXISTS llm_batches, llm_batch_items CASCADE")
    await _fresh(conn, tmp_path)


async def test_batch_mode_asks_targets_first_then_the_dimensions_they_unlock(vkb_dsn, tmp_path):
    conn = await connect(vkb_dsn)
    try:
        await _batch_fresh(conn, tmp_path)
        chosen = await _claim(conn, "keep copies for ages", "Okta Workforce")
        none = await _claim(conn, "the dashboard thing", "Okta")  # an alias target
        api = FakeBatchAPI(auto_end=False)
        version = await load.current_version(conn)

        first = await _batch_run(conn, api, wait=False)
        # the dimension of a claim whose target is waiting is not asked yet
        assert api.asked() == [[("target", "okta workforce")],
                               [("dimension", "the dashboard thing")]]
        assert (first.claims_pending, first.decisions_pending, first.in_flight) == (2, 2, 2)
        assert (await _mapping(conn, chosen))["mapped_version"] is None
        assert (await _mapping(conn, none))["mapped_version"] is None
        await _batch_run(conn, api, wait=False)  # nothing ended: nothing asked again
        assert len(api.created) == 2

        api.end()
        second = await _batch_run(conn, api, wait=False)
        assert api.asked()[2] == [("dimension", "keep copies for ages")]
        m = await _mapping(conn, none)  # its "none" landed: mapped, stamped
        assert (m["dimension_method"], m["mapped_version"]) == ("unmapped", version)
        assert (second.claims_pending, second.batch.collected) == (1, 2)

        api.end()
        third = await _batch_run(conn, api, wait=False)
        m = await _mapping(conn, chosen)
        assert (m["target_id"], m["target_method"], m["dimension_id"], m["dimension_method"],
                m["mapped_version"]) == ("okta", "llm", "retention.maximum_period", "llm",
                                         version)
        assert (third.claims_pending, third.in_flight, len(api.created)) == (0, 0, 3)
        # the answers are stored decisions, as a sync run stores them
        cur = await conn.execute("SELECT kind, phrase, choice FROM map_decisions ORDER BY 2")
        assert await cur.fetchall() == [("dimension", "keep copies for ages",
                                         "retention.maximum_period"),
                                        ("target", "okta workforce", "okta"),
                                        ("dimension", "the dashboard thing", None)]
    finally:
        await conn.close()


async def test_batch_mode_waiting_runs_the_rounds_in_one_call_at_the_batch_price(vkb_dsn,
                                                                                tmp_path):
    conn = await connect(vkb_dsn)
    try:
        await _batch_fresh(conn, tmp_path)
        chosen = await _claim(conn, "keep copies for ages", "Okta Workforce")
        api = FakeBatchAPI()
        report = await _batch_run(conn, api)
        assert api.asked() == [[("target", "okta workforce")],
                               [("dimension", "keep copies for ages")]]
        assert (report.mode, report.rounds, report.in_flight) == ("batch", 3, 0)
        m = await _mapping(conn, chosen)
        assert (m["target_id"], m["dimension_id"]) == ("okta", "retention.maximum_period")
        assert m["mapped_version"] == await load.current_version(conn)
        # two answers at half of 400 in / 20 out at Haiku's $0.10 / $0.50 per MTok
        assert report.batch.spent_usd == pytest.approx(2 * (400 * 0.10 + 20 * 0.50) / 1e6 * 0.5)
        assert report.batch.submitted == 2
    finally:
        await conn.close()


async def test_map_batch_mode_progress_never_goes_back_across_rounds(vkb_dsn, tmp_path):
    conn = await connect(vkb_dsn)
    try:
        await _batch_fresh(conn, tmp_path)
        await _claim(conn, "keep copies for ages", "Okta Workforce")
        api = FakeBatchAPI()
        with task_runs.recording() as rec:
            report = await _batch_run(conn, api)
        assert report.rounds == 3 and report.claims_to_retry == 0
        dones = [d for d, _, _ in rec.calls]
        assert dones == sorted(dones)  # one basis across the rounds: never back to 0
        spends = [s for _, _, s in rec.calls if s is not None]
        assert spends == sorted(spends) and spends[-1] > 0
        done, total, _ = rec.calls[-1]
        assert done == total == 1
    finally:
        await conn.close()


async def test_batch_mode_refuses_openai_and_seed_and_a_held_lock_does_nothing(vkb_dsn,
                                                                              tmp_path):
    conn = await connect(vkb_dsn)
    other = await connect(vkb_dsn)
    try:
        await _batch_fresh(conn, tmp_path)
        await _claim(conn, "keep copies for ages", "Okta Workforce")
        with pytest.raises(ValueError, match="anthropic backend"):
            await mapper.map_claims(conn, embedder=FakeEmbedder(), client=None,
                                    settings=_settings(), max_usd=1.0, mode="batch")
        with pytest.raises(ValueError, match="sync mode"):
            await _batch_run(conn, FakeBatchAPI(), seed=True)
        await other.execute("SELECT pg_advisory_lock(%s)", (mapper.LOCK_KEY,))
        api = FakeBatchAPI()
        report = await _batch_run(conn, api)
        assert report.locked and api.created == []
    finally:
        await other.close()
        await conn.close()


async def test_filing_rules_beat_aliases_and_the_model(vkb_dsn, tmp_path):
    conn = await connect(vkb_dsn)
    try:
        await _fresh(conn, tmp_path)
        doc = yaml.safe_load(_extended(tmp_path).read_text())
        doc["filing"] = [
            {"phrases": ["Keep copies  for ages"], "dimension": None, "vendor": "othervendor"},
            {"phrases": ["backed up objects"], "dimension": "retention.maximum_period"},
            {"phrases": ["backed up objects"], "dimension": None, "vendor": "othervendor"}]
        path = tmp_path / "rules.yaml"
        path.write_text(yaml.safe_dump(doc, sort_keys=False))
        assert (await load.load_taxonomy(conn, path))["filing_rules"] == 3
        general = await _claim(conn, "Backed  up objects", "Okta")  # an alias of coverage.backup
        nowhere = await _claim(conn, "backed up objects", "Okta", vendor="othervendor")
        ruled = await _claim(conn, "keep copies for ages", "Okta", vendor="othervendor")
        asked = await _claim(conn, "keep copies for ages", "Okta")  # no rule for this vendor
        client = FakeOpenAI()
        await _run(conn, client)
        got = {c: await _mapping(conn, c) for c in (general, nowhere, ruled, asked)}
        assert (got[general]["dimension_id"], got[general]["dimension_method"]) == (
            "retention.maximum_period", "alias")
        for c in (nowhere, ruled):
            assert (got[c]["dimension_id"], got[c]["dimension_method"]) == (None, "unmapped")
        assert got[asked]["dimension_method"] == "llm"
        [call] = [c for c in client.calls if "keep copies" in c["messages"][1]["content"]]
        assert "othervendor" not in call["messages"][1]["content"]  # not this claim's evidence
    finally:
        await conn.close()
