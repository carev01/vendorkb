"""The negative check: what a ``not_supported`` claim really denies.

Most negatives are one exception ("Shared with me" items) under a heading, dimension and target,
that the vendor otherwise supports, and a few read a table cell or a sentence the wrong way round.
Two kinds are worth asking about (pilot of 240, 2026-12-28): a negative with no "yes" under its
heading, where the full refusals are (15 of 18), and one quoted from a table row, where half of the
misread ones are. Any other stands beside a "yes", so ``capabilities build`` calls it an exception
without a model. For the ones asked, the checker (``NEGATIVE_MODEL``), reading the page section, says

- whether the claim **holds**: the section does deny it for this vendor's product;
- its **extent**: ``whole`` when it denies the heading, ``exception`` when only a part or a case of it.

A claim the checker says does not hold goes to the reviewer (``SUPPORT_REVIEW_MODEL``), whose two
answers then stand; ``capabilities build`` leaves out only what the reviewer rejects, and copies the
extent onto the fact. The extent is about a heading: a claim filed elsewhere since is asked again.

Message Batches only (``llm_batch``), one round per call without ``wait``, as ``claims.support``."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any

import psycopg

from vendorkb import llm_batch, task_runs
from vendorkb.claims.extract import PROMPT_FAMILY, price_per_mtok
from vendorkb.config import VendorkbSettings
from vendorkb.taxonomy.llm import build_request, object_schema
from vendorkb.taxonomy.load import current_version

log = logging.getLogger(__name__)

LOCK_KEY = 0x766B67  # single-flight across negative checks
PROMPT_VERSION = "negative-v1"
CHECK_KIND, REVIEW_KIND = "negative-check", "negative-review"  # llm_batches kinds
BATCH_KINDS = (CHECK_KIND, REVIEW_KIND)
MAX_TOKENS = 2000  # thinking counts against it
EXTENTS = ("whole", "exception")
SYSTEM = (
    "You check one NEGATIVE claim extracted from a backup vendor's documentation: that this "
    "vendor's product does not support something. You get the claim, the heading it is listed "
    "under in a comparison (a dimension and a target), and the page section it was taken "
    "from. Read the section; the evidence quote is where the claim was found, and a quote "
    "that is a list item, a table row or a lead-in takes its meaning from its heading, its "
    "column and the lines around it.\n"
    "1. \"holds\": does the section show that THIS vendor's product does not support, do or "
    "allow what the claim says? true also when it states a limit, an exclusion or a "
    "restriction that amounts to it. false when the section says the opposite (a table cell "
    "read wrongly, a different column), says nothing of the kind, or denies it only for "
    "another vendor's product, or when the claim leaves out the condition that makes it true, "
    "so that as written it is false.\n"
    '2. "extent": how much of the heading does it deny? "whole" when the section denies the '
    "dimension for the target as a whole: someone told only \"<vendor's product> does not "
    'support <dimension> for <target>" would be told the truth. "exception" when it denies '
    "only a part or a case: certain objects, versions, editions, platforms, methods, "
    "components, states or sizes, while the dimension for the target is otherwise supported "
    "or not spoken of. When the heading has no target, the target is the product as a whole.")
REPLY_SCHEMA = object_schema({"holds": {"type": "boolean"},
                              "extent": {"type": "string", "enum": list(EXTENTS)}})

# The heading an extent is about; a NULL target or object type is an empty part.
_HEADING = ("concat_ws('|', r.dimension_id, coalesce(r.target_id, ''),"
            " coalesce(r.object_type_id, ''))")
# ``capabilities build``'s filter on raw_claims ``r``: leave out what the reviewer says is untrue.
NOT_UNTRUE = ("NOT EXISTS (SELECT 1 FROM claim_negatives v WHERE v.claim_id = r.claim_id"
              " AND v.review_holds = false)")
# Everything the first line of a printed fact names (``capabilities._HEADER``) as one text, so that
# "no yes under the same heading" is one hashed lookup (a correlated NOT EXISTS took minutes).
_LINE = ("concat_ws('|', {0}.vendor, {0}.dimension_id, " + ", ".join(
    f"coalesce({{0}}.{c}, '')" for c in ("product", "offering_id", "edition_id", "target_id",
                                         "variant_id", "object_type_id")) + ")")
_CURRENT = "{0}.prompt_version LIKE %(family)s AND {0}.mapped_version = %(ver)s"
_DUE = (f" FROM raw_claims r WHERE {_CURRENT.format('r')}"
        " AND r.support = 'not_supported' AND r.dimension_id IS NOT NULL AND NOT EXISTS"
        f" (SELECT 1 FROM claim_negatives v WHERE v.claim_id = r.claim_id AND v.heading = {_HEADING})"
        " AND (r.evidence_quote LIKE '%%|%%|%%'"
        f" OR {_LINE.format('r')} NOT IN (SELECT {_LINE.format('y')} FROM raw_claims y"
        f" WHERE {_CURRENT.format('y')} AND y.support IN ('supported', 'partial')"
        " AND y.dimension_id IS NOT NULL))")
_FLAGGED = " FROM claim_negatives WHERE NOT holds AND review_holds IS NULL"


@dataclass
class StepReport:
    claims: int = 0  # submitted
    answered: int = 0
    whole: int = 0
    exception: int = 0
    untrue: int = 0
    invalid: int = 0
    skipped_by_budget: int = 0


@dataclass
class NegativeReport:
    taxonomy_version: str | None = None
    locked: bool = False
    check: StepReport = field(default_factory=StepReport)
    review: StepReport = field(default_factory=StepReport)
    spent_usd: float = 0.0
    in_flight: int = 0
    waiting: int = 0  # still to be asked after the run (over the budget)


def _model_id(model: str, effort: str) -> str:
    return f"{model}@{effort}/{PROMPT_VERSION}"


def parse(text: str | None) -> tuple[bool, str]:
    """(holds, extent); ValueError for anything else."""
    try:
        data = json.loads(text or "")
        holds, extent = data["holds"], data["extent"]
    except (ValueError, TypeError, KeyError) as e:
        raise ValueError(f"unusable reply {text!r:.80}") from e
    if not isinstance(holds, bool) or extent not in EXTENTS:
        raise ValueError(f"unusable reply {text!r:.80}")
    return holds, extent


async def _questions(conn: psycopg.AsyncConnection, ids: list[str]) -> list[tuple[str, str, str]]:
    """(claim id, heading, user message) of each claim still there."""
    cur = await conn.execute(
        f"SELECT r.claim_id::text, {_HEADING}, d.vendor, d.product, coalesce(d.title, ''), dim.name,"
        " dim.definition, t.name, r.object_type_id, r.capability_raw, r.target_raw, r.target_scope,"
        " r.conditions, r.offering, r.edition, r.evidence_quote, ch.text FROM raw_claims r"
        " JOIN chunks ch USING (chunk_id) JOIN documents d ON d.doc_id = ch.doc_id"
        " JOIN dimensions dim ON dim.dimension_id = r.dimension_id"
        " LEFT JOIN targets t ON t.target_id = r.target_id"
        " WHERE r.claim_id = ANY(%s::uuid[]) ORDER BY r.claim_id", (ids,))
    out = []
    for (cid, heading, vendor, product, title, name, definition, target, object_type, cap, target_raw,
         scope, conditions, offering, edition, quote, section) in await cur.fetchall():
        said = [f"NOT supported: {cap}", *(f"{k}: {v}" for k, v in (
            ("target as written", target_raw), ("scope", scope), ("conditions", conditions),
            ("offering", offering), ("edition", edition)) if v)]
        out.append((cid, heading,
                    f"Vendor: {vendor}\nProduct: {product or '(none)'}\nPage title: {title}\n"
                    f"Heading: {name} ({' '.join(definition.split())}) | target: "
                    f"{target or '(none: the product as a whole)'}"
                    f"{f', {object_type}' if object_type else ''}\n"
                    f"Claim: {' | '.join(said)}\nEvidence quote: {quote}\n\n"
                    f"<page_section>\n{section}\n</page_section>"))
    return out


async def _record(conn: psycopg.AsyncConnection, kind: str, result: llm_batch.Result,
                  who: str, holds: bool, extent: str) -> None:
    """Store one answer; nothing when the claim is gone. A check for a new heading replaces the
    old answers, review included."""
    if kind == CHECK_KIND:
        await conn.execute(
            "INSERT INTO claim_negatives (claim_id, heading, holds, extent, checker, cost_usd)"
            " SELECT claim_id, %(h)s, %(ok)s, %(e)s, %(who)s, %(c)s FROM raw_claims"
            " WHERE claim_id = %(id)s ON CONFLICT (claim_id) DO UPDATE SET heading = excluded.heading,"
            " holds = excluded.holds, extent = excluded.extent, checker = excluded.checker,"
            " checked_at = now(), review_holds = NULL, review_extent = NULL, reviewer = NULL,"
            " reviewed_at = NULL, cost_usd = claim_negatives.cost_usd + excluded.cost_usd"
            " WHERE claim_negatives.heading <> excluded.heading",
            {"h": result.payload["heading"], "ok": holds, "e": extent, "who": who,
             "c": result.cost, "id": result.custom_id})
    else:
        await conn.execute(
            "UPDATE claim_negatives SET review_holds = %s, review_extent = %s, reviewer = %s,"
            " reviewed_at = now(), cost_usd = cost_usd + %s WHERE claim_id = %s AND heading = %s"
            " AND review_holds IS NULL",
            (holds, extent, who, result.cost, result.custom_id, result.payload["heading"]))


async def waiting(conn: psycopg.AsyncConnection, version: str) -> int:
    """Checks and reviews still to be asked: no batch holds them, and they have not failed."""
    n = 0
    for kind, sql in ((CHECK_KIND, "SELECT r.claim_id::text" + _DUE),
                      (REVIEW_KIND, "SELECT claim_id::text" + _FLAGGED)):
        held = await llm_batch.held_ids(conn, kind)
        cur = await conn.execute(sql, {"family": PROMPT_FAMILY, "ver": version})
        n += sum(1 for r in await cur.fetchall() if r[0] not in held)
    return n


async def rejected_count(conn: psycopg.AsyncConnection) -> int:
    cur = await conn.execute("SELECT count(*) FROM claim_negatives WHERE NOT review_holds")
    return int((await cur.fetchone())[0])  # type: ignore[index]


async def _round(conn: psycopg.AsyncConnection, version: str, *, client: Any,
                 settings: VendorkbSettings, report: NegativeReport, budget: dict[str, float],
                 limit: int | None) -> None:
    steps = ((CHECK_KIND, report.check, settings.negative_model, settings.negative_effort,
              "SELECT r.claim_id::text" + _DUE + " ORDER BY 1"),
             (REVIEW_KIND, report.review, settings.support_review_model,
              settings.support_review_effort, "SELECT claim_id::text" + _FLAGGED + " ORDER BY 1"))
    for kind, step, model, effort, _ in steps:
        async def handle(result: llm_batch.Result, kind: str = kind, step: StepReport = step,
                         who: str = _model_id(model, effort)) -> str | None:
            try:
                holds, extent = parse(result.text)
            except ValueError as e:
                step.invalid += 1
                return str(e)
            await _record(conn, kind, result, who, holds, extent)
            step.answered += 1
            step.untrue += not holds
            step.whole += holds and extent == "whole"
            step.exception += holds and extent == "exception"
            return None

        batch = llm_batch.BatchReport()
        await llm_batch.collect(conn, client, kind=kind, price=price_per_mtok(model), handle=handle,
                                report=batch)
        report.spent_usd += batch.spent_usd
    for kind, step, model, effort, sql in steps:
        held = await llm_batch.held_ids(conn, kind)
        cur = await conn.execute(sql, {"family": PROMPT_FAMILY, "ver": version})
        ids = [r[0] for r in await cur.fetchall() if r[0] not in held][:limit]
        if not ids:
            continue
        items = [llm_batch.Item(cid, build_request(
            backend="anthropic", model=model, max_tokens=MAX_TOKENS, system=SYSTEM, user=user,
            schema=REPLY_SCHEMA, name="negative", effort=effort), {"heading": heading})
            for cid, heading, user in await _questions(conn, ids)]
        batch = llm_batch.BatchReport()
        await llm_batch.submit(conn, client, kind=kind, model=model, items=items,
                               price=price_per_mtok(model), max_usd=budget[kind], report=batch)
        budget[kind] -= batch.reserved_usd
        step.claims += batch.submitted
        step.skipped_by_budget += batch.skipped_by_budget
    await task_runs.progress(report.check.answered + report.review.answered,
                             report.check.claims + report.review.claims, report.spent_usd)


async def run(conn: psycopg.AsyncConnection, *, client: Any, settings: VendorkbSettings,
              check_max_usd: float, review_max_usd: float, limit: int | None = None,
              wait: bool = True, poll_seconds: float = 60.0) -> NegativeReport:
    """Collect, then submit what is due, under one advisory lock per round; with ``wait``, rounds
    until no batch is open (a budget left over admits nothing more: ``waiting`` says what is left)."""
    report = NegativeReport(taxonomy_version=await current_version(conn))
    if report.taxonomy_version is None:
        return report
    budget = {CHECK_KIND: check_max_usd, REVIEW_KIND: review_max_usd}
    while True:
        cur = await conn.execute("SELECT pg_try_advisory_lock(%s)", (LOCK_KEY,))
        if not (await cur.fetchone())[0]:  # type: ignore[index]
            report.locked = True
            log.warning("negatives: another run holds the lock; stopping here")
            return report
        try:
            await _round(conn, report.taxonomy_version, client=client, settings=settings,
                         report=report, budget=budget, limit=limit)
            report.in_flight = await llm_batch.in_flight(conn, BATCH_KINDS)
        finally:
            await conn.execute("SELECT pg_advisory_unlock(%s)", (LOCK_KEY,))
        if not wait or report.in_flight == 0:
            break
        await llm_batch.wait_ended(conn, client, BATCH_KINDS, poll_seconds=poll_seconds)
    report.waiting = await waiting(conn, report.taxonomy_version)
    log.info("negatives: %s", report)
    return report
