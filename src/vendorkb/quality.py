"""The weekly quality check (``vendorkb quality``): would anyone notice the facts getting worse?

Two measures, stored per run (``quality_runs``, ``quality_facts``):

- **gauges**, free: shares over the claims written since the last run (``gauges``). A prompt, model
  or feed that changes behaviour moves them before anyone reads a fact.
- **graded facts**: a random sample of published facts, part new and part old, each printed exactly
  as an agent sees it and judged against its page section by ``QUALITY_MODEL`` in one Message
  Batch. A fact is *serious* when it was read wrongly, misleads as shown, or is filed under a
  dimension or target that does not fit.

``alarms`` compares a run with the earlier ones: the graded facts by a binomial tail (a sample of
60 only shows a large jump, so the last ``POOL`` runs are also tested together), the gauges by
their distance from the earlier mean. An alarm fails the command, and so the CronJob; the MCP's
metrics carry the last run to the dashboard. The judge is a model: watch its rates over time, and
read them as an error rate only as far as its calibration goes (docs/deploy/k3s.md)."""
from __future__ import annotations

import json
import logging
import math
import re
import statistics
import uuid
from dataclasses import dataclass, field
from typing import Any

import psycopg

from vendorkb import llm_batch
from vendorkb.claims.extract import PROMPT_FAMILY, price_per_mtok
from vendorkb.config import VendorkbSettings
from vendorkb.taxonomy import capabilities
from vendorkb.taxonomy.llm import build_request, object_schema
from vendorkb.taxonomy.load import current_version

log = logging.getLogger(__name__)

KIND = "quality"  # the llm_batches kind
MAX_TOKENS = 2000
FIRST_WINDOW_DAYS = 8  # what counts as new before there is an earlier run
HISTORY = 8  # earlier runs a run is compared with
POOL = 4  # runs tested together, this one included
BASELINE = 0.12  # the serious rate assumed until MIN_GRADED facts are graded (review, 2026-12-28)
MIN_GRADED = 100
P_ALARM = 0.01
MIN_CLAIMS = 200  # fewer new claims say nothing about a share
MIN_RUNS = 4  # earlier runs needed before a gauge can alarm on its history
# gauge -> the smallest move from the earlier mean worth an alarm (the vendors of a week differ)
GAUGE_FLOOR = {"not_supported": 0.08, "unfiled": 0.12, "target_unknown": 0.20,
               "value_not_in_quote": 0.05, "rejected_by_gate": 0.05, "empty_chunks": 0.20,
               "largest_phrase": 0.05}

SYSTEM = (
    "You judge one fact of a knowledge base about backup vendors, exactly as it is shown to an AI agent "
    "that answers questions with it. You get the printed fact, the definition of the dimension it is "
    "filed under, and the page section it was taken from. Judge only against the section.\n"
    "- \"read\": \"right\" when the fact says what the section says about this vendor's product: capability, "
    "polarity (supported, partial, not supported), value, unit and bound, conditions, scope. \"minor\" for "
    "a slip that changes nothing for a reader. \"wrong\" when it says something the section does not, or "
    "credits this product with what belongs to another product, service or storage system.\n"
    "- \"misleading\": true when an agent that reads the whole printed fact (claim line, conditions, "
    "headings and quote) would still tell its user something false. A header that says more than the "
    "claim line is not misleading by itself: the claim line corrects it.\n"
    "- \"filed\": \"right\" when the dimension's definition covers what the claim states (it may be narrower), "
    "\"loose\" when it is a neighbouring subject a careful colleague might accept, \"wrong\" when someone "
    "comparing vendors on this dimension would not want this fact.\n"
    "- \"target\": \"wrong\" when the named target is not the workload, platform, service or storage the "
    "section speaks of; \"right\" otherwise, also when none is named.\n"
    "- \"note\": one short sentence when anything is not right, else an empty string.")
SCHEMA = object_schema({
    "read": {"type": "string", "enum": ["right", "minor", "wrong"]},
    "misleading": {"type": "boolean"},
    "filed": {"type": "string", "enum": ["right", "loose", "wrong"]},
    "target": {"type": "string", "enum": ["right", "wrong"]},
    "note": {"type": "string"}})


@dataclass
class QualityReport:
    run_id: str = ""
    gauges: dict[str, float] = field(default_factory=dict)
    sampled: int = 0
    graded: int = 0
    serious: int = 0
    rates: dict[str, float] = field(default_factory=dict)  # shares of the graded facts
    alarms: list[str] = field(default_factory=list)
    spent_usd: float = 0.0
    worst: list[dict[str, Any]] = field(default_factory=list)  # the serious facts, for a person


def is_serious(v: dict[str, Any]) -> bool:
    return bool(v["read"] == "wrong" or v["misleading"] or v["filed"] == "wrong"
                or v["target"] == "wrong")


def binomial_tail(k: int, n: int, p: float) -> float:
    """P(at least ``k`` of ``n``) at rate ``p``."""
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1))


def value_in_quote(value: float, quote: str) -> bool:
    """Whether the quote holds the number, as digits (thousands separators allowed) or a word."""
    words = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
             "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "once": 1, "twice": 2, "single": 1}
    text = quote.replace("\\", "")
    found = {float(m.replace(",", "")) for m in re.findall(r"\d[\d,]*(?:\.\d+)?", text)}
    found |= {float(n) for w, n in words.items() if re.search(rf"\b{w}\b", text, re.IGNORECASE)}
    for word, factor in (("thousand", 1e3), ("million", 1e6), ("billion", 1e9), ("k", 1e3)):
        found |= {float(m) * factor for m in
                  re.findall(rf"(\d+(?:\.\d+)?)\s?{word}\b", text, re.IGNORECASE)}
    return any(math.isclose(value, f, rel_tol=1e-6) for f in found)


async def gauges(conn: psycopg.AsyncConnection, since: Any) -> dict[str, float]:
    """Shares over the v3 claims and extractions written after ``since`` (none: no claims)."""
    cur = await conn.execute(
        "SELECT count(*), count(*) FILTER (WHERE support = 'not_supported'),"
        " count(*) FILTER (WHERE dimension_id IS NULL),"
        " count(*) FILTER (WHERE target_raw IS NOT NULL),"
        " count(*) FILTER (WHERE target_raw IS NOT NULL AND target_id IS NULL)"
        " FROM raw_claims WHERE prompt_version LIKE %s AND created_at > %s",
        (PROMPT_FAMILY, since))
    n, negative, unfiled, targets, unknown = (await cur.fetchone())  # type: ignore[misc]
    out: dict[str, float] = {"claims": float(n)}
    if not n:
        return out
    cur = await conn.execute(
        "SELECT value, evidence_quote FROM raw_claims WHERE prompt_version LIKE %s"
        " AND created_at > %s AND value IS NOT NULL", (PROMPT_FAMILY, since))
    values = [(float(v), str(q)) for v, q in await cur.fetchall()]
    cur = await conn.execute(
        "SELECT (SELECT count(*) FROM rejected_claims WHERE created_at > %(s)s),"
        " (SELECT count(*) FROM extractions WHERE status = 'done' AND created_at > %(s)s),"
        " (SELECT count(*) FROM extractions WHERE status = 'done' AND created_at > %(s)s"
        "  AND n_claims = 0),"
        " (SELECT coalesce(max(k), 0) FROM (SELECT count(*) AS k FROM raw_claims"
        "  WHERE prompt_version LIKE %(f)s AND created_at > %(s)s AND dimension_method = 'llm'"
        "  GROUP BY lower(capability_raw), dimension_id) p)", {"s": since, "f": PROMPT_FAMILY})
    rejected, chunks, empty, largest = (await cur.fetchone())  # type: ignore[misc]
    out |= {"not_supported": negative / n, "unfiled": unfiled / n,
            "rejected_by_gate": rejected / (n + rejected), "largest_phrase": largest / n}
    if targets:
        out["target_unknown"] = unknown / targets
    if values:
        out["value_not_in_quote"] = sum(not value_in_quote(v, q) for v, q in values) / len(values)
    if chunks:
        out |= {"empty_chunks": empty / chunks, "claims_per_chunk": n / chunks}
    return out


async def sample(conn: psycopg.AsyncConnection, run_id: str, since: Any, *, new: int,
                 old: int) -> dict[str, str]:
    """claim id -> "new" | "old": random published facts; old ones fill up a short week."""
    picked: dict[str, str] = {}
    for stratum, want, op in (("new", new, ">"), ("old", old, "<=")):
        if stratum == "old":
            want += new - len(picked)
        cur = await conn.execute(
            "SELECT c.claim_id::text FROM capabilities c JOIN raw_claims r USING (claim_id)"
            f" WHERE r.created_at {op} %s AND c.taxonomy_version = (SELECT value FROM"
            " taxonomy_meta WHERE key = 'taxonomy_version')"
            " ORDER BY md5(c.claim_id::text || %s) LIMIT %s", (since, run_id, want))
        picked |= {str(r[0]): stratum for r in await cur.fetchall()}
    return picked


async def _items(conn: psycopg.AsyncConnection, run_id: str, picked: dict[str, str],
                 settings: VendorkbSettings) -> list[llm_batch.Item]:
    from vendorkb.mcp_server import format_fact  # the text an agent gets

    facts = await capabilities.by_id(conn, list(picked))
    cur = await conn.execute(
        "SELECT r.claim_id::text, ch.text, d.name, d.definition FROM raw_claims r"
        " JOIN chunks ch USING (chunk_id) JOIN dimensions d ON d.dimension_id = r.dimension_id"
        " WHERE r.claim_id = ANY(%s::uuid[])", (list(picked),))
    context = {str(r[0]): r[1:] for r in await cur.fetchall()}
    items = []
    for f in facts:
        section, name, definition = context[f.claim_id]
        shown = format_fact(1, f)
        user = (f"<fact>\n{shown}\n</fact>\n\nDimension {f.dimension_id} ({name}): {definition}\n\n"
                f"<page_section>\n{section}\n</page_section>")
        items.append(llm_batch.Item(
            f"{run_id[:8]}-{f.claim_id}",
            build_request(backend="anthropic", model=settings.quality_model, max_tokens=MAX_TOKENS,
                          system=SYSTEM, user=user, schema=SCHEMA, name="quality",
                          effort=settings.quality_effort),
            {"run_id": run_id, "claim_id": f.claim_id, "stratum": picked[f.claim_id],
             "shown": shown}))
    return items


def _handler(conn: psycopg.AsyncConnection) -> llm_batch.Handler:
    async def handle(result: llm_batch.Result) -> str | None:
        try:
            v = json.loads(result.text or "")
            serious = is_serious(v)
        except (ValueError, KeyError, TypeError) as e:
            return f"unusable reply: {type(e).__name__}"
        p = result.payload
        await conn.execute(
            "INSERT INTO quality_facts (run_id, claim_id, stratum, shown, verdict, serious)"
            " VALUES (%s, %s, %s, %s, %s, %s) ON CONFLICT (run_id, claim_id) DO NOTHING",
            (p["run_id"], p["claim_id"], p["stratum"], p["shown"], json.dumps(v), serious))
        return None
    return handle


def alarms(now: dict[str, float], graded: dict[str, tuple[int, int]],
           earlier: list[dict[str, Any]]) -> list[str]:
    """What is worth a look. ``graded``: stratum -> (serious, graded) of this run; ``earlier``:
    the runs before it, newest first, each {"gauges": ..., "graded": ..., "serious": ...}."""
    out = []
    past = earlier[:HISTORY]
    n_past = sum(r["graded"] for r in past)
    rate = (max(sum(r["serious"] for r in past) / n_past, 0.02) if n_past >= MIN_GRADED
            else BASELINE)
    k, n = (sum(x[i] for x in graded.values()) for i in (0, 1))
    for name, (bad, of) in {**graded, "all": (k, n)}.items():
        if of and binomial_tail(bad, of, rate) < P_ALARM:
            out.append(f"{bad} of {of} graded facts ({name}) are seriously wrong; {rate:.0%} was"
                       " usual")
    recent, before = past[:POOL - 1], past[POOL - 1:]
    n_before = sum(r["graded"] for r in before)
    if len(recent) == POOL - 1 and n_before >= MIN_GRADED:
        usual = max(sum(r["serious"] for r in before) / n_before, 0.02)
        bad, of = k + sum(r["serious"] for r in recent), n + sum(r["graded"] for r in recent)
        if binomial_tail(bad, of, usual) < P_ALARM:
            out.append(f"{bad} of {of} graded facts over the last {POOL} runs are seriously wrong;"
                       f" {usual:.0%} was usual before")
    if now.get("claims", 0) >= MIN_CLAIMS:
        for gauge, floor in GAUGE_FLOOR.items():
            history = [r["gauges"][gauge] for r in past if gauge in r["gauges"]
                       and r["gauges"].get("claims", 0) >= MIN_CLAIMS]
            if gauge not in now or len(history) < MIN_RUNS:
                continue
            mean = statistics.fmean(history)
            if abs(now[gauge] - mean) > max(floor, 3 * statistics.stdev(history)):
                out.append(f"{gauge} is {now[gauge]:.1%} of the new claims; {mean:.1%} was usual")
    return out


async def _earlier(conn: psycopg.AsyncConnection) -> list[dict[str, Any]]:
    cur = await conn.execute(
        "SELECT gauges, graded, serious FROM quality_runs WHERE ended_at IS NOT NULL"
        " ORDER BY started_at DESC LIMIT %s", (HISTORY,))
    return [{"gauges": g, "graded": n, "serious": k} for g, n, k in await cur.fetchall()]


async def run(conn: psycopg.AsyncConnection, *, client: Any, settings: VendorkbSettings,
              new: int, old: int, max_usd: float, poll_seconds: float = 30.0) -> QualityReport:
    """Measure, grade (``new + old`` facts, none at 0), compare, store. The grading batch's spend
    is reserved under ``max_usd``."""
    report = QualityReport(run_id=str(uuid.uuid4()))
    earlier = await _earlier(conn)
    cur = await conn.execute(
        "SELECT coalesce((SELECT max(started_at) FROM quality_runs WHERE ended_at IS NOT NULL),"
        " now() - make_interval(days => %s))", (FIRST_WINDOW_DAYS,))
    since = (await cur.fetchone())[0]  # type: ignore[index]
    report.gauges = await gauges(conn, since)
    await conn.execute("INSERT INTO quality_runs (run_id, taxonomy_version, gauges)"
                       " VALUES (%s, %s, %s)", (report.run_id, await current_version(conn),
                                                json.dumps(report.gauges)))
    batch = llm_batch.BatchReport()
    if new + old:
        price = price_per_mtok(settings.quality_model)  # never the EXTRACT_PRICE_* override
        picked = await sample(conn, report.run_id, since, new=new, old=old)
        report.sampled = len(picked)
        await llm_batch.submit(conn, client, kind=KIND, model=settings.quality_model,
                               items=await _items(conn, report.run_id, picked, settings),
                               price=price, max_usd=max_usd, report=batch)
        await llm_batch.wait_ended(conn, client, (KIND,), poll_seconds=poll_seconds)
        await llm_batch.collect(conn, client, kind=KIND, price=price, handle=_handler(conn),
                                report=batch)
    report.spent_usd = batch.spent_usd
    cur = await conn.execute(
        "SELECT stratum, claim_id::text, shown, verdict, serious FROM quality_facts"
        " WHERE run_id = %s ORDER BY claim_id", (report.run_id,))
    rows = await cur.fetchall()
    graded: dict[str, tuple[int, int]] = {}
    for stratum, _, _, _, serious in rows:
        k, n = graded.get(stratum, (0, 0))
        graded[stratum] = (k + int(serious), n + 1)
    report.graded, report.serious = len(rows), sum(int(r[4]) for r in rows)
    if rows:
        verdicts = [r[3] for r in rows]
        report.rates = {
            "serious": report.serious / len(rows),
            "read_wrong": sum(v["read"] == "wrong" for v in verdicts) / len(rows),
            "misleading": sum(bool(v["misleading"]) for v in verdicts) / len(rows),
            "filed_wrong": sum(v["filed"] == "wrong" for v in verdicts) / len(rows),
            "filed_loose": sum(v["filed"] == "loose" for v in verdicts) / len(rows),
            "target_wrong": sum(v["target"] == "wrong" for v in verdicts) / len(rows),
            **{f"serious_{s}": k / n for s, (k, n) in graded.items()}}
        report.worst = [{"claim_id": c, "shown": shown.splitlines()[0], **v}
                        for _, c, shown, v, serious in rows if serious][:20]
    report.alarms = alarms(report.gauges, graded, earlier)
    if report.graded < 0.8 * report.sampled:
        report.alarms.append(f"only {report.graded} of {report.sampled} sampled facts were graded")
    await conn.execute(
        "UPDATE quality_runs SET ended_at = now(), sampled = %s, graded = %s, serious = %s,"
        " rates = %s, alarms = %s, cost_usd = %s WHERE run_id = %s",
        (report.sampled, report.graded, report.serious, json.dumps(report.rates), report.alarms,
         report.spent_usd, report.run_id))
    log.info("quality: %s", report)
    return report
