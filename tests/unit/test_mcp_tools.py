"""The MCP tools (mcp_server) through an in-process client, over a fake backend."""
import json
from pathlib import Path

import pytest
from mcp import Client

from vendorkb import mcp_server as ms
from vendorkb.answer import citation
from vendorkb.search import Hit, SearchResult
from vendorkb.taxonomy import load
from vendorkb.taxonomy.capabilities import CapResult, Conflict, Fact
from vendorkb.topics import Cell, Grid, render_grid

SHIPPED = Path(__file__).parent.parent.parent / "taxonomy" / "taxonomy.yaml"


@pytest.fixture(scope="module")
def ransomware() -> load.Topic:
    """The shipped taxonomy's ransomware protection topic."""
    [topic] = load.validate(load.read_doc(SHIPPED)).topics
    return topic


def _fact(**kw) -> Fact:
    base = dict(claim_id="c1", vendor="Examplevendor", product="Example Backup",
                offering_id=None, edition_id=None, dimension_id="security.immutability",
                dimension_family="security", class_id="cloud.database", target_id="aws.rds",
                variant_id=None, object_type_id=None, kind="capability", support="supported",
                availability="unstated", default_state=None, value=None, unit=None, bound=None,
                conditions=None, scope="product", conflict_group=None, is_current=True,
                capability_raw="immutable snapshots", target_raw="Amazon RDS",
                evidence_quote="Snapshots of  RDS\ninstances are immutable", chunk_id="k1",
                url="https://docs.example/rds", title="Protecting RDS",
                doc_version="2026-11-01T00:00:00+00:00", taxonomy_version="2-abc",
                evidence_superseded=False, section_path=[], target_scope=None,
                offering_raw=None, edition_raw=None, extent=None)
    return Fact(**{**base, **kw})


def _hit(n: int, text: str = "Passage text.", superseded: bool = False) -> Hit:
    return Hit(chunk_id=f"k{n}", doc_id=f"d{n}", text=text, section_path=["Guide", "RDS"],
               vendor="Examplevendor", product="Example Backup", title=f"Page {n}",
               url=f"https://docs.example/{n}", rrf_rank=n, rerank_score=0.9,
               superseded=superseded)


GONE = "75f519a8-0000-0000-0000-000000000000"  # a well-formed id no chunk has


class FakeBackend:
    def __init__(self, *, caps=None, hits=None, answer=None, fail=None, topics=(),
                 evidence=None):
        self.calls: list[tuple] = []
        self.caps = caps or CapResult()  # or a function of the filter
        self.known_topics = list(topics)
        self.hits = hits or []
        self._answer = answer or {}
        self._evidence = evidence or {}
        self.fail = fail

    async def vendors(self):
        return [{"vendor": "Examplevendor", "documents": 3, "capability_facts": 7,
                 "products": [{"product": "Example Backup", "documents": 3}]}]

    async def dimensions(self, query, family, limit):
        self.calls.append(("dimensions", query, family, limit))
        return [{"id": "security.immutability", "family": "security", "name": "Immutability",
                 "definition": "Copies that cannot be changed.", "applies_to": None,
                 "value_unit": None, "aliases": ["immutable backups"]}]

    async def targets(self, query, limit):
        self.calls.append(("targets", query, limit))
        return [{"id": "aws.rds", "name": "Amazon RDS", "class": "cloud.database",
                 "parent": None, "aliases": ["RDS"]}]

    async def capabilities(self, f, limit):
        self.calls.append(("capabilities", f, limit))
        if self.fail:
            raise self.fail
        return self.caps(f) if callable(self.caps) else self.caps

    async def capabilities_many(self, filters, limit):
        self.calls.append(("capabilities_many", filters, limit))
        if self.fail:
            raise self.fail
        out = []
        for f in filters:
            out.append(self.caps(f) if callable(self.caps) else self.caps)
            if out[-1].unresolved:  # like DbBackend: the rest would fail the same way
                break
        return out

    async def topics(self):
        self.calls.append(("topics",))
        return self.known_topics

    async def search(self, query, vendor, product, k):
        self.calls.append(("search", query, vendor, product, k))
        return SearchResult(self.hits, True)

    async def section(self, chunk_id, expand):
        self.calls.append(("section", chunk_id, expand))
        if expand == "page":
            if chunk_id == "old":
                return [_hit(1, "Old one.", True), _hit(2, "Old two.", True)]
            return [_hit(n, c * size) for n, c, size in
                    ((1, "a", 9_000), (2, "b", 9_000), (3, "c", 25_000), (4, "d", 100))] \
                if chunk_id == "k2" else []
        if chunk_id == "old":  # a chunk of an earlier version of its page
            return [_hit(1, "Before.", True), _hit(2, "The chunk.", True)]
        return [_hit(1, "Before."), _hit(2, "The chunk."), _hit(3, "After.")] \
            if chunk_id == "k2" else []

    async def answer(self, question):
        self.calls.append(("answer", question))
        return self._answer

    async def evidence(self, question):
        self.calls.append(("evidence", question))
        if self.fail:
            raise self.fail
        return self._evidence


async def test_the_tools_are_listed_read_only():
    async with Client(ms.build_server(FakeBackend())) as c:
        tools = {t.name: t for t in (await c.list_tools()).tools}
    assert set(tools) == {"list_vendors", "list_dimensions", "list_targets",
                          "query_capabilities", "search_docs", "read_section",
                          "read_document", "answer_question", "gather_evidence"}
    assert all(t.annotations.read_only_hint for t in tools.values())
    caps = tools["query_capabilities"]
    assert "topic" in caps.input_schema["properties"]
    assert "`topic`" in caps.description and "grouped by aspect" in caps.description
    assert "exclusive with `dimension`" in caps.description
    assert "topic" in tools["list_dimensions"].description
    # BACKLOG 39: an agent's added instructions change what is retrieved
    ask = tools["answer_question"]
    assert ask.input_schema["properties"]["question"]["description"] == ms.VERBATIM
    assert "word for word" in ms.VERBATIM and "word for word" in ask.description
    assert "word for word" in ms.INSTRUCTIONS


async def test_query_capabilities_cites_every_fact():
    caps = CapResult(
        facts=[_fact(), _fact(claim_id="c2", support="partial", value=35, unit="days",
                              bound="max", conditions="Enterprise edition", is_current=False,
                              conflict_group="g1")],
        product_wide=[_fact(claim_id="c3", target_id=None, dimension_id="retention.maximum")],
        conflicts=[Conflict("g1", [_fact(claim_id="c2"), _fact(claim_id="c9")], size=7)])
    backend = FakeBackend(caps=caps)
    async with Client(ms.build_server(backend)) as c:
        r = await c.call_tool("query_capabilities", {"dimension": "immutability",
                                                     "target": "RDS"})
    assert not r.is_error
    text = r.content[0].text
    assert "[1] Examplevendor · Example Backup | security.immutability | aws.rds | SUPPORTED" \
        in text
    assert 'quote: "Snapshots of RDS instances are immutable"' in text  # whitespace collapsed
    assert "source: Protecting RDS — https://docs.example/rds (chunk k1;" in text
    assert "value max 35 days; conditions: Enterprise edition" in text
    assert "a page fetched later says otherwise" in text
    assert "    claim: immutable snapshots\n" in text
    assert "Product-wide facts (no specific workload): 1" in text and "[3]" in text
    assert "1 conflict group(s)" in text
    assert r.structured_content["facts_total"] == 2
    assert r.structured_content["conflicts"] == [{"conflict_group": "g1", "size": 7,
                                                  "claim_ids": ["c2", "c9"]}]
    [(_, f, limit)] = backend.calls
    assert limit == 20
    assert (f.dimension, f.target, f.vendor) == ("immutability", "RDS", None)


async def test_long_quotes_are_trimmed_in_the_text_only():
    long = "x" * (ms.QUOTE_SHOWN + 100)
    async with Client(ms.build_server(FakeBackend(caps=CapResult(
            facts=[_fact(evidence_quote=long)])))) as c:
        r = await c.call_tool("query_capabilities", {"vendor": "Examplevendor"})
    assert f'quote: "{"x" * ms.QUOTE_SHOWN} […]"' in r.content[0].text
    assert r.structured_content["facts"][0]["evidence_quote"] == long


async def test_unresolved_targets_show_the_documentation_wording():
    caps = CapResult(unresolved_target=[_fact(target_id=None, scope="target_unmapped",
                                              target_raw="Lotus Notes", support="not_supported")])
    async with Client(ms.build_server(FakeBackend(caps=caps))) as c:
        r = await c.call_tool("query_capabilities", {"vendor": "Examplevendor"})
    text = r.content[0].text
    assert "Facts about a workload the taxonomy does not list" in text
    assert '| "Lotus Notes" (not in the taxonomy) | NOT_SUPPORTED' in text
    assert r.structured_content["unresolved_target_total"] == 1


def test_superseded_fact_is_marked():
    marked = ms.format_fact(1, _fact(evidence_superseded=True))
    assert "from an earlier version of the page" in marked
    assert "(chunk k1;" in marked and "https://docs.example/rds" in marked
    assert "earlier version" not in ms.format_fact(1, _fact())


def test_superseded_fact_does_not_claim_a_newer_document_contradicts_it():
    # not current because its page was re-synced, not because another document disagrees
    text = ms.format_fact(1, _fact(evidence_superseded=True, is_current=False))
    assert "from an earlier version of the page" in text
    assert "says otherwise" not in text
    # an older row of its key mostly agrees with the newest one: only a conflict is worth the note
    assert "says otherwise" not in ms.format_fact(1, _fact(is_current=False))
    assert "a page fetched later says otherwise" in ms.format_fact(
        1, _fact(is_current=False, conflict_group="g1"))


def test_a_negative_says_what_it_denies_and_what_stands_against_it():
    text = ms.format_fact(1, _fact(support="not_supported", capability_raw="backup",
                                   target_scope="Shared with me items", supported_beside=12))
    assert ('claim: backup — for "Shared with me items" — NOT supported; this denies only what this'
            " line says, while 12 other facts say supported under the same dimension and target"
            in text)
    alone = ms.format_fact(1, _fact(support="not_supported", supported_beside=0))
    assert "this denies only what this line says\n" in alone


def test_a_fact_shows_wordings_the_taxonomy_does_not_know():
    text = ms.format_fact(1, _fact(offering_raw="Express", edition_raw="Gold",
                                   quote_heading="Before you begin"))
    assert 'claim: immutable snapshots — in "Express" — edition "Gold"' in text
    assert 'quote (under "Before you begin"): "Snapshots' in text
    known = ms.format_fact(1, _fact(offering_raw="Express", offering_id="ex.express"))
    assert 'in "Express"' not in known  # the header names it


def test_a_vendor_whose_example_is_a_negative_says_what_is_denied():
    line = ms._vendor_example("Acme", 3, _fact(support="not_supported", capability_raw="backup",
                                               target_scope="public folders",
                                               supported_beside=4))
    assert ('NOT_SUPPORTED | aws.rds | backup for "public folders" (but 4 supported under the same'
            ' heading) — "Snapshots') in line


def test_a_cut_result_names_every_vendor_with_its_count():
    # the query cut the group: its per-vendor counts name vendors the sample does not show
    examples = {v: _fact(claim_id=f"e{v}", vendor=v, evidence_quote=f"{v} does it. " * 20)
                for v in ("Bravo", "Acme")}
    res = CapResult(facts=[_fact(claim_id="c1", vendor="Acme")],
                    totals={"facts": 7, "product_level": 0, "product_wide": 0},
                    vendor_totals={"facts": {"Bravo": 4, "Acme": 2, "Zulu": 1}},
                    vendor_examples={"facts": examples})
    text, structured = ms.format_capabilities(res, limit=1)
    lines = text.splitlines()
    assert lines[0] == "Facts: 7 (first 1 shown)"
    assert lines[1].startswith("Vendors with these facts (3), each with its count and one example")
    # each vendor in count order, with its example as a citation (quote cut short)
    assert lines[2].startswith('- Bravo (4): SUPPORTED | aws.rds — "Bravo does it.')
    assert "[…]" in lines[2] and "https://" in lines[2] and "(chunk " in lines[2]
    assert lines[3].startswith("- Acme (2): ") and lines[4] == "- Zulu (1)"  # no example given
    assert lines[5] == "1 of these facts in full:"
    assert structured["facts_vendors"] == {"Bravo": 4, "Acme": 2, "Zulu": 1}
    assert set(structured["facts_vendor_examples"]) == {"Bravo", "Acme"}
    # a group the formatter cuts (product-wide shows at most WIDE_SHOWN) counts its own rows
    wide = [_fact(claim_id=f"w{i}", vendor="Bravo" if i % 3 else "Acme", scope="product_wide")
            for i in range(ms.WIDE_SHOWN + 2)]
    text, structured = ms.format_capabilities(
        CapResult(product_wide=wide, totals={"product_wide": len(wide)}), limit=50)
    assert structured["product_wide_vendors"] == {"Bravo": 8, "Acme": 4}
    # an uncut result lists no vendors
    text, structured = ms.format_capabilities(
        CapResult(facts=[_fact()], totals={"facts": 1}), limit=5)
    assert "Vendors with these facts" not in text and "facts_vendors" not in structured


async def test_query_capabilities_takes_support_and_availability_in_any_case():
    backend = FakeBackend(caps=CapResult(facts=[_fact()], totals={"facts": 1}))
    async with Client(ms.build_server(backend)) as c:
        # the results print support in capitals, and agents copy it back
        for given, want in (("SUPPORTED", "supported"), ("Not Supported", "not_supported"),
                            ("not-supported", "not_supported"), (" partial ", "partial")):
            await c.call_tool("query_capabilities", {"vendor": "x", "support": given})
            assert backend.calls[-1][1].support == want
        await c.call_tool("query_capabilities", {"vendor": "x", "availability": "General-Available"})
        assert backend.calls[-1][1].availability == "general_available"
        r = await c.call_tool("query_capabilities", {"vendor": "x", "support": "yes"})
    assert r.is_error and "not one of supported, partial, not_supported, unclear" in \
        r.content[0].text


async def test_query_capabilities_query_narrows_other_filters():
    backend = FakeBackend(caps=CapResult(facts=[_fact()], totals={"facts": 1}))
    async with Client(ms.build_server(backend)) as c:
        await c.call_tool("query_capabilities", {"dimension": "operations.reports",
                                                 "query": " schedule email "})
        assert backend.calls[-1][1].text == "schedule email"
        await c.call_tool("query_capabilities", {"dimension": "operations.reports"})
        assert backend.calls[-1][1].text is None
        n = len(backend.calls)
        r = await c.call_tool("query_capabilities", {"query": "legal hold"})  # alone: refused
    assert r.is_error and "narrows other filters" in r.content[0].text
    assert len(backend.calls) == n


async def test_query_capabilities_limit_and_hint():
    # the backend already returns at most `limit` rows per group; totals keep the full counts
    capped = CapResult(facts=[_fact(claim_id=f"c{i}") for i in range(2)],
                       totals={"facts": 5000, "product_level": 0, "product_wide": 0})
    backend = FakeBackend(caps=capped)
    async with Client(ms.build_server(backend)) as c:
        r = await c.call_tool("query_capabilities", {"vendor": "Examplevendor", "limit": 2})
    assert "Facts: 5000 (first 2 shown)" in r.content[0].text
    assert len(r.structured_content["facts"]) == 2
    assert r.structured_content["facts_total"] == 5000 and backend.calls[-1][2] == 2
    empty =CapResult(hint="no fact for target 'tape'; search the documentation instead")
    async with Client(ms.build_server(FakeBackend(caps=empty))) as c:
        r = await c.call_tool("query_capabilities", {"target": "tape"})
    assert r.content[0].text.startswith("No facts. no fact for target 'tape'")


async def test_query_capabilities_needs_a_filter_and_reports_failures():
    backend = FakeBackend(fail=RuntimeError("db down"))
    async with Client(ms.build_server(backend)) as c:
        r = await c.call_tool("query_capabilities", {})
        assert r.is_error and "at least one filter" in r.content[0].text
        assert "or topic" in r.content[0].text
        assert backend.calls == []
        r = await c.call_tool("query_capabilities", {"dimension": "x"})
        assert r.is_error and "RuntimeError: db down" in r.content[0].text


async def test_query_capabilities_takes_one_vendor_or_several():
    backend = FakeBackend(caps=CapResult(facts=[_fact()]))
    async with Client(ms.build_server(backend)) as c:
        r = await c.call_tool("query_capabilities", {"vendor": ["Examplevendor", " Other "],
                                                     "dimension": "immutability"})
        assert not r.is_error
        await c.call_tool("query_capabilities", {"vendor": "Examplevendor"})
        await c.call_tool("query_capabilities", {"vendor": [], "dimension": "immutability"})
    assert [call[1].vendor for call in backend.calls] == [
        ("Examplevendor", "Other"), ("Examplevendor",), None]


async def test_a_result_section_named_as_the_target_is_ignored_with_a_note():
    backend = FakeBackend(caps=CapResult(facts=[_fact()]))
    async with Client(ms.build_server(backend)) as c:
        r = await c.call_tool("query_capabilities", {"target": "product-wide",
                                                     "dimension": "immutability"})
        assert not r.is_error
        assert r.content[0].text.startswith("Note: 'product-wide' is a section of the results")
        assert backend.calls[-1][1].target is None
        assert "section of the results" in r.structured_content["note"]
        # with nothing else to filter on, it is the usual missing-filter error, explained
        r = await c.call_tool("query_capabilities", {"target": "Product wide"})
        assert r.is_error and "section of the results" in r.content[0].text
        assert "at least one filter" in r.content[0].text
    assert len(backend.calls) == 1


async def test_search_docs_and_read_section():
    backend = FakeBackend(hits=[_hit(1), _hit(2, "x" * (ms.PASSAGE_CHARS + 50))])
    async with Client(ms.build_server(backend)) as c:
        r = await c.call_tool("search_docs", {"query": "rds immutability",
                                              "vendor": ["Examplevendor"], "k": 99})
        text = r.content[0].text
        assert "[1] Examplevendor · Example Backup — Page 1 › Guide › RDS" in text
        assert "source: https://docs.example/1 (chunk k1)" in text
        assert text.endswith(" […] (read_section k2 for the rest)")  # trimmed in the text only
        assert len(r.structured_content["hits"][1]["text"]) == ms.PASSAGE_CHARS + 50
        assert backend.calls[-1] == ("search", "rds immutability", ["Examplevendor"], None,
                                     ms.MAX_K)
        r = await c.call_tool("read_section", {"chunk_id": "k2"})
        assert "Before.\n\nThe chunk.\n\nAfter." in r.content[0].text
        assert backend.calls[-1] == ("section", "k2", "1")
        assert "earlier version" not in r.content[0].text
        assert [x["superseded"] for x in r.structured_content["chunks"]] == [False] * 3
        r = await c.call_tool("read_section", {"chunk_id": GONE})
        assert r.is_error and "search again" in r.content[0].text


async def test_read_section_of_an_earlier_version_says_so():
    async with Client(ms.build_server(FakeBackend())) as c:
        r = await c.call_tool("read_section", {"chunk_id": "old"})
    assert not r.is_error
    assert "source: https://docs.example/1 (from an earlier version of the page)" \
        in r.content[0].text
    assert "Before.\n\nThe chunk." in r.content[0].text
    assert [x["superseded"] for x in r.structured_content["chunks"]] == [True, True]


async def test_answer_question_lists_its_sources():
    out = {"answer": "Snapshots are immutable [1].", "shape": "single", "scope": {},
           "uncited": False, "error": None,
           "citations": [{"marker": 1, "chunk_id": "k1", "url": "https://docs.example/1",
                          "title": "Page 1", "section_path": ["Guide"], "text": "..."}]}
    async with Client(ms.build_server(FakeBackend(answer=out))) as c:
        r = await c.call_tool("answer_question", {"question": "Is RDS immutable?"})
    # the chunk id is in the text: the agent's way to read_document a cited page
    assert r.content[0].text == ("Snapshots are immutable [1].\n\nSources:\n"
                                 "[1] Page 1 — https://docs.example/1 (chunk k1)")
    assert r.structured_content["citations"][0]["chunk_id"] == "k1"
    assert "text" not in r.structured_content["citations"][0]
    assert "citations_total" not in r.structured_content  # a grid answer's key only


async def test_answer_question_logs_the_question_as_sent(caplog):
    """BACKLOG 39: the agent rewrites the user's question; the log is the only record of it."""
    out = {"answer": "Yes [1].", "shape": "comparison", "topic": "ransomware_protection",
           "retrieved": 7, "scope": {}, "uncited": False, "error": None,
           "citations": [{"marker": 1, "chunk_id": "k1", "url": None, "title": "P",
                          "section_path": [], "text": "..."}]}
    with caplog.at_level("INFO", logger="vendorkb.mcp_server"):
        async with Client(ms.build_server(FakeBackend(answer=out))) as c:
            await c.call_tool("answer_question", {"question": "Compare A and B\nplease"})
    line = next(r.getMessage() for r in caplog.records if "answer_question" in r.getMessage())
    assert line.startswith('answer_question {"key": "main", "question": "Compare A and B\\nplease", "shape": '
                           '"comparison", "topic": "ransomware_protection", "retrieved": 7, '
                           '"citations": 1, "seconds": ')
    assert isinstance(json.loads(line.split(" ", 1)[1])["seconds"], float)  # BACKLOG 35


def _grid_answer(topic: load.Topic) -> dict:
    """An answer_question envelope for a grid of 30 vendors by the topic's aspects, one cell
    short of full (239 cells), its pages long URLs, two cells to a page."""
    vendors = [f"Vendor {n:02d}" for n in range(30)]
    cells = {}
    for n, (vendor, aspect) in enumerate((v, a) for v in vendors for a in topic.aspects):
        url = (f"https://help.example-vendor-documentation.com/en-us/{vendor.replace(' ', '-')}"
               f"/backup/security/topic-{n // 2}.html")
        hit = Hit(chunk_id=f"k{n}", doc_id=f"d{n}", text="t", section_path=[], vendor=vendor,
                  product="P", title=f"A rather long page title, number {n}", url=url,
                  rrf_rank=0, rerank_score=None)
        cells[(vendor, aspect.id)] = Cell("supported", hit, False)
    del cells[(vendors[-1], topic.aspects[-1].id)]
    grid = Grid(vendors=vendors, cells=cells, facts_as_of=None, no_fact=[])
    table, hits = render_grid(grid, topic)
    return {"answer": f"Thirty vendors have facts for every aspect.\n\n{table}",
            "shape": "enumeration", "topic": topic.id, "scope": {}, "uncited": False,
            "error": None, "citations": [citation(n, h) for n, h in enumerate(hits, 1)]}


async def test_a_grid_answer_lists_each_page_once_within_a_cap(ransomware):
    out = _grid_answer(ransomware)
    assert len(out["citations"]) == 239
    async with Client(ms.build_server(FakeBackend(answer=out))) as c:
        r = await c.call_tool("answer_question", {"question": "Which vendors protect backups?"})
    text = r.content[0].text
    assert len(text) <= 14_000
    answer, sources = text.split("\n\nSources:\n")
    assert answer == out["answer"]
    assert len("Sources:\n" + sources) <= ms.GRID_SOURCES_CHARS == 8000
    *lines, more = sources.split("\n")
    # one line per page, all its markers, no title
    by_url: dict[str, list[dict]] = {}
    for c in out["citations"]:
        by_url.setdefault(c["url"], []).append(c)
    # each page with its first cited chunk, for read_document
    expected = [f"[{', '.join(str(c['marker']) for c in cs)}] {url} (chunk {cs[0]['chunk_id']})"
                for url, cs in by_url.items()]
    assert lines == expected[:len(lines)] and lines[0].startswith("[1, 2] https://")
    assert not any("page title" in line for line in lines)
    assert more == (f"… {len(expected) - len(lines)} more sources: query_capabilities("
                    f"topic=\"ransomware_protection\") lists the cited facts.")
    assert len(expected) - len(lines) > 0
    # the structured content: the first 60 citations, and how many there are
    assert [c["marker"] for c in r.structured_content["citations"]] == list(range(1, 61))
    assert r.structured_content["citations_total"] == 239


async def test_a_short_grid_answer_lists_every_page(ransomware):
    out = _grid_answer(ransomware)
    out["citations"] = out["citations"][:5]
    async with Client(ms.build_server(FakeBackend(answer=out))) as c:
        r = await c.call_tool("answer_question", {"question": "Which vendors protect backups?"})
    sources = r.content[0].text.split("\n\nSources:\n")[1].split("\n")
    # under the cap: every page, and no pointer line
    assert [line.split(" https://")[0] for line in sources] == ["[1, 2]", "[3, 4]", "[5]"]
    assert all(line.endswith(")") and "(chunk k" in line for line in sources)


@pytest.mark.parametrize("tool, args", [("list_dimensions", {"query": "immutable"}),
                                        ("list_targets", {"query": "rds"}),
                                        ("list_vendors", {})])
async def test_browse_tools(tool, args):
    async with Client(ms.build_server(FakeBackend())) as c:
        r = await c.call_tool(tool, args)
    assert not r.is_error
    text = r.content[0].text
    assert {"list_dimensions": "security.immutability — Immutability: Copies that cannot be"
                               " changed. (aliases: immutable backups)",
            "list_targets": "aws.rds — Amazon RDS [class cloud.database] (aliases: RDS)",
            "list_vendors": "Examplevendor — 3 documents, 7 capability facts; products:"
                            " Example Backup (3)"}[tool] == text


def _topic_call(backend: FakeBackend) -> tuple:
    """The one capabilities_many call of a topic query: (name, filters, limit)."""
    [call] = [c for c in backend.calls if c[0] == "capabilities_many"]
    assert not [c for c in backend.calls if c[0] == "capabilities"]
    return call


async def test_query_by_topic_groups_facts_by_aspect(ransomware):
    aspects = ransomware.aspects
    backend = FakeBackend(caps=CapResult(facts=[_fact()]), topics=[ransomware])
    async with Client(ms.build_server(backend)) as c:
        r = await c.call_tool("query_capabilities", {
            "topic": "ransomware protection", "vendor": "Examplevendor", "target": "RDS",
            "support": "supported", "offering": "enterprise", "limit": 20})
    assert not r.is_error
    _, filters, limit = _topic_call(backend)  # one call, every aspect's filter in order
    assert [f.dimension_ids for f in filters] == [a.dimensions for a in aspects]
    assert limit == max(1, 20 // len(aspects))
    for f in filters:
        assert (f.vendor, f.target, f.support, f.offering, f.dimension) == (
            ("Examplevendor",), "RDS", "supported", "enterprise", None)
    text = r.content[0].text
    assert [x for x in text.splitlines() if x.startswith("## ")] == [
        f"## {a.name}" for a in aspects]
    # one numbering across the aspects: every [N] points at one fact
    assert [f"[{n}] Examplevendor" in text for n in (1, len(aspects), len(aspects) + 1)] == [
        True, True, False]
    sc = r.structured_content
    assert sc["topic"] == ransomware.id
    assert [(a["id"], a["name"], tuple(a["dimensions"])) for a in sc["aspects"]] == [
        (a.id, a.name, a.dimensions) for a in aspects]
    assert all(a["facts_total"] == 1 and len(a["facts"]) == 1 for a in sc["aspects"])
    assert sc["aspects"][0]["facts"][0]["evidence_superseded"] is False


async def test_each_aspect_gets_at_least_one_fact(ransomware):
    backend = FakeBackend(topics=[ransomware])
    async with Client(ms.build_server(backend)) as c:
        await c.call_tool("query_capabilities", {"topic": "ransomware", "limit": 3})
    _, filters, limit = _topic_call(backend)
    assert (len(filters), limit) == (len(ransomware.aspects), 1)


async def test_an_aspect_without_facts_keeps_its_heading_and_claims_no_absence(ransomware):
    first = ransomware.aspects[0].dimensions

    def caps(f):
        if f.dimension_ids == first:
            return CapResult(facts=[_fact()])
        return CapResult(hint="No capability facts match. Search the document chunks")

    backend = FakeBackend(caps=caps, topics=[ransomware])
    async with Client(ms.build_server(backend)) as c:
        r = await c.call_tool("query_capabilities", {"topic": "ransomware",
                                                     "vendor": "Examplevendor"})
    assert not r.is_error
    text = r.content[0].text
    n = len(ransomware.aspects)
    assert [x for x in text.splitlines() if x.startswith("## ")] == [
        f"## {a.name}" for a in ransomware.aspects]
    assert text.count("No facts. No capability facts match. Search") == n - 1
    assert "not supported" not in text.lower() and "lacks" not in text
    assert [bool(a["facts"]) for a in r.structured_content["aspects"]] == [True] + [False] * (n - 1)


async def test_topic_resolves_by_id_name_trigger_and_separators(ransomware):
    backend = FakeBackend(topics=[ransomware])
    async with Client(ms.build_server(backend)) as c:
        for term in ("ransomware_protection", "Ransomware-Protection", "  RANSOMWARE  protection ",
                     "ransomware", "Cyber-Attack", "protection"):  # "protection": a whole word
            r = await c.call_tool("query_capabilities", {"topic": term})
            assert not r.is_error, term
            assert r.structured_content["topic"] == "ransomware_protection", term


async def test_topic_and_dimension_are_exclusive(ransomware):
    backend = FakeBackend(topics=[ransomware])
    async with Client(ms.build_server(backend)) as c:
        r = await c.call_tool("query_capabilities", {"topic": "ransomware",
                                                     "dimension": "immutability"})
    assert r.is_error
    assert "topic" in r.content[0].text and "dimension" in r.content[0].text
    assert backend.calls == []


def _no_dimension(f):
    """A fake capabilities result: the dimension filter names no taxonomy entity."""
    if f.dimension is not None:
        return CapResult(hint="No taxonomy entity matches", unresolved=[f"dimension {f.dimension!r}"])
    return CapResult(facts=[_fact()])


async def test_unknown_topic_lists_the_known_ones_and_the_matching_dimensions(ransomware):
    backend = FakeBackend(caps=_no_dimension, topics=[ransomware])
    async with Client(ms.build_server(backend)) as c:
        r = await c.call_tool("query_capabilities", {"topic": "tape drives"})
    assert r.is_error
    text = r.content[0].text
    assert "unknown topic 'tape drives', and no dimension has that id or alias" in text
    assert "ransomware_protection (Ransomware protection)" in text
    assert "Dimensions matching it: security.immutability (use one as dimension=...)" in text
    assert [c[0] for c in backend.calls] == ["topics", "capabilities", "dimensions"]
    assert backend.calls[1][1].dimension == "tape drives"
    assert backend.calls[2][1:3] == ("tape drives", None)


async def test_unknown_topic_without_matching_dimensions_points_to_list_dimensions(ransomware):
    backend = FakeBackend(caps=_no_dimension, topics=[ransomware])

    async def none(query, family, limit):
        return []
    backend.dimensions = none
    async with Client(ms.build_server(backend)) as c:
        r = await c.call_tool("query_capabilities", {"topic": "Government Cloud FedRAMP"})
    assert r.is_error and "list_dimensions(query=...) finds dimension ids" in r.content[0].text


async def test_a_topic_that_is_a_dimension_is_read_as_one(ransomware):
    """Agents pass "immutability" or "legal hold" as a topic (2026-12-03)."""
    backend = FakeBackend(caps=CapResult(facts=[_fact()]), topics=[ransomware])
    async with Client(ms.build_server(backend)) as c:
        r = await c.call_tool("query_capabilities", {"topic": " legal hold ", "vendor": "Examplevendor",
                                                     "limit": 5})
    assert not r.is_error
    [(_, f, limit)] = [c for c in backend.calls if c[0] == "capabilities"]
    assert (f.dimension, f.dimension_ids, f.vendor, limit) == (
        "legal hold", None, ("Examplevendor",), 5)
    text = r.content[0].text
    assert text.startswith("Note: 'legal hold' is not a topic (known topics: "
                           "ransomware_protection (Ransomware protection)), so it was read as "
                           "dimension.\n")
    assert "[1] Examplevendor" in text
    assert r.structured_content["note"].startswith("Note: 'legal hold' is not a topic")


async def test_a_topic_failure_is_reported(ransomware):
    backend = FakeBackend(topics=[ransomware], fail=RuntimeError("db down"))
    async with Client(ms.build_server(backend)) as c:
        r = await c.call_tool("query_capabilities", {"topic": "ransomware"})
    assert r.is_error and "RuntimeError: db down" in r.content[0].text


async def test_list_dimensions_shows_matching_topics(ransomware):
    backend = FakeBackend(topics=[ransomware])
    async with Client(ms.build_server(backend)) as c:
        r = await c.call_tool("list_dimensions", {"query": "ransomware"})
    assert not r.is_error
    text = r.content[0].text
    assert text.startswith("Topic ransomware_protection — Ransomware protection:\n- ")
    for a in ransomware.aspects:
        assert f"- {a.name}: {', '.join(a.dimensions)}\n" in text + "\n"
    # then the usual listing
    assert text.endswith("security.immutability — Immutability: Copies that cannot be changed."
                         " (aliases: immutable backups)")
    sc = r.structured_content
    assert [d["id"] for d in sc["dimensions"]] == ["security.immutability"]
    [t] = sc["topics"]
    assert (t["id"], t["name"]) == ("ransomware_protection", "Ransomware protection")
    assert [a["id"] for a in t["aspects"]] == [a.id for a in ransomware.aspects]
    assert ("dimensions", "ransomware", None, 25) in backend.calls


@pytest.mark.parametrize("args", [{}, {"query": "  "}, {"family": "security"},
                                  {"query": "retention"},
                                  {"query": "immutability"},  # an aspect's name, not the topic's
                                  {"query": "Air gap / isolated copies"}])
async def test_list_dimensions_without_a_topic_match_is_unchanged(ransomware, args):
    async with Client(ms.build_server(FakeBackend(topics=[ransomware]))) as c:
        r = await c.call_tool("list_dimensions", args)
    assert r.content[0].text == ("security.immutability — Immutability: Copies that cannot be"
                                 " changed. (aliases: immutable backups)")
    assert list(r.structured_content) == ["dimensions"]


async def test_an_aspect_name_does_not_resolve_a_topic(ransomware):
    backend = FakeBackend(caps=_no_dimension, topics=[ransomware])
    async with Client(ms.build_server(backend)) as c:
        r = await c.call_tool("query_capabilities", {"topic": "Immutability / WORM"})
    assert r.is_error and "unknown topic" in r.content[0].text
    assert not [c for c in backend.calls if c[0] == "capabilities_many"]


async def test_unresolved_filters_are_reported_once_and_the_other_aspects_do_not_run(ransomware):
    hint = "No taxonomy entity matches target 'tape' (by id or alias). Search the documents"
    backend = FakeBackend(caps=CapResult(hint=hint, unresolved=["target 'tape'"]),
                          topics=[ransomware])
    async with Client(ms.build_server(backend)) as c:
        r = await c.call_tool("query_capabilities", {"topic": "ransomware", "target": "tape"})
    assert not r.is_error
    assert r.content[0].text == f"No facts. {hint}"  # once, with no aspect headings
    sc = r.structured_content
    assert (sc["topic"], sc["aspects"], sc["hint"]) == ("ransomware_protection", [], hint)
    # the backend was asked for every aspect and stopped at the first result
    [(_, filters, _)] = [c for c in backend.calls if c[0] == "capabilities_many"]
    assert len(filters) == len(ransomware.aspects)


async def test_a_topic_without_aspects_does_not_divide_by_zero():
    empty = load.Topic("empty_topic", "Empty topic", ("empty",), ())
    backend = FakeBackend(topics=[empty])
    async with Client(ms.build_server(backend)) as c:
        r = await c.call_tool("query_capabilities", {"topic": "empty", "limit": 7})
    assert not r.is_error
    assert _topic_call(backend)[1:] == ([], 7)
    assert r.structured_content["aspects"] == []


async def test_a_topic_fact_on_an_earlier_page_version_is_marked(ransomware):
    caps = CapResult(facts=[_fact(evidence_superseded=True, is_current=False)])
    async with Client(ms.build_server(FakeBackend(caps=caps, topics=[ransomware]))) as c:
        r = await c.call_tool("query_capabilities", {"topic": "ransomware"})
    assert "(from an earlier version of the page)" in r.content[0].text
    assert r.structured_content["aspects"][0]["facts"][0]["evidence_superseded"] is True


def test_the_instructions_name_the_topic_route():
    text = " ".join(ms.INSTRUCTIONS.split())
    assert "query_capabilities(topic=...)" in text
    assert "list_dimensions with the subject shows the topic's aspects" in text


def test_the_instructions_make_gather_evidence_the_default():
    text = " ".join(ms.INSTRUCTIONS.split())
    assert "gather_evidence is the default" in text
    assert "never that the product lacks the feature" in text


async def test_read_document_parts_whole_chunks():
    async with Client(ms.build_server(FakeBackend())) as c:
        parts = [await c.call_tool("read_document", {"chunk_id": "k2", "part": n})
                 for n in (1, 2, 3)]
    assert [p.structured_content["parts"] for p in parts] == [3, 3, 3]
    assert [p.structured_content["chunk_ids"] for p in parts] == [["k1", "k2"], ["k3"], ["k4"]]
    first, second, third = (p.content[0].text for p in parts)
    assert "part 1 of 3" in first and "a" * 9_000 + "\n\n" + "b" * 9_000 in first
    assert "part 2 of 3" in second and "c" * 25_000 in second and "b" * 10 not in second
    assert "part 3 of 3" in third and third.endswith("d" * 100)
    assert first.startswith("Examplevendor · Example Backup — Page 1\nsource: https://docs.example/1")
    assert parts[0].structured_content["url"] == "https://docs.example/1"


@pytest.mark.parametrize("part", [0, 4])
async def test_read_document_out_of_range_part_names_the_range(part):
    async with Client(ms.build_server(FakeBackend())) as c:
        r = await c.call_tool("read_document", {"chunk_id": "k2", "part": part})
    assert r.is_error and "1-3" in r.content[0].text


async def test_read_document_marks_an_earlier_version():
    async with Client(ms.build_server(FakeBackend())) as c:
        r = await c.call_tool("read_document", {"chunk_id": "old"})
    assert not r.is_error and ms.EARLIER_VERSION in r.content[0].text
    assert "Old one.\n\nOld two." in r.content[0].text


async def test_read_document_unknown_chunk_is_an_error():
    async with Client(ms.build_server(FakeBackend())) as c:
        r = await c.call_tool("read_document", {"chunk_id": GONE})
    assert r.is_error and "search again" in r.content[0].text
    assert "copied whole" in r.content[0].text


@pytest.mark.parametrize("tool", ["read_section", "read_document"])
@pytest.mark.parametrize("chunk_id", ["31372347", "search:discover", "a2cbd7c3", ""])
async def test_an_id_that_is_not_a_chunk_id_says_so(tool, chunk_id):
    """Agents pass numbers, tool names and shortened ids (2026-12-03)."""
    async with Client(ms.build_server(FakeBackend())) as c:
        r = await c.call_tool(tool, {"chunk_id": chunk_id})
    assert r.is_error
    text = r.content[0].text
    assert f"{chunk_id!r} is not a chunk id: chunk ids are UUIDs" in text
    assert "copy one whole" in text and "failed" not in text


# --- gather_evidence: the passages without the answer model (BACKLOG 42) ----------------------

def _passage(n, vendor, text="Passage text.", aspect=None):
    return {**citation(n, _hit(n, text)), "vendor": vendor, "product": "Example Backup",
            "aspect": aspect, "rerank_score": 0.9}


def _evidence(passages, **kw):
    return {"query": "Which vendors support X?", "shape": "enumeration", "topic": None,
            "scope": {"vendors": [], "products": [], "relaxed": False}, "table": None,
            "not_found": [], "error": None, "rerank_ok": True, "retrieved": len(passages),
            "passages": passages, **kw}


async def test_gather_evidence_groups_an_enumeration_by_vendor():
    out = _evidence([_passage(1, "Alpha"), _passage(2, "Beta"), _passage(3, "Beta")],
                    vendors_checked=["Alpha", "Beta", "Gamma"], not_found=["Gamma"])
    backend = FakeBackend(evidence=out)
    async with Client(ms.build_server(backend)) as c:
        r = await c.call_tool("gather_evidence", {"question": "Which vendors support X?"})
    assert backend.calls == [("evidence", "Which vendors support X?")]
    assert r.content[0].text == (
        "Evidence for: Which vendors support X?\n"
        "Read as: a question about every vendor (3 checked). Part 1 of 1.\n\n"
        "## Alpha\n\n"
        "[1] Alpha · Example Backup — Page 1 › Guide › RDS\n"
        "    source: https://docs.example/1 (chunk k1)\nPassage text.\n\n"
        "## Beta\n\n"
        "[2] Beta · Example Backup — Page 2 › Guide › RDS\n"
        "    source: https://docs.example/2 (chunk k2)\nPassage text.\n\n"
        "[3] Beta · Example Backup — Page 3 › Guide › RDS\n"
        "    source: https://docs.example/3 (chunk k3)\nPassage text.\n\n"
        "No supporting passage found for: Gamma.\n\n" + ms.EVIDENCE_RULES)
    sc = r.structured_content
    assert sc["part"] == 1 and sc["parts"] == 1 and sc["shape"] == "enumeration"
    assert sc["not_found"] == ["Gamma"] and sc["retrieved"] == 3
    assert [p["marker"] for p in sc["passages"]] == [1, 2, 3]
    assert sc["passages"][1] == {"marker": 2, "chunk_id": "k2", "vendor": "Beta",
                                 "product": "Example Backup", "title": "Page 2",
                                 "url": "https://docs.example/2", "aspect": None}


async def test_gather_evidence_groups_a_topic_by_aspect_and_gives_passages_whole():
    out = _evidence([_passage(1, "Alpha"), _passage(2, "Alpha", "x" * 3000, "Immutability"),
                     _passage(3, "Beta", aspect="Immutability")],
                    shape="comparison", topic="ransomware_protection",
                    aspects=["Immutability", "Encryption"],
                    scope={"vendors": ["Alpha", "Beta"], "products": [], "relaxed": False})
    async with Client(ms.build_server(FakeBackend(evidence=out))) as c:
        text = (await c.call_tool("gather_evidence", {"question": "q"})).content[0].text
    assert "Read as: a comparison of Alpha, Beta on ransomware_protection, by aspect " \
           "(Immutability; Encryption). Part 1 of 1." in text
    assert text.index("## General") < text.index("[1] Alpha") < text.index("## Immutability") \
        < text.index("[2] Alpha") < text.index("[3] Beta")
    # the whole passage, as the answer model gets it: no cut at PASSAGE_CHARS (search_docs' cut)
    assert "\n" + "x" * 3000 + "\n" in text and "read_section k2 for the rest" not in text
    assert "No passage was retrieved for: Encryption." in text


async def test_gather_evidence_is_read_in_parts():
    passages = [_passage(n, "Alpha" if n < 30 else "Beta", "y" * 4000) for n in range(1, 13)]
    passages[5] = _passage(6, "Alpha", "z" * 30_000)  # longer than a part: a part by itself
    backend = FakeBackend(evidence=_evidence(passages, vendors_checked=["Alpha", "Beta"]))
    async with Client(ms.build_server(backend)) as c:
        first = await c.call_tool("gather_evidence", {"question": "q"})
        last = await c.call_tool("gather_evidence", {"question": "q", "part": 3})
        over = await c.call_tool("gather_evidence", {"question": "q", "part": 6})
    # four passages of 4,000 characters fit a part; the 30,000-character one stands alone
    assert first.structured_content["parts"] == 5  # 1-4, 5, 6 alone, 7-10, 11-12
    assert [p["marker"] for p in first.structured_content["passages"]] == [1, 2, 3, 4]
    t1, t3 = first.content[0].text, last.content[0].text
    assert len(t1) <= ms.PART_CHARS + 600
    assert "Part 1 of 5." in t1 and t1.rstrip().endswith(
        "Call gather_evidence again with part=2 (same question) before you answer.")
    assert ms.EVIDENCE_RULES not in t1 and ms.EVIDENCE_RULES not in t3
    # a vendor's heading is repeated where its passages continue in the next part
    assert t3.split("\n\n")[1] == "## Alpha"
    assert [p["marker"] for p in last.structured_content["passages"]] == [6]
    assert "z" * 30_000 in t3
    assert over.is_error and "parts 1-5" in over.content[0].text


async def test_a_long_vendor_reply_opens_with_an_index_of_every_vendor():
    # 3 vendors x 3 passages of 4,000 characters: three parts; part 1 cannot show them all
    passages = [_passage(n, v, f"{v} passage {n}. " + "w" * 4000)
                for n, v in enumerate(["Alpha"] * 3 + ["Beta"] * 3 + ["Gamma"] * 3, start=1)]
    out = _evidence(passages, vendors_checked=["Alpha", "Beta", "Gamma", "Delta"],
                    not_found=["Delta"])
    async with Client(ms.build_server(FakeBackend(evidence=out))) as c:
        first = await c.call_tool("gather_evidence", {"question": "q"})
        second = await c.call_tool("gather_evidence", {"question": "q", "part": 2})
    t1 = first.content[0].text
    assert first.structured_content["parts"] >= 2 and len(t1) <= ms.PART_CHARS + 600
    lines = t1.split("\n\n")[1].splitlines()
    assert lines[0].startswith("Vendors with passages (3)")
    # each vendor: its markers, the parts that hold them, and its first passage as a citation
    assert lines[1].startswith('- Alpha ([1], [2], [3], part') and \
        '"Alpha passage 1. www' in lines[1] and "[…]" in lines[1] and \
        "— Page 1 — https://docs.example/1" in lines[1]
    assert lines[3].startswith("- Gamma ([7], [8], [9], part") and "part 99" not in t1
    assert lines[4] == "No passage for: Delta."
    assert "Vendors with passages" not in second.content[0].text  # part 1 only


def test_an_index_excerpt_is_the_sentence_closest_to_the_question():
    q = "Which products let us ship the first backup on a physical drive to the cloud?"
    text = ("Staging (Seeding) Initial Backup. Initial backups are large and slow over WAN.\n"
            "You can seed the backup to a removable drive and ship the drive to the cloud.")
    assert ms._excerpt(text, q) == ("[…] You can seed the backup to a removable drive and ship "
                                    "the drive to the cloud.")
    # stems match across endings; generic words ("backup", "which") count for nothing
    assert ms._excerpt("Backups run daily. Reports are emailed on a schedule.",
                       "Which tools send scheduled report emails?").startswith("[…] Reports")
    # nothing shared: the passage's start, cut as before
    long = "Nothing to do with it. " * 20
    assert ms._excerpt(long, q) == long.strip()[:ms.INDEX_EXCERPT] + " […]"


async def test_a_short_vendor_reply_has_no_index():
    out = _evidence([_passage(1, "Alpha"), _passage(2, "Beta")])
    async with Client(ms.build_server(FakeBackend(evidence=out))) as c:
        text = (await c.call_tool("gather_evidence", {"question": "q"})).content[0].text
    assert "Vendors with passages" not in text


async def test_gather_evidence_of_a_grid_is_the_table_with_its_sources():
    out = _evidence([_passage(1, "Alpha", aspect="Immutability")], topic="ransomware_protection",
                    aspects=["Immutability"], table="| Vendor | Immutability |\n| --- | --- |\n"
                    "| Alpha | ✓ [1] |", vendors_checked=["Alpha", "Beta"], not_found=["Beta"])
    async with Client(ms.build_server(FakeBackend(evidence=out))) as c:
        text = (await c.call_tool("gather_evidence", {"question": "q"})).content[0].text
    assert "| Alpha | ✓ [1] |" in text
    assert "Sources:\n[1] https://docs.example/1 (chunk k1)" in text
    assert "Passage text." not in text  # the cells' passages are read with read_section


async def test_gather_evidence_with_nothing_found_says_so():
    async with Client(ms.build_server(FakeBackend(evidence=_evidence([], shape="single")))) as c:
        r = await c.call_tool("gather_evidence", {"question": "q"})
    assert r.content[0].text.endswith(ms.NO_EVIDENCE) and not r.is_error


async def test_gather_evidence_logs_the_question(caplog):
    with caplog.at_level("INFO", logger="vendorkb.mcp_server"):
        async with Client(ms.build_server(FakeBackend(evidence=_evidence([])))) as c:
            await c.call_tool("gather_evidence", {"question": "Which vendors support X?"})
    assert any(r.getMessage().startswith(
        'gather_evidence {"key": "main", "question": "Which vendors support X?", "shape": "enumeration", '
        '"topic": null, "retrieved": 0, "part": 1, "seconds": ') for r in caplog.records)


def test_a_fact_shows_the_headings_over_its_quote():
    """A list item or table row says little without them; the page title is not repeated."""
    text = ms.format_fact(1, _fact(section_path=["Protecting RDS", "Vaults", "External  vault",
                                                 "Limits"]))
    assert "source: Protecting RDS › External vault › Limits — https://docs.example/rds" in text


def test_a_checked_negative_says_whether_it_is_the_whole_or_an_exception():
    exception = ms.format_fact(1, _fact(support="not_supported", extent="exception"))
    assert "| aws.rds | NOT_SUPPORTED (AN EXCEPTION)" in exception
    assert "this denies only what this line says" in exception
    whole = ms.format_fact(1, _fact(support="not_supported", extent="whole"))
    assert "| aws.rds | NOT_SUPPORTED\n" in whole
    assert "NOT supported, for the whole of this dimension and target" in whole
    assert "AN EXCEPTION" in ms._vendor_example("Acme", 1, _fact(support="not_supported",
                                                                 extent="exception"))
