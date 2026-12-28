from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class VendorkbSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    vendorkb_dsn: str = "postgresql://postgres:@127.0.0.1:55442/vendorkb"
    # voyage-4 since 2026-11-04: it beat jina-embeddings-v5-text-nano on the retrieval A/B
    # (gold article in the rerank pool for 95% of questions vs 78%;
    # docs/superpowers/voyage-4-embedding-ab-2026-11-04.md). Queries and chunks must share
    # one model and dimension: change them only with `reembed` + `promote-embedding`.
    embed_base_url: str = "https://api.voyageai.com/v1"
    embed_model: str = "voyage-4"
    embed_dim: int = 1024
    embed_max_batch: int = 128  # Voyage: <= 1,000 texts and 320K tokens per request
    embed_api_key: str = ""  # sent as a Bearer token when set (Voyage needs it)
    # Voyage options: input_type ("document" for chunks, "query" for questions) and
    # output_dimension. Turn both off for an OpenAI-compatible endpoint that rejects them
    # (the homelab TEI).
    embed_input_type: bool = True
    embed_output_dimension: int | None = 1024
    embed_concurrency: int = 4  # concurrent batches in `vendorkb reembed`
    rerank_base_url: str = ""
    rerank_model: str = "rerank-3"
    rerank_api_key: str = ""
    judge_base_url: str = ""
    judge_model: str = "z-ai/glm-5.3-flash"
    judge_api_key: str = ""
    # The answer model's provider (answer_question / `vendorkb answer`): "openrouter" sends
    # OpenRouter's options (provider routing, usage with cost); "azure" is Azure OpenAI's v1 API
    # (JUDGE_BASE_URL https://<resource>.openai.azure.com/openai/v1/, JUDGE_MODEL the deployment
    # name, JUDGE_API_KEY the resource key), which takes reasoning_effort and
    # max_completion_tokens and no temperature.
    judge_provider: Literal["openrouter", "azure"] = "openrouter"
    answer_reasoning_effort: str = "low"
    # The vendor-by-aspect grid for broad "which vendors" topic questions (topics.topic_grid).
    # Off: those questions keep the prose enumeration, whose precision (98-100% supported) the
    # grid cannot match, bounded by the capability facts' (about 90-95%, blind grading
    # 2026-11-09).
    topic_grid: bool = False
    docext_base_url: str = ""
    docext_read_key: str = ""
    docext_verify_tls: bool = True
    sync_page_size: int = 200  # feed records per embed call + transaction in `vendorkb sync`
    # Claim extraction (M3): Claude Haiku 5.5 via the Anthropic SDK. The key falls back to
    # the ANTHROPIC_API_KEY environment variable when empty. The budget is a hard cap on the
    # estimated spend recorded in `extractions` (all runs together). The prompts are
    # in code (`claims.extract.SYSTEM_PROMPTS`); extract_prompt_version picks one ("" = the
    # current one, `extract.PROMPT_VERSION`): the distilled 9B needs the claims-v3.1 it was
    # trained on.
    anthropic_api_key: str = ""
    extract_model: str = "claude-haiku-5-5"
    extract_prompt_version: str = ""
    extract_budget_usd: float = 25.0
    # A cap on what one `vendorkb refresh` extracts with on the Anthropic API, on top of the
    # overall budget; 0 = only the overall budget.
    extract_run_max_usd: float = 0.0
    # `taxonomy propose`: a cap on the spend of all runs together (`propose_runs`), on top
    # of each run's --max-usd.
    propose_budget_usd: float = 20.0
    # "openai": any OpenAI-compatible endpoint (e.g. OpenRouter, extract_model
    # "anthropic/claude-haiku-5.5"), sync mode only, extract_concurrency calls at once.
    # OpenRouter's ":batch" ids answer 404 on chat completions (checked 2026-11-09).
    extract_backend: Literal["anthropic", "openai"] = "anthropic"
    extract_base_url: str = ""
    extract_api_key: str = ""
    extract_concurrency: int = 16
    # Stream the openai backend's replies. The Vast proxy answers 504 to a request still
    # unanswered after about 60 s, which a long reply is (many claims, 32 calls sharing one
    # GPU); a streamed reply keeps the connection busy (Helm sets it with VAST_ENDPOINT).
    extract_stream: bool = False
    # The refresh's fallback for chunks the extractor loops on (extract.FALLBACK_ERRORS): one
    # Anthropic Message Batch (ANTHROPIC_API_KEY) with this model; "" turns it off. Its spend
    # goes on the extraction ledger, at most extract_fallback_max_usd per run.
    extract_fallback_model: str = ""
    extract_fallback_max_usd: float = 2.0
    extract_fallback_max_tokens: int = 16000  # thinking counts against it
    extract_fallback_effort: str = "low"
    # max_tokens per extraction request (both backends; thinking counts against it). Chunks
    # cut off at it are retried with `vendorkb extract --retry-errored` after raising it.
    extract_max_tokens: int = 2000
    # Claude's effort ("low" .. "max"); Opus always thinks, so effort is its only control.
    extract_effort: str = "low"
    # Price override (USD per million tokens) for a model not in extract.PRICES_PER_MTOK;
    # both must be set (> 0) to take effect.
    extract_price_in_per_mtok: float = 0.0
    extract_price_out_per_mtok: float = 0.0
    # The extractor on a Vast.ai serverless endpoint (claims/vast.py, deploy/vast): with
    # vast_endpoint set, `vendorkb refresh` wakes it through the proxy (EXTRACT_BASE_URL
    # https://openai.vast.ai/<endpoint>, EXTRACT_API_KEY the Vast key) and replaces failing
    # workers. vast_search_params is the worker group's offer filter without the machine
    # exclusions, which wake appends; vast_worker_ready_s is how long a worker may load.
    vast_endpoint: str = ""
    vast_api_key: str = ""
    vast_search_params: str = ""
    vast_worker_ready_s: float = 900.0
    # Taxonomy map (v2): the model that adjudicates nearest-neighbour candidates for a claim's
    # target and dimension (it may answer "none"), and how many candidates it sees. The
    # openai backend uses MAP_BASE_URL / MAP_API_KEY, each falling back to EXTRACT_BASE_URL /
    # EXTRACT_API_KEY when empty (so `vendorkb refresh` can extract on one endpoint and map on
    # another); concurrency is extract_concurrency. Price overrides: extract_price_*_per_mtok.
    map_model: str = "claude-haiku-5-5"
    map_backend: Literal["anthropic", "openai"] = "anthropic"
    map_base_url: str = ""
    map_api_key: str = ""
    # Claim support check (claims.support): the checker asks whether each in-scope claim's quote
    # shows the vendor's product has the capability; the reviewer re-asks every claim the checker
    # flags. SUPPORT_BACKEND "anthropic" uses ANTHROPIC_API_KEY; "openai" an OpenAI-compatible
    # endpoint (SUPPORT_BASE_URL with SUPPORT_API_KEY, or MAP_BASE_URL with MAP_API_KEY when
    # neither is set; on OpenRouter set the models to anthropic/claude-haiku-5.5 and
    # anthropic/claude-opus-5.5).
    support_backend: Literal["anthropic", "openai"] = "anthropic"
    support_base_url: str = ""
    support_api_key: str = ""
    support_model: str = "claude-sonnet-5-6"  # not the extractor's model: it misses its own errors
    support_effort: str = "high"
    support_review_model: str = "claude-opus-5-6"
    support_review_effort: str = "low"
    support_concurrency: int = 8  # calls in flight per step
    # The negative check (claims.negatives): does a not_supported claim hold, and does it deny the
    # whole heading or an exception? On the Anthropic API; SUPPORT_REVIEW_MODEL re-asks the ones
    # that do not hold. Not Haiku: half of its "whole" were wrong in the pilot.
    negative_model: str = "claude-sonnet-5-6"
    negative_effort: str = "low"
    # The weekly quality check (`vendorkb quality`): the model that judges a sample of published
    # facts, on the Anthropic API (ANTHROPIC_API_KEY).
    quality_model: str = "claude-opus-5-6"
    quality_effort: str = "low"
    # MCP server (`vendorkb mcp`): the bearer token every request must carry (required), and
    # the Host headers it answers (comma-separated; "host:*" allows any port).
    mcp_bearer_token: str = ""
    # Vendors hidden from MCP_BEARER_TOKEN's requests (comma-separated): its tools then read
    # the database as MCP_RESTRICTED_DSN's role, which row-level security keeps from those
    # vendors' rows (`vendorkb access restrict`; mcp_app). MCP_FULL_ACCESS_TOKEN, if set, is a
    # second key that reads everything as VENDORKB_DSN.
    mcp_hidden_vendors: str = ""
    mcp_restricted_dsn: str = ""
    mcp_full_access_token: str = ""
    # the password `vendorkb access restrict` gives a new restricted role (or resets)
    vendorkb_restricted_password: str = ""
    mcp_allowed_hosts: str = "localhost:*,127.0.0.1:*,vendorkb-mcp,vendorkb-mcp:*"
    # Prometheus metrics of `vendorkb mcp` (metrics): served on their own port (0: off, and no
    # pipeline refresh), never as a route of the MCP app; the pipeline snapshot is refreshed
    # every METRICS_REFRESH_S seconds. VENDORKB_VERSION labels vendorkb_build_info. The answer
    # prices (USD per million tokens) turn answer tokens into vendorkb_answer_cost_usd_total;
    # at 0 no cost is counted.
    metrics_port: int = 9100
    metrics_refresh_s: float = 60.0
    vendorkb_version: str = ""
    answer_price_in_per_mtok: float = 0.0
    answer_price_out_per_mtok: float = 0.0
    map_candidates: int = 5


@lru_cache
def get_settings() -> VendorkbSettings:
    return VendorkbSettings()
