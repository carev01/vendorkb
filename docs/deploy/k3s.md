# vendorkb on srv-k3s: deploy runbook

Chart: `deploy/helm/vendorkb`. Run each step in order and verify it before the next.

**Never** paste a real credential into a chat, ticket, commit or this document. Every
value below comes from a shell variable you set yourself (read it from your password
manager, never inline in a command you will keep in history), or is a placeholder
(`sha-abc1234`, `<pod>`).

## 1. Prerequisites

- `kubectl` context pointed at `srv-k3s.home.lan`; `helm` v3.16 or newer.
- The image built by the `image` workflow: `ghcr.io/carev01/vendorkb:sha-abc1234`
  (7-char short SHA). The chart rejects any other tag format (a moving tag such as
  `main`, uppercase hex, a full SHA).
- Local tools for the restore: `pg_dump`/`pg_restore` 16 and `uv`.

## 2. Namespace and Secret

```
kubectl create namespace vendorkb
kubectl label namespace vendorkb stack.stage=production
```

Set the shell variables first (`PG_PASSWORD` must be hex so it is safe inside the DSN):

```
PG_PASSWORD=$(openssl rand -hex 24)
# EMBED_KEY, RERANK_KEY, JUDGE_KEY, DOCEXT_KEY: set from your password manager / .env
kubectl -n vendorkb create secret generic vendorkb-secret \
  --from-literal=POSTGRES_PASSWORD="$PG_PASSWORD" \
  --from-literal=EMBED_API_KEY="$EMBED_KEY" \
  --from-literal=RERANK_API_KEY="$RERANK_KEY" \
  --from-literal=JUDGE_API_KEY="$JUDGE_KEY" \
  --from-literal=DOCEXT_READ_KEY="$DOCEXT_KEY"
```

Keep `PG_PASSWORD` in your shell for the restore step (or read it back later with
`kubectl -n vendorkb get secret vendorkb-secret -o jsonpath='{.data.POSTGRES_PASSWORD}' | base64 -d`).

### Image pull

Either make the GHCR package public (GitHub, repo, Packages, `vendorkb`, Package
settings, Change visibility), then verify with `docker logout ghcr.io && docker pull ghcr.io/carev01/vendorkb:sha-abc1234`;
or keep it private and create a pull secret:

```
kubectl -n vendorkb create secret docker-registry ghcr-pull \
  --docker-server=ghcr.io --docker-username="$GH_USER" --docker-password="$GH_READ_PACKAGES_TOKEN"
```

and add `--set 'imagePullSecrets[0].name=ghcr-pull'` to every `helm upgrade` below.

## 3. Install (Postgres only, CronJob suspended)

```
helm upgrade --install vendorkb deploy/helm/vendorkb -n vendorkb --set image.tag=sha-abc1234
kubectl -n vendorkb rollout status statefulset/vendorkb-postgres
```

The sync CronJob is created with `suspend: true`; nothing talks to DocExtractor yet.
Later upgrades use `--reset-then-reuse-values` (Helm 3.14 or newer), which keeps earlier
`--set`s on top of the current chart's defaults. Plain `--reuse-values` replays the values
stored with an older chart, so keys the chart has since gained render empty (a missing
`sync.maxTokens` would drop the CronJob's cap; the chart now refuses to render without it).

## 4. Restore the local database

The restore comes after `CREATE EXTENSION vector` and before any sync.

```
# local: dump from the vendorkb-db container's database
pg_dump -Fc -h 127.0.0.1 -p 55442 -U postgres -d vendorkb -f vendorkb.dump

# in another terminal: reach production Postgres
kubectl -n vendorkb port-forward svc/vendorkb-postgres 55443:5432

PGPASSWORD="$PG_PASSWORD" psql -h 127.0.0.1 -p 55443 -U vendorkb -d vendorkb \
  -c 'CREATE EXTENSION IF NOT EXISTS vector'
PGPASSWORD="$PG_PASSWORD" pg_restore --no-owner --role=vendorkb \
  -h 127.0.0.1 -p 55443 -U vendorkb -d vendorkb vendorkb.dump
```

The pgvector image lets the `vendorkb` user create the extension. Check the result
through the port-forward:

```
VENDORKB_DSN="postgresql://vendorkb:${PG_PASSWORD}@127.0.0.1:55443/vendorkb" uv run vendorkb stats
```

Counts must match the local database (32,282 chunks before the re-chunk below).

Access over the port-forward needs the password. The chart mounts its own `pg_hba.conf`
(`postgres.hba` in `values.yaml`): TCP connections, including those arriving through
`kubectl port-forward` (they look like 127.0.0.1 inside the pod, which the image's default
trusts without a password), must authenticate with `scram-sha-256`. Only the unix socket stays
trusted, and reaching it needs `kubectl exec`. Always use the DSN with `PG_PASSWORD` or
`PGPASSWORD`, as above. Changing `postgres.hba` rolls the Postgres pod (checksum annotation).

**Schema note.** The dump still has the old `graph_content_hash` column. The first
`vendorkb sync` runs `init_schema`, which drops it. Do not follow the restore with any
older vendorkb version (it would not know the schema).

## 5. One-off re-chunk of oversized table articles

Articles with a chunk over 1200 tokens predate the splitter fix. Deleting their
documents makes the sync re-fetch and re-chunk them. Through the port-forward, count first:

```
export PGPASSWORD="$PG_PASSWORD"
psql -h 127.0.0.1 -p 55443 -U vendorkb -d vendorkb -c \
  "SELECT count(*) FROM documents WHERE doc_id IN (SELECT doc_id FROM chunks WHERE token_count > 1200);"
```

Expect about 137 documents locally. If the number is far off, stop and investigate.
Then delete:

```
psql -h 127.0.0.1 -p 55443 -U vendorkb -d vendorkb -c \
  "DELETE FROM documents WHERE doc_id IN (SELECT doc_id FROM chunks WHERE token_count > 1200);"
```

## 6. Bootstrap

The bootstrap Job is a disabled chart template, so enable it through Helm.

**The bootstrap cap is cumulative.** `--max-tokens` in bootstrap mode compares against
`sync_state.bootstrap_tokens`, the running total of every attempt, retry and Job of this
bootstrap (the smoke run included), so a Job retry can never spend the cap twice. The key is
deleted when the bootstrap finishes. In incremental mode the cap is per run.

1. Smoke test at a small cap:
   ```
   helm upgrade vendorkb deploy/helm/vendorkb -n vendorkb --reset-then-reuse-values \
     --set bootstrap.enabled=true,bootstrap.maxTokens=50000
   kubectl -n vendorkb logs -f job/vendorkb-bootstrap
   ```
2. Gate on the run report, the last JSON line of the log:
   ```
   kubectl -n vendorkb logs job/vendorkb-bootstrap | grep '^{' | tail -1
   ```
   Go on only if **`tokens` > 0** (the provider reports usage; at 0 the cap would never
   engage) **and `unchanged` > 0** (the hash gate skipped restored articles instead of
   re-embedding them). `stopped_by_budget` is true. `tokens` may exceed 50,000 by up to one
   page (200 articles): the cap is checked after each page commits. Check `sync.failures`
   in `vendorkb stats` is empty or understood.
3. Delete the Job (`kubectl -n vendorkb delete job vendorkb-bootstrap`), then re-run with
   the full cap (default 85,000,000, cumulative, so it includes the smoke run's tokens; this
   is the paid step):
   ```
   helm upgrade vendorkb deploy/helm/vendorkb -n vendorkb --reset-then-reuse-values \
     --set bootstrap.enabled=true,bootstrap.maxTokens=85000000
   ```
   If Helm reports the Job already exists, delete it first (it is immutable).
4. Watch with `kubectl -n vendorkb logs -f job/vendorkb-bootstrap` (one line per committed
   page). A dropped feed exits 1 and the Job retries (`backoffLimit: 6`), each retry
   resuming from `bootstrap_after`. A budget stop or a held lock exits 0, so a **Complete
   Job does not mean a finished bootstrap**: check `vendorkb stats` (step 7).

At the end of the bootstrap, documents the feed no longer serves (deleted upstream after
the local ingest) are deleted; the report's `pruned` counts them.

**Prune refusal.** The bootstrap's end refuses to prune more than max(500, 2% of
documents): an empty or partial stream (a key scoped differently, an RBAC change, an
upstream bug) would otherwise delete the restored corpus. A refusal logs one ERROR line,
`bootstrap finish refused: it would prune N documents ... over the ceiling of C`, rolls the
finish back (cursor not set, `sync.mode` still `bootstrap`), reports `prune_refused: N` and
exits 1, so the Job retries. Each retry resumes after the last applied id (or from the start
of the feed if no page committed, a full download), the hash gate embeds nothing unchanged,
and it is refused again unless the feed has recovered (then it completes normally). Check N against what you expect deleted upstream since the local ingest
(e.g. DocExtractor's article count against `vendorkb stats`). If N is wrong, stop and
investigate the feed. If it is right, delete the Job and re-run with the override:
```
kubectl -n vendorkb delete job vendorkb-bootstrap
helm upgrade vendorkb deploy/helm/vendorkb -n vendorkb --reset-then-reuse-values \
  --set bootstrap.enabled=true,bootstrap.allowPrune=N
```
Afterwards set `bootstrap.allowPrune=null` again.

**Failing page (quarantine).** `vendorkb stats` shows `sync.failures` and
`sync.abort_count`. A page that aborts after it was embedded is counted in `sync_state`
(`abort_position`, a hash of the page's items, and `abort_count`). After 3 aborts in a row the
next run embeds and writes that page record by record (tombstones and metadata updates
included): records that still fail are quarantined into `sync_failures` (reason `quarantined after 3 page aborts: ...`), the rest
commit and the sync carries on. The run logs one ERROR line naming the quarantined ids; the
report's `quarantined` counts them. No operator action is needed for the feed to keep
moving. Inspect the quarantined articles and fix the cause. A replay of the same content is
skipped without embedding (the report's `skipped_quarantined`).

If two or more records on the page all fail in quarantine, that is systemic (the write path,
the database, the embedding provider): the page aborts with nothing written, `sync_state`
gets `abort_quarantine_failed`, and later runs refuse that page before embedding it and exit
1, logging `sync refused: page starting at <id> failed for every record in quarantine mode`.
Fix the cause from the errors the runs logged, then clear the breaker:
```
psql -h 127.0.0.1 -p 55443 -U vendorkb -d vendorkb -c \
  "DELETE FROM sync_state WHERE key IN ('abort_position','abort_count','abort_quarantine_failed');"
```
An upstream change to the page (an update, or a new article joining it) also gives it a
fresh try without operator action.

**Recovering a quarantined article.** It is retried automatically when its content changes
upstream. To retry it sooner (the cause was on our side and is fixed), deleting its
`sync_failures` row alone is not enough: the cursor has moved past it, so the feed never
serves it again. Delete its row **and** re-bootstrap:
```
psql -h 127.0.0.1 -p 55443 -U vendorkb -d vendorkb -c \
  "DELETE FROM sync_failures WHERE doc_id = '<id>';
   DELETE FROM sync_state WHERE key IN ('cursor','mode');"
```
then run the bootstrap Job (step 6, with the CronJob suspended meanwhile). The hash gate
skips every stored unchanged document, so the re-bootstrap embeds only what is missing or
changed (the article(s) whose rows you deleted; quarantined articles whose rows you kept are
skipped again): its token cost is a few articles, but it downloads the whole feed. The cap
is cumulative as for any bootstrap, and the prune ceiling applies at its end (documents the
feed no longer serves are pruned; a large count is refused).

When the bootstrap has completed, disable the Job: `helm upgrade ... --reset-then-reuse-values --set bootstrap.enabled=false`.

## 7. Enable incremental sync

First confirm the bootstrap finished: through the port-forward, `uv run vendorkb stats` must
show `sync.mode` = `"incremental"` and `sync.cursor_set` = `true`. If it still says
`bootstrap`, do **not** unsuspend: go back to step 6.

```
helm upgrade vendorkb deploy/helm/vendorkb -n vendorkb --reset-then-reuse-values --set sync.suspend=false
kubectl -n vendorkb get cronjob vendorkb-sync
```

The CronJob runs every 30 minutes with `concurrencyPolicy: Forbid` and
`--max-tokens 5000000` (`sync.maxTokens`, per run), which also bounds a large wave of
`updated` articles such as a VLM image-enrichment run.

## 7a. Reactive claims refresh

`vendorkb refresh` (`claims/refresh.py`) keeps claims and capabilities current without a GPU
running between DocExtractor refreshes. The CronJob `vendorkb-claims-refresh` runs it weekly (Sunday 03:45).
Until the sync has written chunks that no extraction has touched, a run is two queries and
contacts nothing. When such chunks exist and no new document has arrived for
`claimsRefresh.settleMinutes` (or the backlog fills a run), it extracts every chunk with no
finished extraction (`claimsRefresh.extract.backend`, below), maps the
claims not yet mapped under the current taxonomy version (`claimsRefresh.map.maxUsd` per run),
support-checks the new claims of topic dimensions (`claimsRefresh.support`: the checker, then
the reviewer for every flagged claim, each with its own `maxUsd` per run; backend anthropic
needs `ANTHROPIC_API_KEY` in the secret), and rebuilds capabilities. Chunks that only errored never trigger a
run; they ride along with the next one.

**Batch mode** (`claimsRefresh.batch`, the default; BACKLOG 37): the map and the support check
run on the Anthropic Message Batches API at half price, one round per run. A second CronJob,
`vendorkb-claims-collect` (hourly, `--batch --no-extract`), never wakes the GPU. It contacts
nothing while no batch is open; otherwise it collects what ended, maps, and submits the next
stage. A new page's facts reach capabilities after four stages (map targets, map dimensions,
check, review): usually a few hours, at worst about four days. Capabilities are rebuilt only
once the support check is done, so an unchecked fact is never published (the run's report says
`capabilities_deferred`). Work a run's budget left over waits for the next weekly run. By hand,
`vendorkb taxonomy map` and `vendorkb claims support` default to batch mode on the Anthropic
API and wait for their batches (`--no-wait`: one round; `--mode sync`: no batches;
`--retry-failed`: ask again what failed 3 times).

**The extractor** is `claimsRefresh.extract.backend`:
- `anthropic` (the default since 2026-12-28): Claude Haiku 5.5 with the `claims-v3.2` prompt on
  the Message Batches API. It needs only `ANTHROPIC_API_KEY`; the run submits its batches and
  waits for them. `extract.anthropic.maxUsd` caps a run's new spend and `extract.budgetUsd` the
  ledger of all runs; a chunk past either waits for the next run. If the Job is stopped while it
  waits, the hourly collect stores the batch's results.
- `openai`: the distilled 9B on Vast (`deploy/vast`: a serverless endpoint that scales to zero; the
  refresh wakes it and replaces bad hosts), with the `claims-v3.1` prompt it was trained on. To
  switch back: `--set claimsRefresh.extract.backend=openai` (the `vast` values are kept).

Chunks already extracted are never redone because of a switch. With `anthropic`, add the key and set
`claimsRefresh.enabled=true`. With `openai`, first deploy the endpoint (`deploy/vast/README.md`),
then add both keys and set its name and offer filter:

```
kubectl -n vendorkb patch secret vendorkb-secret --type merge -p \
  "{\"stringData\":{\"VAST_API_KEY\":\"$VAST_API_KEY\",\"ANTHROPIC_API_KEY\":\"$ANTHROPIC_KEY\"}}"
helm upgrade vendorkb deploy/helm/vendorkb -n vendorkb --reset-then-reuse-values \
  --set claimsRefresh.enabled=true --set claimsRefresh.extract.backend=openai \
  --set claimsRefresh.extract.vast.endpoint=vendorkb-extractor \
  --set-string "claimsRefresh.extract.vast.searchParams=$(. deploy/vast/endpoint.env; echo "$SEARCH_PARAMS")"
kubectl -n vendorkb create job --from=cronjob/vendorkb-claims-refresh refresh-check  # one run now
```

A run prints a JSON report (`new_chunks`, `due`, `reason`, and the extract, map and support
reports of a due run). By hand, through the port-forward: `vendorkb extract --unextracted
[--vendor V]` extracts what is missing, `vendorkb taxonomy map` maps only claims not yet mapped,
and `vendorkb claims support --check-max-usd N --review-max-usd M [--limit K]` checks the claims
of topic dimensions not yet checked and reviews the flagged ones (Anthropic API by default; with
`SUPPORT_BACKEND=openai` set `SUPPORT_MODEL` / `SUPPORT_REVIEW_MODEL` to the OpenRouter ids);
`vendorkb capabilities build` then leaves out the rejected claims.

## 7b. MCP server

`vendorkb mcp` (`src/vendorkb/mcp_app.py`, `mcp_server.py`) serves the agent tools
(`list_vendors`, `list_dimensions`, `list_targets`, `query_capabilities`, `search_docs`,
`read_section`, `read_document`, `answer_question`) over streamable HTTP at `/mcp`, stateless.
Every request must carry `MCP_BEARER_TOKEN`, as `Authorization: Bearer <token>` or as
`X-API-Key: <token>`; the server refuses to start without the token. Host headers outside `mcp.allowedHosts` get 421 (DNS-rebinding guard).

```
MCP_TOKEN=$(openssl rand -hex 32)
kubectl -n vendorkb patch secret vendorkb-secret --type merge -p \
  "{\"stringData\":{\"MCP_BEARER_TOKEN\":\"$MCP_TOKEN\"}}"
helm upgrade vendorkb deploy/helm/vendorkb -n vendorkb --reset-then-reuse-values \
  --set mcp.enabled=true --set mcp.ingress.enabled=true \
  --set mcp.ingress.host=vendorkb-mcp.k3s.home.lan
```

Smoke test (an MCP `initialize`; the reply names the server `vendorkb`):

```
curl -s http://vendorkb-mcp.k3s.home.lan/mcp -H "Authorization: Bearer $MCP_TOKEN" \
  -H 'content-type: application/json' -H 'accept: application/json, text/event-stream' \
  -d '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"curl","version":"0"}}}'
```

The LAN ingress is plain HTTP like the cluster's other `*.k3s.home.lan` services. Copilot
Studio reaches the server through the public HTTPS route below, with the shared secret; there is
no OAuth.

**Public route (Copilot Studio).** `mcp.publicIngress` adds a second Ingress,
`vendorkb-mcp-public`, that carries only `/mcp`:
- host `vendorkb.area51.pp.ua`, proxied by Cloudflare;
- TLS from `cloudflare-origin-ca`, a copy of DocExtractor's secret in this namespace;
- the host is appended to `MCP_ALLOWED_HOSTS`;
- two Traefik rate limits apply (per client by `CF-Connecting-IP`, and global for the host;
  `mcp.publicIngress.rateLimit`).

The server accepts its secret as `Authorization: Bearer <token>` or as `X-API-Key: <token>`.
Setup and the agent's instructions: `docs/deploy/copilot-studio.md`.

## 7c. A key that hides vendors

`MCP_BEARER_TOKEN` can hide vendors: with `mcp.hiddenVendors` set (comma-separated), its tools
read the database as `MCP_RESTRICTED_DSN`'s role, and the row-level-security policies of
`schema.sql` hide those vendors' documents, chunks, claims, facts and offerings from that role
in every query (`src/vendorkb/access.py`). The owner role bypasses them: sync, extraction and
every other command are unchanged. At start-up the server proves the role is no superuser,
cannot bypass row-level security, hides each listed vendor and sees none of its rows; otherwise
it does not start. `MCP_FULL_ACCESS_TOKEN`, if set, is a second key that reads everything as
`VENDORKB_DSN`. Each key has its own MCP server and caches, and the question log names the key.

Set up (`<VENDOR>` hidden from the existing key; several are `--hide A --hide B` and
`mcp.hiddenVendors=A\,B`; the new image must be deployed first, without `mcp.hiddenVendors`).
Which vendors are hidden is not recorded in the repository: it lives only in the deployment
(`helm get values`, table `access_hidden_vendors`).

```
P=$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')
F=$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')
kubectl -n vendorkb patch secret vendorkb-secret --type merge -p "{\"stringData\":{
  \"VENDORKB_RESTRICTED_PASSWORD\":\"$P\", \"MCP_FULL_ACCESS_TOKEN\":\"$F\",
  \"MCP_RESTRICTED_DSN\":\"postgresql://vendorkb_mcp:$P@vendorkb-postgres:5432/vendorkb\"}}"
unset P F
kubectl -n vendorkb rollout restart deploy/vendorkb-mcp   # the pod reads the new keys
kubectl -n vendorkb exec deploy/vendorkb-mcp -- vendorkb access restrict vendorkb_mcp --hide <VENDOR>
helm upgrade vendorkb deploy/helm/vendorkb -n vendorkb --reset-then-reuse-values \
  --set-string mcp.hiddenVendors=<VENDOR>
```

`access restrict` creates the role with `VENDORKB_RESTRICTED_PASSWORD` (an existing role keeps
its password unless the variable is set), grants it read access to what the tools read and
nothing else, and replaces the vendors it hides; with `MCP_RESTRICTED_DSN` set it then runs the
start-up check. Rerun it with other `--hide` values to change the list (the server re-checks
on its next start). To show everything again, unset `mcp.hiddenVendors`.

## Weekly quality check

The CronJob `vendorkb-quality` (Monday 06:45, Helm `quality.*`) runs `vendorkb quality`
(`src/vendorkb/quality.py`). It measures the claims new since the last check (shares without a
dimension, not supported, with a number missing from the quote, and so on) and has 100 random
published facts judged by Opus, each printed as an agent sees it, against its page section. About
$0.50 a run.

**A failed Job is an alarm**: too many serious facts for a sample of that size (over one run, or the
last four together), or a share that left its history. The Job's log names it, and so does the table:

```sql
SELECT started_at, graded, serious, rates, alarms FROM quality_runs ORDER BY started_at DESC LIMIT 8;
SELECT split_part(shown, chr(10), 1), verdict FROM quality_facts WHERE serious AND run_id = '...';
```

Read the serious facts before acting: the judge is a model. On 200 facts a careful reviewer had
judged by hand (2026-12-28) it agreed on 93% about "serious" (kappa 0.68), found 23 where the
reviewer found 27, and mostly differs over "wrong" against "loose" filing. About 12% serious was
the level that day; `BASELINE` holds it until 100 facts have been graded. The dashboard's "Quality" row
shows the trend (`deploy/monitoring/apply.py` after a dashboard change).

## 7d. Observability

Spec: `docs/superpowers/specs/2026-11-18-observability-dashboard-design.md`.

- **Metrics port.** `vendorkb mcp` serves `/metrics` on `metrics.port` (9100; `METRICS_PORT=0`
  disables it, and a busy port only logs a warning). Service `vendorkb-mcp:9100` is for
  Prometheus. Requests with the header `X-Vendorkb-Client: eval` (the eval harness) are labelled
  `client="eval"` and left out of the usage panels.
- **Postgres exporter.** A `postgres_exporter` sidecar (`metrics.postgresExporter.enabled`)
  reads over the Unix socket as role `vendorkb_monitor`; Service `vendorkb-postgres-metrics:9187`.
  It needs `pg_stat_statements` and `track_io_timing`, which restart Postgres once on the
  upgrade. The role and extension come from `init_schema`: after the rollout run one command
  such as `uv run vendorkb stats`, then check
  `psql -U vendorkb -d vendorkb -Atc "select count(*) from pg_stat_statements"`.
- **Answer prices.** The answer cost gauge is zero (tokens only) until the prices are set, in
  USD per million tokens:

  ```
  helm -n vendorkb upgrade vendorkb deploy/helm/vendorkb --reuse-values \
    --set metrics.answerPriceInPerMtok=<in> --set metrics.answerPriceOutPerMtok=<out>
  ```

  They become `ANSWER_PRICE_IN_PER_MTOK` / `ANSWER_PRICE_OUT_PER_MTOK`.
- **Prometheus and Grafana** (namespace `monitoring`, applied by hand before):
  `uv run python deploy/monitoring/apply.py --dry-run` prints the diffs and changes nothing;
  without the flag it applies kube-state-metrics, Prometheus RBAC, the four `vendorkb-*` scrape
  jobs (merged by name, other jobs kept) and the dashboard (uid `vendorkb`), and switches
  Prometheus and Grafana to `Recreate`, which restarts both pods. Check
  `kubectl -n monitoring exec deploy/prometheus -- wget -qO- localhost:9090/api/v1/targets`: all
  four `vendorkb-*` jobs `up`. Details: `deploy/monitoring/README.md`.

## 8. Verify

Through the port-forward, with `VENDORKB_DSN` set as in step 4:

```
uv run vendorkb stats
uv run python eval/retrieval_compare.py   # see eval/README.md for arguments
```

## Moving the database to another storage class

A bound volume's class can't change, and neither can a StatefulSet's `volumeClaimTemplates`. So a
move copies the data to a new volume and swaps it in under the same claim name. Done on
2026-11-18 (Silver to Gold); vendorkb was down about 3 minutes for 8.4 GB.

1. **Record the starting state:**
   - `helm get values`;
   - row counts of the main tables;
   - the old PV's name.
2. **Stop vendorkb:**
   - Suspend the three CronJobs (`kubectl patch cronjob … -p '{"spec":{"suspend":true}}'`).
   - Set the old PV's `persistentVolumeReclaimPolicy` to `Retain`.
   - Scale `vendorkb-mcp` and the `vendorkb-postgres` StatefulSet to 0.
3. **Copy the data:**
   - Create a staging PVC in the new class.
   - Run a one-off pod that mounts the old claim read-only and the staging claim, and runs `cp -a`.
   - Compare file counts and byte totals.
4. **Swap the volumes:**
   - Set the new PV to `Retain`.
   - Delete the staging PVC, then remove the new PV's `claimRef`.
   - Delete `data-vendorkb-postgres-0`.
   - Recreate `data-vendorkb-postgres-0` with the new class and `volumeName: <new PV>`.
5. **Recreate the StatefulSet and restart:**
   - `kubectl delete sts vendorkb-postgres --cascade=orphan`.
   - `helm upgrade --reset-then-reuse-values --set postgres.storageClass=<class> --force-conflicts`.
     `--force-conflicts` hands the CronJobs' `suspend` field back to Helm, which un-suspends them.
   - Compare the row counts with step 1.
6. **Keep the old PV** (now `Released`) until the move has proven itself, then delete it.

## Backups (Kasten)

The production Kasten policy (`production-apps-backup`, namespaces labelled `stack.stage=production`)
backs up the namespace daily. The database gets a logical dump rather than a volume snapshot of a
running server: the shared blueprint `deploy/kasten/postgres-dump.yaml` (Blueprint and BlueprintBinding
in `kasten-io`) binds to every StatefulSet or Deployment labelled `kasten-blueprint=postgres-dump`,
which the chart sets on `vendorkb-postgres`. Every Postgres in the cluster uses it, so a change there
reaches them all: apply with `kubectl apply -f deploy/kasten/postgres-dump.yaml`.

- **What the blueprint reads from the workload:** host, image, user, database and password. A new
  database needs only the label.
- **Backup:** `pg_dumpall --clean --if-exists`, gzipped and pushed to the location profile. The
  artifact records the pushed path (`keyValue.path`). Restore and delete need that path: restore
  points from before 2026-11-18 14:41 UTC lack it and cannot be restored by the blueprint.
- **Restore:** waits for the server, then replays the dump through `psql` connected to `postgres`.
- **Tested 2026-11-18:** release-watch restored into a scratch namespace with a fresh volume, and
  row counts matched on all 12 tables.

## Upgrading to taxonomy v2 (one-way)

The first `init_schema` after deploying the taxonomy v2 image drops the v1 taxonomy tables
(`features`, the v1 `targets`, `aliases`, `capabilities`) and creates the v2 ones. **This cannot
be undone by an image rollback.** The previous image's `schema.sql` fails on a v2 database (it
indexes `capabilities.feature_id`), so every sync run would fail. To go back, restore the
database from a backup taken before the upgrade.

Before upgrading:
1. Take a database backup (`pg_dump` through the port-forward or `kubectl exec`).
2. Check that nothing outside the v1 tables depends on them:
   `SELECT classid::regclass, objid, refobjid::regclass FROM pg_depend WHERE refobjid IN
   ('features'::regclass, 'capabilities'::regclass);`
3. Check `\d raw_claims`. The v3 claim columns were added to production by hand before the
   upgrade. `kind` must be `NOT NULL DEFAULT 'capability'`.

After upgrading, load the reviewed taxonomy, map, and build capabilities (`vendorkb taxonomy
load|map`, `vendorkb capabilities build`).

## Development access

```
kubectl -n vendorkb port-forward svc/vendorkb-postgres 55443:5432
export VENDORKB_DSN="postgresql://vendorkb:${PG_PASSWORD}@127.0.0.1:55443/vendorkb"
```
