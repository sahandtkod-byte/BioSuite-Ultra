# BioSuite Ultra — Guide for Agents

This document is for automated agents and scripts that drive BioSuite
Ultra locally. Everything here works offline; the tool never phones home.

## Discovery

- `biosuite manifest` prints the canonical deterministic capability manifest as
  JSON and exits 0. The bytes are identical across processes for the same
  catalog: no timestamps, host paths, package/platform versions or availability
  state. The `schema_version` field is a fixed constant (`"1.0.0"`) describing
  the manifest layout, not the package version.
- `biosuite doctor` reports what is installed: external executables are labelled
  `located` or `not located` (found on `PATH`), Python packages `importable` or
  `not importable`. It never launches an executable, so "located" does not prove
  a tool can run — only a real invocation can.
- Python: `from biosuite.capabilities.catalog import list_capabilities` and
  `from biosuite.capabilities.discovery import discover_availability`. The
  manifest lives in `biosuite.capabilities.manifest.manifest_json`.
- Scope note (since 7.1.0): every one of the 341 catalogued ids has an agent descriptor
  in `biosuite.capabilities.agent_schemas` (a generated sidecar, checked into the
  package and re-derived by the test suite) with its JSON Schema, safety class,
  invocation mode and `path_modes` (the reviewed input/output and file/directory
  sandbox mode of each path parameter). 306 are invocable (225 `sync`, 81
  `sync+job`) and 35 are `unsupported` with the reason, so absence is explicit
  rather than silent. By
  availability the matrix is 232 `ready`, 62 `requires-engine`, 12
  `network-required`, 27 `unsafe` and 8 `blocked`; every non-ready row carries
  the reason and the smallest fix. A capability that cannot run answers with a
  structured refusal (`CAPABILITY_UNSUPPORTED`, `SAFETY_REFUSED`,
  `ENGINE_UNAVAILABLE`, `NETWORK_DISABLED`) instead of disappearing. The
  curated MCP-exposed subset (four `mcp_exposed` entries projected by
  `biosuite.capabilities.mcp`) keeps its hand-written schemas.

## Exit codes for `manifest` and `doctor`

| Code | Meaning |
|------|---------|
| 0 | Catalog loaded; no required engine is missing |
| 1 | Catalog loaded but a required engine is missing (`doctor` only) |
| 3 | Catalog failed to load or the manifest could not be serialized |

Errors go to stderr; stdout carries output only on success. Missing *optional*
tools/packages are warnings and never change the exit code. Deployments that
require specific external engines can extend
`biosuite.cli.capabilities.REQUIRED_ENGINES`.

## Authentication and scopes

The local REST API (started with `biosuite api --port 8000`) uses API keys:
a legacy master key (full access) or, when `BIOSUITE_SCOPED_KEYS` is set,
scoped keys of the form `name:scope` with `read < execute < admin`. Scoped
keys are denied anything outside their scope (403); unknown keys get 401.
Admin JWT routes are separate and never satisfied by an API key.

## Jobs

Long analyses run as persistent local jobs over SQLite
(`.biosuite-jobs/jobs.sqlite3`): `POST /api/v1/jobs` (202),
`GET /api/v1/jobs/{id}`, `GET /api/v1/jobs/{id}/result`,
`POST /api/v1/jobs/{id}/cancel`. Jobs are owner-isolated; execution is
subject to a per-job time budget. The legacy allowlist is intentionally small
(`sequence.gc_content`); the agent gateway's `/agent/v1/jobs` accepts the 81
capabilities whose descriptor is `sync+job`. The MCP/CLI job tools need the
API extra (`pip install "biosuite-ultra[api]"`); on a base install they answer
with a structured `JOB_NOT_FOUND` and the server keeps running.

## Provenance

Every API job records how its result was produced (capability id, payload
digest, engine state) through the provenance bridge
(`biosuite/api/provenance.py`), and core refusals are recorded with the same
fidelity as successful runs.

## Agent gateway (MCP and `/agent/v1`)

- `biosuite mcp` (or `python -m biosuite.mcp`) serves MCP over
  newline-delimited JSON-RPC 2.0 on stdin/stdout; diagnostics go to stderr only.
  `BIOSUITE_AGENT_TOKEN` is an optional fail-closed gate for hand-written
  JSON-RPC clients: `initialize` must then carry the same value in
  `params.token` (a short token stops the server at startup). Standard MCP
  clients cannot send that field, so leave the variable unset for them; the
  stdio server is already reachable only by the process that spawned it.
- `tools/list` returns twelve tools: the four curated sequence tools and the
  gateway tools `search_capabilities`, `describe_capability`,
  `invoke_capability`, `job_submit`, `job_status`, `job_result`, `job_cancel`,
  `gateway_health`. Any invocable capability runs through `invoke_capability`.
- `resources/list` exposes `biosuite://catalog/manifest`,
  `biosuite://agent/descriptors` and `biosuite://health`.
- Application failures are JSON-RPC errors with `code: -32000` and a stable
  `data.code_id`; request-level `-32700`/`-32600`/`-32601`/`-32602` mean the
  request could not be dispatched. Codes never change meaning.
- `TIMEOUT` is a soft bound on a synchronous call: the error is returned, but
  the worker keeps running in the process and may still write its outputs. For
  long analyses use `job_submit`/`job_status`/`job_result`/`job_cancel`, whose
  cancellation is cooperative and reaches a terminal state.
- The same capabilities are on the CLI (`biosuite tools`, `biosuite invoke`)
  and under `/agent/v1` (`tools`, `tools/{id}`, `health`, `invoke`, `jobs`).
- Results with no JSON form (for example a live figure) are replaced by a
  `{"$handle": ..., "$type": ..., "lossy": true}` marker with `lossless: false`.
  Handles live only in the server process and are not retrievable through the
  twelve tools; choose capabilities whose output schema is JSON for agent use.
- Setup and the full protocol are in `docs/mcp_quickstart.rst`.

## Limits

- Local by default: every analysis engine runs in-process and needs no network
  at runtime, and unit tests never reach the network.  The exceptions are
  opt-in and explicit: the interactive database-search and fetch options
  (`search_ncbi`/`search_uniprot`/`search_pdb`/`search_kegg`/`search_ensembl`/
  `search_all` and the matching `fetch_*` helpers, plus the enrichment lookups)
  contact public scientific databases when the user asks for a remote source,
  and the API server listens on a socket.  `blast` is not one of them: it runs
  local BLAST+ (with a built-in k-mer fallback) and never contacts a remote
  service.  Treat a run as offline unless a command names a remote database.
- Do not parse human-readable CLI output; use `manifest` for machine-readable
  discovery and the REST API for structured results.
- The interactive menu has 117 options; only the 24 documented subcommands are
  non-interactive.
- Plugin capabilities (including the built-in offline ML models) are visible to
  `tools`, `tools describe`, `invoke`, the MCP gateway tools and `/agent/v1/*`
  with ids of the form `plugin.<plugin>.<capability>`. The static catalog
  manifest stays the reviewed 341-entry contract; plugin capabilities are an
  additive overlay (`plugin_total` in `gateway_health`).
- Manifest content is deterministic: do not add versions, timestamps or
  availability to it — those belong to `doctor`/`discover_availability`.

## Examples

```console
$ biosuite manifest | python -c "import json,sys; m=json.load(sys.stdin); print(m['total'], m['schema_version'])"
$ biosuite doctor; echo "exit=$?"     # 0 = ready, 1 = required engine missing
```
