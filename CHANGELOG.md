# Changelog

## [8.0.1] - 2027-01-01

Test-only patch release. It makes the plugin-watcher removal tests portable on
Linux CI, where importing a plugin writes `__pycache__/` inside the plugin
folder and the old tests tried to `unlink()` every child. No product code
changed from 8.0.0.

### Fixed

- `tests/plugins/test_plugin_v2_watcher.py`: remove plugin folders with
  `shutil.rmtree` instead of unlinking each child, so the three removal tests
  pass on POSIX runners (Python 3.10-3.13) as well as on Windows.
- Version 8.0.1 across package metadata, citation, docs and the regenerated
  `AGENT_CAPABILITY_MATRIX.md`.

## [8.0.0] - 2027-01-01

Plugin and offline-ML release. It adds a headless, capability-based plugin
system, a lightweight on-device ML package with a real splice-site model, a
restyled Plugins & Offline ML GUI tab and one shared CLI/GUI vocabulary and
error envelope. The 45 `/api/v1` operations, the agent gateway contract, the
reviewed 341-entry capability manifest and every existing scientific result are
unchanged.

### Added

- **Headless plugin system** (`biosuite/plugins/`): `PluginManifest` and
  `PluginCapability` with JSON Schema validation, directory discovery
  (`BIOSUITE_PLUGIN_PATH`, `.biosuite/plugins`, `~/.biosuite/plugins`), a
  thread-safe `PluginRegistry` with `plugin.<name>.<capability>` ids, a
  `PluginWatcher` for hot-reload without restarting, and worker isolation
  (`isolation: "worker"`, `timeout_seconds`, optional `memory_limit_mb`) with
  `CAPABILITY_TIMEOUT` / `CAPABILITY_CRASHED` error codes. Importing the
  package pulls the standard library only.
- **Offline ML package** (`biosuite/ml/`): vectorised k-mer features
  (`kmer_frequencies`, `kmer_matrix`), a safe NPZ format (`allow_pickle=False`,
  JSON model card, 1 MB budget), `KmerLogisticModel` (`predict_proba`,
  `predict` with abstain threshold, `explain`), a lazy `ModelRegistry` and
  scikit-learn training helpers (`train_kmer_logistic`, `fit_and_save`).
- **Real shipped model** `primate_splice_site_kmer` (6,045 bytes): donor (EI)
  vs acceptor (IE) 60-nt splice junctions from the UCI Machine Learning
  Repository "Primate splice-junction gene sequences" dataset (1,527 clean
  junctions; 762 donor, 765 acceptor), k=5, C=50, 5-fold stratified CV accuracy
  0.8887 (+/- 0.0124) and ROC-AUC 0.9564. The model card records the source,
  citation, preprocessing and limitations; `scripts/train_builtin_models.py`
  reproduces the weights. The two synthetic demo weights were removed.
- **CLI** (`biosuite plugin` / `biosuite ml`): `plugin list [--json]`,
  `plugin load <dir>`, `plugin run <id> [JSON|-]`, `plugin watch [dirs...]
  [--interval N] [--once]`, `ml list-models [--json]`, `ml predict <model>
  <sequence>` and `ml train <fasta> <labels> <out.npz> [--k N] [--alphabet]`.
- **GUI**: 12th tab "Plugins & Offline ML" built on the existing design system
  (two cards, themed ComboBox/CheckBox/Switch, `_action_button` variants,
  `_input_entry`), with CLI-aligned capability labels, a CLI command hint, a
  loading state, schema-driven forms and Load plugin / Reload / Watch folders /
  Train model / Plot result / Copy JSON actions.
- **Interactive prediction chart** (`biosuite/ml/viz.py`): palette-aware Plotly
  probability bars using the active dark/light theme tokens, opened through the
  existing `_show_interactive_plot` bridge.
- **Shared messaging and vocabulary** (`biosuite/plugins/messaging.py`,
  `vocabulary.py`): one `{"error": {"code", "message", "details"}}` envelope and
  one set of action names used by the CLI, the GUI and the agent overlay.
- **Agent/catalog overlay** (`biosuite/capabilities/plugin_overlay.py`): plugin
  capabilities are discoverable and invocable through `tools`, `invoke`, MCP
  and `/agent/v1/*` (343 descriptors: 341 static + 2 plugin);
  `gateway_health` adds `plugin_total` and `plugin_capabilities`. The static
  341-entry catalog and its manifest hash are unchanged.

### Changed

- `biosuite plugin list` prints the CLI-aligned label next to each capability
  (`plugin.ml.predict_sequence  ->  ml predict`).
- CLI and GUI failures render the same JSON error envelope; local form
  validation errors map to `INVALID_ARGUMENTS` with a field-specific message.
- Version 8.0.0 across package metadata, citation, docs and the regenerated
  `AGENT_CAPABILITY_MATRIX.md`.

### Tests

- 11,123 passed, 24 skipped, 0 failed; 100.00% statement and branch coverage
  (26,018 statements, 8,390 branches). New tests cover the plugin manifest,
  registry, discovery, headless import, watcher, worker isolation, messaging,
  vocabulary, ML features/format/models/training, the ML visualization and the
  GUI tab; the static 341-entry catalog manifest remains byte-identical.

## [7.3.0] - 2026-12-30

Sequence performance release. `gc_content`, `reverse_complement` and the shared
nucleotide validator now run on C-level string operations, and a local
comparative benchmark harness was added for the JOSS submission. The 45
`/api/v1` operations, the agent gateway, the capability manifest and every
existing scientific result are unchanged.

### Added

- **Local benchmark harness** (`benchmarks/engines/compare_performance.py`,
  `benchmarks/README.md`): compares parsers, sequence functions and pairwise
  alignment against Biopython with per-case child processes, median wall time,
  `tracemalloc` peak, RSS delta and SHA-256 output digests. `small` and `medium`
  scales run on a 4-core / 8 GB machine. `benchmarks/datasets/` and
  `benchmarks/results/` are git-ignored so generated inputs and raw reports
  never enter history.

### Changed

- **`gc_content` is ~35x faster** (78.6 ms -> 2.3 ms on a 300 kb sequence) and
  uses 12x less traced memory: `str.upper()` plus `str.count` replaces the
  NumPy `U1` array built from `list(seq)`. It is now 2.1-2.4x faster than
  Biopython's `gc_fraction` instead of 17x slower.
- **`reverse_complement` is ~10-12x faster** (11.5 ms -> 0.93 ms at 300 kb): the
  complement table is built once at import (`_COMPLEMENT_TABLE`) instead of
  rebuilding `str.maketrans` on every call.
- **`validate_nucleotide_sequence` runs in C**: a `str.translate` delete table
  (`_NUCLEOTIDE_DELETE`) replaces the per-character Python set comprehension.
  Callers such as `translate` gain ~1.3x as a side effect.
- Outputs are byte-identical to 7.2.0 and to Biopython (digest check on every
  benchmark case); coverage stays at 100.00% branch.

## [7.2.0] - 2026-12-28

GUI theme rework and layout fixes. Four themes (Dark, Light, Green Cyber,
Purple Cyber), a clearer button hierarchy, and fixes for the sidebar search gap,
the status strip width and the clipped Sequence button row. The 45 `/api/v1`
operations, the capability manifest and every existing result are unchanged.

### Added

- **`save_figure(fig, path, *, dpi=None, fmt=None)`** in
  `biosuite.plotting.plot_api` — one export path for matplotlib and Plotly
  figures: the extension (or `fmt=`) picks PNG, PDF, SVG or TIFF, plus HTML for
  Plotly. Interactive figures export statically through the optional `kaleido`
  package (`pip install "biosuite-ultra[export]"`), with an actionable error
  naming the extra when it is missing. `output_html="plot.pdf"` / `".svg"` now
  produce that format instead of `plot.pdf.png`, and the GUI save dialog offers
  TIFF alongside PNG, PDF and SVG.

### Changed

- **GUI themes reworked.** Four palettes ship: `dark` (new default: neutral
  surfaces with a teal accent) and `light` (reworked: light sidebar, neutral
  borders, teal accent), with `dark-green` and `dark-purple` kept as the
  optional Green Cyber and Purple Cyber themes. `light-blue` is retired; a
  stored config that still names it falls back to the default theme. Every text
  token and its paired foreground token meet WCAG AA (4.5:1) on its surface,
  enforced by `tests/gui/test_gui_themes.py`.
- **Button hierarchy and dialogs.** `_action_button` supports primary,
  secondary, ghost, danger and success variants; each card has one filled
  primary action and peer actions are outlined. New palette tokens
  `on_accent`, `on_danger`, `danger_dim`, `success_dim`, `warning`, `info` and
  `border_focus`; dialogs use them instead of hard-coded colours.
- **Sidebar, status bar and typography.** Sidebar labels are plain text (the
  window title follows), section labels are 10pt, the font scale is
  11/12/14/18/24, inputs get a neutral border with an accent focus ring, and
  the status bar shows the active theme at the right edge.
- **README and CLI help.** GUI screenshots added under "See it in action";
  `biosuite --help` now lists the agent gateway commands (`tools`, `invoke`,
  `mcp`), the README subcommand list includes `search`, and stale figures
  (skip count, source size, citation date) were refreshed.
- **API reference covers every public module.** `docs/api/index.rst` now lists
  all 44 `biosuite.core` modules, the three `core.workflow` modules and all 12
  plotting modules (60 `automodule` entries, was 15), with ten runnable quick
  examples and docstring gaps filled in the ten priority modules (cloning,
  CRISPR, databases, single-cell, NGS).  Sphinx builds with zero warnings:
  `napoleon_use_ivar` stops duplicate dataclass attribute entries, `docs/_static`
  exists, and malformed docstring markup in cloning, popgen, expression,
  md_simulation, plugin, provenance and workflow.batch was corrected.

### Fixed

- **Pairwise alignment memory reduced ~16x.** `needleman_wunsch` and
  `smith_waterman` keep two rolling score rows and a one-byte traceback matrix
  instead of two full int64 matrices: a 15,000 x 15,000 pair peaks at ~216 MiB
  instead of ~3.4 GiB (measured with tracemalloc, 3.4 s / 4.6 s on the release
  machine). Outputs stay byte-identical to the full-matrix implementation on
  randomised, gapped and tie-heavy inputs, and a regression test guards the
  memory bound.
- **Sidebar search left a 200px gap.** The empty results frame was always
  packed and kept CTkFrame's default height; it is now packed only while a
  query has matches.
- **Status bar theme label was clipped.** The theme label is packed before the
  expanding status text and the strip is packed before the content frame, so
  both labels keep their full width.
- **Sequence tab clipped its Copy button.** The four analysis buttons use an
  equal-width grid and Copy sits on its own row.
- **Plotting test config leak.** Three plotting test fixtures popped
  `config['quiet']` in teardown even when the key was absent, removing the
  default for later tests in the same worker; `export_all_to_folder` now
  restores the exact prior state and a regression test covers it.
- **Sandbox symlink test on Windows.** Skips when the host cannot create
  symlinks (WinError 1314) instead of failing.
- **Theme switch test flakiness.** The test locates its zero-delay rebuild
  callback in the queue rather than assuming it is first.
- **Path-resolver escape branch covered on Windows.** The symlink-escape guard
  in `resolve_user_path` is now also tested by simulating the escaping realpath,
  so the 100% branch-coverage gate holds on hosts that cannot create symlinks.
- **Input focus-ring callbacks tolerate a missing event.** A live session logged
  `TypeError: ... missing 1 required positional argument: 'e'` when Tk invoked
  the bound command without the event object; `_focus_ring` now takes the event
  optionally and a regression test covers both call shapes.

## [7.1.0] - 2026-12-07

External Agent Gateway. Existing scientific results, the 45 `/api/v1`
operations, the 117-option menu, the 22 direct subcommands and the 11 GUI tabs
are unchanged; the capability manifest is byte-identical to v7.0.1.

### Added

- **Agent descriptors for the whole catalog.** `biosuite.capabilities.agent_schemas`
  (with the generated `agent_schemas.json` sidecar, descriptor schema 1.1.0)
  describes all 341 ids with JSON Schema, safety class, invocation mode and the
  reviewed `path_modes` of every file-system parameter: 306 invocable (225
  synchronous, 81 job-capable) and 35 `unsupported` with the reason. The suite
  re-derives the sidecar and fails on drift.
- **Sandboxed invoker.** `biosuite.agent` validates arguments against the
  published schema, resolves file paths inside `BIOSUITE_AGENT_SANDBOX`
  (`PATH_NOT_ALLOWED` on escape), refuses network use, enforces payload and
  timeout limits, and reports stable error codes.
- **Idempotency.** `IdempotencyCache` replays a finished result for the same
  key and fingerprint and refuses a reused key with different arguments
  (`IDEMPOTENCY_CONFLICT`).
- **MCP server over stdio** (`biosuite.mcp`, `python -m biosuite.mcp`,
  `biosuite mcp`): JSON-RPC 2.0, revisions `2025-06-18`/`2025-03-26`/
  `2024-11-05`, twelve tools, three resources, optional
  `BIOSUITE_AGENT_TOKEN` authentication.
- **`/agent/v1` REST surface**: `tools`, `tools/{id}`, `health`, `invoke`,
  `jobs`, `jobs/{id}`, `jobs/{id}/result`, `jobs/{id}/cancel`.
- **CLI**: `biosuite tools [query]`, `biosuite tools describe <id>`,
  `biosuite invoke <id> [JSON|-]`, `biosuite mcp`. The command router accepts
  `tools` and `invoke` without changing any existing option.
- **Docs**: `docs/mcp_quickstart.rst`, an agent-gateway section in the README
  and `docs/for_agents.md`.

### Changed

- `biosuite.api.job_executor` keeps the legacy `/api/v1/jobs` allowlist at
  `sequence.gc_content` and adds the descriptor-derived agent job allowlist for
  `/agent/v1/jobs`.
- The API lifespan drops the cached gateway before closing the job store, so a
  restarted application never reuses a closed store.

### Fixed

- **Base install stays alive when jobs are requested.** Without the `[api]`
  extra, the first job tool used to end the MCP process through the API
  dependency guard; `open_job_executor` now catches that guard and the job
  tools answer with a structured `JOB_NOT_FOUND` while discovery and
  synchronous calls continue. The quickstart and README say the extra is
  required for jobs.
- **Every caller-supplied path is confined.** The reviewed `path_modes` cover
  `output_*`, `*_r1`/`*_r2`, `reference`, engine `database` names and the
  input/output direction of `index_dir`/`index_file`; output directories are
  created inside the sandbox, input directories are accepted, and output
  collisions or directory/file mismatches are `PATH_NOT_ALLOWED` instead of a
  raw exception.
- **REST discovery pages the whole catalog.** `/agent/v1/tools` used to cap at
  the first 50 of 341 entries while reporting `total: 341`; `cursor` now walks
  every match, and searches accept a validated `offset`.
- **Idempotency waiters no longer block for an hour.** Aborting a failed
  keyed call wakes an identical concurrent caller immediately with a retryable
  `EXECUTION_ERROR`, and arguments that cannot be fingerprinted as JSON are
  `INVALID_ARGUMENTS`.
- **Token documentation matches the protocol.** The token gate is documented
  for hand-written JSON-RPC clients that can send `params.token`; standard MCP
  clients run without it, and the misleading `mcpServers` example no longer
  sets a token that the client cannot present.
- `docs/for_agents.md` states the 81 agent job capabilities, not 12, and
  documents lossy `$handle` results.

### Known limits

- GUI behaviour is covered by the automated Tk tests; a human visual pass
  remains part of the release checklist.
- Real GitHub CI (3.10–3.12) is the final platform gate; the local release
  verification ran on Windows/Python 3.13.

## [7.0.1] - 2026-12-04

Documentation and package-metadata patch. No analysis code, API route, CLI
behaviour, capability entry or scientific algorithm changed.

### Changed

- README/DEVELOPMENT/DEPLOY now describe 7.0.0 as released and CI-verified;
  pre-release placeholders are gone.
- The PyPI long description is refreshed from the final release README.
- Package version advanced from 7.0.0 to 7.0.1 so PyPI can receive the
  corrected metadata without reusing a published version.

## [7.0.0] - 2026-11-27

Quality and platform release. No new analysis modules, API routes, capability
entries or scientific algorithms; the 341-entry capability catalog and its
manifest are byte-identical (`b5b5b9b0…`), and the direct-command count stays 22.

### Added

- `python -m biosuite` — a module entry point delegating to the same
  `main_cli` as the console script (it used to fail with
  `No module named biosuite.__main__`).
- `windows-smoke` CI lane (Python 3.12) for CLI, path, encoding and module
  tests; the GUI part reports BLOCKED when the runner has no desktop session.
- A named release-gate CI step running the oracle and wire-contract tests.
- `tests/test_readme_examples.py` executes every fenced Python README block.
- `tests/test_paths_and_encoding.py` covers spaces, non-ASCII names, CRLF, BOM
  and a non-UTF-8 console.

### Fixed

- QA-004: one-sequence CLI commands (`sequence`, `seq1`, `seq2` operands)
  accept a FASTA or plain-text file, or `-` for standard input. Literal
  sequences are unchanged; multi-record FASTA, empty input, a directory, a
  missing path and a terminal on `-` are exit-2 user errors with no traceback.
  `blast` keeps `query`/`database` as paths.
- Windows: a dot-only sequence literal such as `...` resolved to a directory
  and was rejected; a directory whose name is entirely sequence characters now
  stays a literal, while other directories remain clear usage errors.
- CLI launch is GUI-first on an interactive terminal and falls back to a plain,
  no-colour menu when Tk or a display is unavailable; `--cli` forces the plain
  menu. Legacy Windows consoles no longer print raw ANSI escape codes.
- QA-008: the sidebar scrolls with the mouse wheel on Linux (`Button-4`/
  `Button-5` routed to its canvas from any child widget).
- QA-005: switching theme shows a themed overlay and rebuilds on the next idle
  slice instead of leaving the window blank. No stale-button change: the
  `Export All` `success` colour is semantic and intentional.
- `docs/for_agents.md` no longer claims the package never uses the network; it
  documents the local default and the explicit database paths.

### Changed

- Source tree: 106 modules (was 105).

No public API removal or silent contract change.

## [6.5.2] - 2026-11-26

Patch release completing the 6.5.1 QA-003 fix. The 6.5.1 guard lived in
`server.py`, but `python -m biosuite.api.server` imports the `biosuite.api`
package before that module runs, so a missing fastapi still produced a raw
traceback from `biosuite/api/__init__.py`. 6.5.2 moves the guard to the
package's API-dependency imports and adds a subprocess regression test with a
fake fastapi.

### Fixed

- `python -m biosuite.api.server` prints the `pip install "biosuite-ultra[api]"`
  instruction instead of a raw `ModuleNotFoundError` when the API extra is
  absent.
- A subprocess test runs the real `python -m` entry point with a missing
  fastapi and asserts the guidance is printed without a traceback.

No public API, scientific-result or capability-catalog changes.

## [6.5.1] - 2026-11-26

Patch release for the independent 6.5.0 QA audit. No API or scientific
behaviour changes; the fixes cover the shipped examples, the server entry
point, optional-dependency guidance and numeric-file handling.

### Fixed

- Example notebooks 01 and 02 now use the current API; all five shipped
  notebooks execute in CI.
- `python -m biosuite.api.server` honours `--host`, `--port`, `--reload` and
  `--no-reload`, and rejects unknown arguments instead of silently binding 8000.
- A missing API dependency now prints the `pip install biosuite-ultra[api]`
  guidance instead of a raw `ModuleNotFoundError`.
- `volcano` numeric-file input ignores a single header row instead of counting
  it as a skipped data line.
- The tabular input contracts for `gwas`, `manhattan`, `volcano` and `pca`
  are documented in the CLI help and README.

### Deferred to 7.0.0

- File/stdin input for one-sequence CLI commands (QA-004).
- Theme-switch repaint latency and Linux Tk sidebar wheel scrolling
  (QA-005, QA-008); both need Windows visual verification.

## [6.5.0] - 2026-11-26

Feature release covering workstreams WS1–WS9: a capability catalog with MCP
projection, API compatibility hardening, opt-in scoped API keys, owner-isolated
persistent async jobs with full-suite provenance recording, and an
agent-facing contract surface (`manifest` / `doctor` CLI subcommands plus a
packaged byte-stable manifest). Route, command, menu, module and test-file
counts are unchanged by this release: 45 API routes, 22 CLI commands, 117 GUI
menu options, 105 source modules (47 analysis), 481 test files, 100% statement
and branch coverage of `biosuite/` (22,599 statements / 7,254 branches). The
tagged tree carries 10,486 tests; the final two are direct async submit-route
tests added so the coverage gate measures the route deterministically on
Python 3.11.

### Added

- **Capability catalog, discovery and MCP projection (WS1)** — 341 catalog
  entries with search/filter discovery and an MCP tool projection. Of these,
  **4 entries are schema-complete MCP tools** (with full input schemas) and
  **337 are metadata-only** (catalogued and discoverable, but not exposed as
  MCP tools in 6.5.0; input/output schemas and fallback metadata for the full
  catalog are deferred — see `docs/for_agents.md`).
- **API compatibility hardening (WS2)** — `X-Request-ID`-based request IDs on
  every response, a machine-readable error envelope (header
  `X-BioSuite-Error-Envelope: 1`), stable error codes
  (`blast_engine_unavailable`, `input_validation_failed`, …), and a frozen
  legacy `/api/v1/modules` body whose only sanctioned drift is the live-derived
  `total_endpoints` count (38 → 45 routes).
- **Opt-in scoped API keys (WS3)** — `BIOSUITE_SCOPED_KEYS="key:read;…"`
  grants per-key `read`/`execute`/`admin` scopes with downward inheritance;
  absent or empty means the legacy single-key full access, unchanged.
  Malformed scope configuration fails closed at import; scoped keys never
  leak key material and grant no JWT admin abilities.
- **Owner-isolated persistent async jobs (WS4)** — job records on disk under
  `.biosuite-jobs/`, owned per API key, with submission, status, result and
  cancellation routes (the four job routes served in 6.5.0).
- **CLI `manifest` and `doctor` subcommands (WS7)** — `biosuite manifest`
  prints the capability manifest; `biosuite doctor` reports environment
  health. `docs/for_agents.md` is the agent guide for both.
- **Packaged static manifest (WS7)** — the manifest ships inside the wheel via
  `importlib.resources` and is byte-stable across machines and working
  directories; a drift test fails CI if the generated and packaged copies
  diverge.
- **Job provenance recording (WS9)** — every terminal job outcome (success,
  failure, timeout, cancelled) records one bounded provenance step: capability
  module/function, parameters where any string collapses to
  `<string length=N>` (a 100,000-character sequence is never stored verbatim),
  a 200-character result summary, execution time, engine, mapped status,
  error, request ID and capability ID. Recorder failures are non-fatal.

### Changed

- **Post-hoc job execution budget** — API jobs run under a **5-second budget**
  (`EXECUTION_SECONDS = 5.0` in `biosuite/api/job_executor.py`) enforced
  after submission, with an **allowlist restricted to `sequence.gc_content`**;
  other capabilities are rejected at submission. The budget and allowlist are
  intentionally conservative for shared deployments.
- **CI/test contract (WS8)** — subprocess-level integration tests pin the
  CLI manifest/doctor contract, exit codes and every documented claim in
  `docs/for_agents.md` against the live code (22 subcommands, 117 menu
  options, 45 routes), and CI verifies the packaged manifest.
- **Optional extras** — the full suite reports **22 skips** for
  optional-dependency gaps (external engines and extras not installed in the
  baseline environment); they are environment skips, not failures.
- **Developer workflow** — running a *single* test file or node with the
  project's 100% coverage gate is not meaningful; use `--no-cov` for targeted
  runs (e.g. `pytest tests/test_documentation_accuracy.py --no-cov`) and
  reserve the `--cov-fail-under=100` gate for full-suite runs.

## [6.0.1] - 2026-11-14

Patch release. Fixes the CI regressions found after v6.0.0 was tagged; no API or
behaviour changes beyond the corrections below. The full suite stays at 100% branch
coverage of `biosuite/` (21,712 statements / 7,022 branches), and CI is green on
Python 3.10, 3.11 and 3.12 (tests, lint, security regression, package build).

### Fixed

- **GO enrichment ORA returned nothing when goatools was installed**
  (`enrichment.run_ora`): the study was constructed with `cutoff=`, but goatools names
  that parameter `alpha=` and rejects `cutoff=`, so over-representation analysis silently
  returned zero results on any install with the engine present (including CI). Now passes
  `alpha=`, and the local mocks match the real signature so the suite catches this class
  of bug.
- **A flat regression series was annotated as a fit on older scipy**
  (`utils.add_regression_eq`): the guard suppressed the annotation only when scipy
  returned a NaN r-value. Older scipy (the Python 3.10 CI resolver) answers a degenerate
  flat y-series with finite coefficients (slope 0, r-value 0, p-value 1), so a meaningless
  "y = 0.000x + 3.000, R² = 0.000" line was drawn as a fit. The guard now rejects on the
  y variance directly, mirroring the existing distinct-x guard, on every scipy version.
  A regression test mocks the finite old-scipy answer to prove the guard does not rely on
  NaN; the existing flat-series test is unchanged.

### Changed

- Behavior-preserving lint fixes across 23 `biosuite` modules to clear the Ruff `E9,F,B`
  hard gate: `zip(strict=False)` (B905), `warnings` `stacklevel=2` (B028), removed
  placeholder-free f-strings (F541), and unused loop variables renamed (B007). In
  `sequence_viewer` the row index is captured before `break` so the rename keeps post-loop
  behavior.
- Hardened 15 environment-specific test assertions without weakening any check (Newick
  branch-length formatting, Python error wording, platform errno text, matplotlib 3.11
  `labels` removal, 3.13 docstring dedent, headless `-alpha`, and goatools/umap/Windows
  preconditions forced deterministically instead of assumed from the host). Refactored a
  3.12-only multi-line f-string to 3.10-compatible form and bound the mocked umap reducer
  with `raising=False` so the downsampling positive control runs without umap-learn
  installed.

## [6.0.0] - 2026-09-30

Audit-remediation release. Every item below was either reproduced in code before being
changed and re-measured after, or found by comparing an implementation against an
independent reference (Biopython, statsmodels, REBASE, or a scanner written for the
purpose). `audit_output/PROGRESS.md` records the commands and raw output per step; the
21 scripts in `audit_output/evidence/` re-run the measurements and all exit 0.

### Fixed - scientific correctness

- **Restriction enzyme database**: 14 of the 164 recognition sequences that BioSuite
  shares with REBASE did not match it — BanII `GRAGCY`→`GRGCYC`, RsrII `CGGACCG`→`CGGWCCG`,
  MspA1I `CMGCAG`→`CMGCKG`, HpyCH4III `ACGT`→`ACNGT`, DraIII `CACGTG`→`CACNNNGTG`,
  BaeI, BtgI, BtgZI, CviJI, DrdI, EarI, EciI, HpyAV, XcmI. Those enzymes reported cuts at
  sites that do not exist and missed sites that do; the whole table now agrees with REBASE
  and a test fails if it drifts. Cut *offsets* were deliberately not rewritten from
  Biopython's printed `elucidate()` form, which mis-reads blunt ends: only the 10 enzymes
  verified against REBASE claim a geometry, the rest report `unverified`.
- **Cox PH summary** (`survival.cox_ph_summary`): a covariate whose median equals its mode
  (`[1,2,2,2]`) emptied the high group and produced `hazard_ratio = 0.0` with
  `median_high_group = inf`; with no observed events it produced `nan`; plain lists raised
  `TypeError`. The split falls back to ranks when the median split degenerates, an
  unobserved median yields `hazard_ratio = None` plus an explicit `message`, and lists are
  accepted like `kaplan_meier` always did.
- **Log-rank p-values**: `1 - chi2.cdf(...)` underflowed to exactly `0.0` from about
  chi2 = 100 upward, so a strong difference was reported as p = 0.0. Now `chi2.sf`, and the
  result keeps significant digits instead of rounding a genuine 1e-15 to 0.0. Measured on
  survival data: p 0.0 → 3.7494e-08 with the hazard ratio unchanged.
- **ML preprocessing leakage** (`bio_ml`): `StandardScaler.fit_transform` ran over the whole
  matrix *before* the split and cross-validation then scored that pre-scaled matrix, so
  held-out rows shaped the transform they were evaluated under. The scaler is now a step
  inside a `Pipeline` in all three trainers. Reported honestly: the metric effect is real
  for an SVM (ΔAUC ≈ 0.003 on data built to show it) and provably zero for a RandomForest,
  because per-feature scaling is monotone and axis-parallel splits are invariant to it — the
  audit's "0.55+ AUC on noise" claim did not reproduce, in either version of the code.
- **Differential expression**: Welch t-tests now run on `log1p` counts, which is the scale
  where the test's assumptions hold for count data, and the negative-binomial helper no
  longer describes itself as DESeq2-equivalent.
- **Variant calling**: unmapped/secondary/duplicate/QC-fail flags are excluded, base
  comparisons are strand-agnostic, REF comes from the reference file when given, and
  DEL/DUP windows no longer overrun the sequence end.
- **I/O**: gzip/bz2 inputs are actually decompressed (the sniffers detected them and every
  parser then read binary noise), BOMs are consumed, FASTQ records whose quality length
  disagrees with the sequence are rejected rather than silently truncating, and GFF
  attributes no longer collide with reserved column names.

### Fixed - resources, lifetime and thread-safety

- **matplotlib figure lifetime**: `utils.ask_save_plot` and the batch exporter's own saver
  now close the figure they saved, in every branch including a declined prompt or a failed
  write. Measured end to end: `export_all_to_folder` writes 29 PNGs and leaves **0** live
  figures (before: one per plot, tripping matplotlib's own `max_open_warning`); the PDF
  batch behaves the same and no page is lost.
- **Import side effects**: `biosuite.core.cloning` no longer calls `matplotlib.use("Agg")`.
  Importing an analysis module used to move the whole process to a non-interactive
  backend, silently killing Jupyter and GUI plots; the headless choice now lives in
  `biosuite.api`, where it is actually true, and is covered by a scan that rejects any
  future library module doing it.
- **External tool work directories**: `ml_phylogeny.build_tree` removed its temporary
  directory only when the engine failed; five successful runs left five directories behind.
  Every path is now guarded by `try/finally` — measured 5 → 0 for both success and failure.
- **`CachedResult`** is thread-safe: one `RLock` (reentrant, so a cached function may call
  itself) guards the cache and is held while the function runs, so eight concurrent callers
  of a key compute once instead of eight times.
- **Process pool selection**: `parallel_submit` had no picklability guard, unlike
  `parallel_map`. The rule is now one shared helper used by both.

### Fixed - security and the API

- **`/health`** is reachable without a credential and is exempt from the shared
  100/minute budget (FIX-23; previously an unauthenticated monitor could exhaust the budget
  and lock a legitimate client out — measured: 120 keyed pings all answered 429).
  Anonymous callers get `{"status", "timestamp"}` only; version and module inventory still
  require the key, so opening a probe did not open a fingerprint.
- **`HTMLReport`** escapes titles, subtitles, stats, free text, error and success messages,
  and generates url-safe anchor ids; `content` remains markup by documented contract, so
  plots and tables still render. Three injection markers survived into the generated HTML
  before this change.
- Startup still refuses to bind a socket without `BIOSUITE_API_KEY`,
  `BIOSUITE_JWT_SECRET` and `BIOSUITE_ADMIN_PASSWORD`; the README security section now
  describes the `/health` exception correctly instead of claiming every endpoint is keyed.

### Fixed - input and output encoding

67 text-mode I/O sites in 22 files depended on the machine's ANSI code page. Measured on
Windows (cp1252): writing a non-ASCII sequence name raised `UnicodeEncodeError` outright,
and reading a UTF-8 BED or FASTA silently renamed the user's data. Text files now state
`encoding="utf-8"`; the same class of bug in the test harness is fixed too.

### Fixed - dependencies and tooling

- `pydantic` is declared in the `api` extra: it is imported directly, not only through
  FastAPI. An AST check now asserts that every import-time dependency of `biosuite.api` and
  `biosuite.gui` is installed by the core requirements or the matching extra.
- The audit's suggestion to uncomment `customtkinter` in `requirements.txt` was rejected
  with evidence: it is already declared in the `gui` extra and `requirements.txt` documents
  its optional blocks as reference-only, so the change would have given a GUI dependency to
  every headless install.
- Optional-dependency tests skip instead of failing (`tests/core/test_enrichment_fixtures.py`),
  and `EnrichmentReport.engine` now records which backend actually ran, so "goatools is
  missing" can never again be read as "nothing was enriched".
- External engines: RAxML-NG gets `--prefix` (not the IQ-TREE `-o`, which means outgroup),
  its exit status is checked, and a requested engine that is absent or fails warns before
  falling back to neighbour-joining instead of returning a silently non-ML tree.

### Changed - breaking

- `cox_ph_summary` can return `hazard_ratio=None` and adds `split` / `message` keys.
- `EnrichmentReport` has a new `engine` field; `PhyloResult.tree_file` is no longer set to a
  path inside a temporary directory that the call deletes — the tree is in `newick_tree`.
- `utils.ask_save_plot` closes the figure it was given. Code that routed a figure through it
  and then displayed that figure must keep the `Figure` returned by the plot function.
- `/health` answers unauthenticated with a reduced payload.

### Added - tests and verification

425 regression tests in nine files, including an accuracy suite that compares reverse
complement over every IUPAC string up to length 3, translation over all 64 codons, GC
content, Benjamini-Hochberg against `statsmodels` to 1e-12, Needleman-Wunsch and
Smith-Waterman scores against `Bio.Align.PairwiseAligner`, and every enzyme's recognition
positions against an independent scanner. `tests/api` is now collectable and passing
locally (126 tests) once the API extras are installed; six `tests/cli` tests that had never
run to completion on Windows pass now. A line-by-line review of all 90 source modules
strengthened 107 weak tests, removed unused imports, and wired the sam/bcf/newick/bigwig
readers. Final measured gate: **9,068 passed / 17 skipped / 0 failed**, with **100% branch
coverage** of `biosuite/` (21,711 statements / 7,022 branches, 0 missing or partial),
doc-accuracy tests 35/35 and the security smoke suite 4/4. The 17 skips are optional
scientific extras and platform-specific tests, each reported by `pytest -rs`.

### Added - features (Tier 1 & Tier 2)

Deferred core capabilities are now exposed on the existing CLI and GUI surfaces (Tier 1
and the 10-item Tier 2), with no new top-level interfaces: the interactive menu keeps
117 options and gains a search affordance, the GUI gains a robust search, and sectioning
uses the real module names. The same core functions back the library, CLI, GUI and REST
API, so results are identical across interfaces.

### Known and still open

Branch coverage of `biosuite/` is measured on every CI run, reported to Codecov, and stands
at 100% in the verified local run; CI does not yet enforce a hard `--cov-fail-under` gate.
`ruff check .` could not be installed in
this environment (network), so only `pyflakes` ran — 153 findings, none an undefined name;
`cli/menu.py` and `api/__init__.py` remain large; `peak_calling.py` keeps a third copy of
Benjamini-Hochberg; `bio_ml.select_features` selects on the full matrix; multi-allelic sites
with duplicate POS and depth-independent QUAL in variant calling remain; the GUI freeze
reported in Pass 6 is unreproduced; third-party data licensing (REBASE, KEGG, SILVA) is
documented nowhere.

## [5.5.0] - 2026-09-04

Correctness, security and reproducibility release.  Every item below was found
by an independent audit of the 5.5.0 testing snapshot and is covered by a
regression test that fails on the previous behaviour.

### Fixed - scientific correctness
- **Pairwise alignment**: the vectorised Needleman-Wunsch/Smith-Waterman DP
  read the horizontal predecessor from the previous row, producing scores that
  disagreed with a textbook scalar DP on 297 of 400 randomised inputs (and were
  sometimes *higher* than the true optimum, i.e. not achievable by any
  alignment).  Replaced with an exact max-plus prefix scan.
- **ChIP-seq peak calling**: peaks were emitted with a hard-coded
  `p_value=1e-5`, and the detection threshold was the 95th percentile of the
  sample's own signal, so uniform background noise yielded 115 "peaks".  Peaks
  are now called against a Poisson background model with computed p-values,
  Benjamini-Hochberg q-values and enrichment over background.
- **ChIP-seq coverage**: reads that started before a chunk boundary but
  extended past it were dropped, corrupting the pileup at every 5 Mbp boundary
  (up to 6.9x depth error).  Chunked coverage is now bit-exact against a dense
  reference at any chunk size.
- **Docking**: the built-in engine scored the input geometry once and then
  invented poses by adding Gaussian noise to the receptor centroid.  It now
  performs a seeded rigid-body search that scores every placement and
  penalises steric clashes; its scores are labelled as arbitrary units, not
  kcal/mol.
- **Multiple sequence alignment**: `auto_align` returned an empty conservation
  vector, and every external-tool alignment (Clustal Omega / MUSCLE / MAFFT)
  was silently discarded because `compute_conservation` was handed a Biopython
  object inside a blanket `except Exception`.
- **Differential expression**: mismatched `conditions` lists silently dropped
  samples; zero within-group variance produced a fabricated `p = 1.0`; gene
  names held in the DataFrame index were replaced by row numbers.
- **Workflows**: shared-context values overrode explicit step arguments,
  context and errors leaked between runs, and duplicate sample ids silently
  collapsed results.
- **Caching**: `CachedResult` keyed entries on `str(args)`, so two different
  large arrays shared a cache entry and one call returned the other's result.
  Keys are now content-addressed and eviction is a true LRU.
- `biosuite hwe` could never succeed: the registry passed three positional
  arguments to a function taking a single dict.

### Fixed - security
- **No working default credentials.**  `changeme-dev-secret` signed valid admin
  tokens and `changeme-dev-password` logged in.  Unconfigured secrets now fall
  back to random per-process values, admin login is disabled unless a password
  is configured, and the server refuses to start in production mode with
  missing or well-known credentials (`BIOSUITE_DEV_MODE=1` to override
  locally).
- **Remote code execution in the CLI** (menu options 92/93): user input was
  passed to `eval()`.  Function targets are now resolved from a whitelist or a
  `biosuite.module:function` path.
- **Arbitrary file read / path traversal** in the file endpoints: paths are
  confined to `BIOSUITE_DATA_DIR`, including through symlinks.
- **CORS**: any origin was reflected with `allow_credentials=true`.  The
  default is now a loopback allow-list; `BIOSUITE_CORS_ORIGINS` configures
  real deployments and a wildcard is never combined with credentials.
- Admin passwords are stored as salted PBKDF2-SHA256 hashes and compared in
  constant time; login is rate-limited and locked out after repeated failures;
  credentials in query strings are deprecated.
- `/docs`, `/redoc` and `/openapi.json` require the API key unless
  `BIOSUITE_DEV_MODE` or `BIOSUITE_PUBLIC_DOCS` is set.
- The bundled server binds loopback by default (`BIOSUITE_API_HOST` to change).
- User configuration - which holds third-party API keys - moved out of the
  source tree into the user config directory, written atomically with mode
  0600.  `biosuite_config.json` is no longer tracked in git.

### Fixed - robustness
- An exception in any interactive CLI action no longer terminates the session;
  Ctrl-D/Ctrl-C exit cleanly; usage errors report exit code 2 with a usage
  line instead of a traceback.
- `biosuite.api.server:app` - the ASGI target documented in the README and used
  by the container - now exists.
- Provenance recording is thread-safe, serialises numpy/pandas parameters and
  escapes HTML in exported reports; the API uses one application-scoped
  tracker instead of a per-request one.
- Malformed API request bodies produce 4xx responses instead of 500s.
- Matplotlib figures and temporary plot files are managed and pruned.

### Changed
- `customtkinter` moved from a hard dependency to the `gui` extra; importing
  `biosuite.gui` no longer requires tkinter until a GUI object is used.
- Dependency constraints gained upper bounds; the unsatisfiable `cobra>=3.0`
  in the `bio` extra was corrected to `cobra>=0.26`.
- CI runs on `testing/**` and `release/**` branches, installs the Tk bindings
  so the GUI tests actually execute, gates on `ruff --select E9,F,B`, runs the
  security regression suite as a hard gate, and checks version consistency.
- Container image runs as an unprivileged user, ships no build toolchain and
  has a health check; `docker-compose.yml` requires explicit secrets and
  publishes to loopback.
- `requires-python` narrowed from `>=3.9` to `>=3.10`, and the 3.9 and 3.13
  trove classifiers were removed, so the declared support matches the versions
  CI actually verifies (3.10, 3.11, 3.12).  The published 5.0.3 wheel already
  declared `>=3.10`; this aligns the source tree with it.

### Fixed - CI and static analysis
- The test workflow installed `python3-tk` but not the `gui` extra, which is
  where `customtkinter` lives.  Every module under `biosuite/gui` imports it,
  so the 141 GUI tests had never actually executed in CI.  The extra is now
  installed and a dedicated step fails loudly if the GUI dependencies are not
  importable.
- `goatools` was not installed in CI, so three known-answer enrichment tests
  failed.  The dependency is installed rather than the tests being skipped.
- The API path resolver relied on `ntpath.isabs()`, whose result for a bare UNC
  root differs between CPython 3.10 and 3.11+, producing a different HTTP
  status for the same input depending on the interpreter.  Absolute and UNC
  prefixes are now matched explicitly.
- CodeQL reported four High "uncontrolled data used in a path expression"
  findings against the file endpoints.  The resolver now validates the raw
  string against an allowlist before any filesystem call and then matches each
  component against the real directory listing, so untrusted text is never
  concatenated into a path.  This also closed real gaps: dotfiles such as
  `.env` inside the data directory were previously reachable, NUL bytes were
  not rejected by the resolver, and double-encoded traversal survived the
  single decode performed by the web framework.
- CodeQL reported three Medium findings for workflow jobs without a
  `permissions:` block; least-privilege `contents: read` is now set at workflow
  scope and on every job.
- The test suite republishes its summary as workflow annotations, so failures
  are visible without downloading raw logs.

### Documentation
- README rewritten against the current tree; every count is now measured
  (47 analysis modules, 105 public plotting functions of 123 total, 169
  restriction enzymes, 11 GUI tabs, 99 CLI menu options, 38 REST endpoints)
  and asserted by `tests/test_documentation_accuracy.py`.
- Removed stale and unverifiable claims, including "1,444 tests", "117 CLI
  options", "40 endpoints", "26"/"36+" visualization types, "43K+ lines",
  "53 analysis modules", superlatives and marketing language.
- Hard-coded `v4.0` version strings in the CLI `--help` banner, the GUI About
  dialog and the GUI help tab now derive from `biosuite.__version__`; the help
  tab's "52+ analysis modules" claim was corrected to the measured 47.
- `SECURITY.md` updated: supported versions now reflect the 5.x series, and it
  documents credential handling, the required environment variables and the
  credential-rotation requirement.
- `CITATION.cff`, `AGENTS.md`, `docs/index.rst` and the package description
  synchronised; the Sphinx toctree no longer references five documents that do
  not exist.

### Known limitations
- **BSU-022 is only partially fixed.**  Always-true assertions,
  defect-documenting tests and `(200, 500)` status tolerances were removed, but
  roughly 297 shallow `assert x is not None` assertions remain, mostly under
  `tests/plotting/`.
- Coverage is measured in CI but no coverage threshold is enforced, and the
  project does not claim full coverage.

### Security notice
Any deployment that ran a previous version with the shipped defaults must
treat its API key, JWT secret and admin password as compromised and **rotate
them**.  Tokens signed with the old secret remain valid until it is changed.


## [5.0.0] - 2026-08-28

### ✨ Type Safety (BREAKING)
- **100% type hint coverage** across all 49 `biosuite/core/` modules
- Added `from __future__ import annotations` to all core modules
- Full return type annotations on all public and private functions
- Comprehensive parameter typing with `Optional`, `Dict`, `List`, `Tuple`, `Any`
- Zero runtime behavior changes — purely static analysis improvements

### 📊 Coverage Summary
| Metric | Before (v4.2.5) | After (v5.0.0) |
|--------|-----------------|----------------|
| Files ≥80% typed | 23/49 (47%) | **49/49 (100%)** |
| Tests passing | 1,421 | **1,421** ✅ |
| Untyped functions | ~200+ | **0** |

### Modules Updated
- `assembly.py`, `bayesian_phylogeny.py`, `blast.py`, `databases.py`
- `msa.py`, `read_aligner.py`, `trimming.py`, `utils.py`
- Plus 41 additional core modules from prior releases

### 🔒 Compatibility
- Python 3.9+ (unchanged)
- All existing APIs remain backward compatible
- No breaking changes to function signatures or behavior


All notable changes to BioSuite Ultra will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [4.2.5] - 2026-08-09

### Fixed
- Reverted from the unstable v5.0.1 line back to the stable 4.2.x series
- All 41 registered plotting entries verified working end-to-end
- Version strings unified across `pyproject.toml`, `biosuite/__init__.py`, the REST API,
  the CLI banner, the GUI labels, `CITATION.cff`, `docs/conf.py` and the README
- `tests/test_api.py` no longer depends on a hard-coded absolute path, and reads the
  API key from the `BIOSUITE_API_KEY` environment variable
- Release archives (`*.zip`) are now distributed as GitHub Release assets instead of
  being committed into the repository

## [4.2.4] - 2026-07-22

### Fixed
- Missing `tkinter` import in `biosuite/gui/tabs/visualization.py`

## [4.2.3] - 2026-07-22

### Changed
- Plots now open in a dedicated window with a "Save As..." action instead of blocking
  the tkinter event loop via `plt.show()`

## [4.2.2] - 2026-07-22

### Fixed
- Deep bug-fix pass across the plotting and GUI layers

## [4.2.1] - 2026-07-21

### Fixed
- Heatmap and other plotting crashes

## [4.2.0] - 2026-07-21

### Changed
- General bug fixes and stability work

## [4.1.1] - 2026-07-09

### Added
- JOSS paper and bibliography for academic submission
- Zenodo DOI for citation
- Docker and Binder quick start instructions
- Comprehensive test suite
- CI/CD pipeline with GitHub Actions
- Extended validation against BioPython and R
- Supplementary File S1 for journal submission

### Changed
- Updated `CITATION.cff` with correct module counts
- Updated benchmark results on real hardware (i5-4590)
- Improved README with badges and quick start

### Fixed
- Corrected module counts in documentation
- Fixed dependency claims (external bioinformatics tools)
- Updated machine specifications for benchmarks

## [4.1.0] - 2026-07-07

### Added
- Dual-Mode architecture (external tools + pure Python fallback)
- 47 analysis modules
- 123 visualization functions
- GUI with 11 tabs
- CLI with 117 menu options
- REST API with 40 endpoints
- BioSuite Ultra publication paper

### Changed
- Renamed packages for PyPI compatibility
- Updated all documentation

## [4.0.0] - 2026-06-15

### Added
- Initial release of BioSuite Ultra
- Complete bioinformatics platform
- Multi-omics analysis support
