# BioSuite Ultra

[![CI](https://github.com/sahandtkod-byte/BioSuite-Ultra/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/sahandtkod-byte/BioSuite-Ultra/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/biosuite-ultra.svg)](https://pypi.org/project/biosuite-ultra/)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)](https://github.com/sahandtkod-byte/BioSuite-Ultra)
[![Docs](https://img.shields.io/badge/docs-GitHub%20Pages-blue)](https://sahandtkod-byte.github.io/BioSuite-Ultra/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

BioSuite Ultra is a pure-Python bioinformatics platform with **one reviewed capability catalog
for humans and AI agents**. The same functions power a Python library, CLI, desktop GUI, REST
API and an MCP agent gateway — so an analysis you explore by hand becomes a script, a service
or an agent tool call without a rewrite.

It ships 47 analysis modules, a 106-function plotting library, molecular cloning with 169
restriction enzymes, and reproducible workflows. The base install runs offline; external
engines and network access are opt-in.

| You are building... | Start with... |
|---|---|
| A student or researcher working interactively | `pip install biosuite-ultra` → `biosuite` (menu), `biosuite-gui`, or `import biosuite` |
| An application or service | REST API: 45 routes under `/api/v1/*` (`pip install "biosuite-ultra[api]"`) |
| An AI agent | MCP stdio (`biosuite mcp`, 12 tools) or `/agent/v1` (8 routes); discovery is built in |
| A reproducible pipeline | Python API + provenance + `workflow` / `batch` capabilities |

**At a glance:** 47 analysis modules · 341 catalogued capabilities (306 invocable) · 45 REST
routes · 12 MCP tools · 12 GUI tabs · 106 public plotting functions · 11,123 tests at 100.00%
branch coverage · Python 3.10-3.13 · MIT.

All 341 catalogued capabilities are described with exact JSON Schemas; 306 are invocable (225
synchronous, 81 job-capable) and every other id answers with a structured refusal and a
concrete reason.

---

## Overview

Most bioinformatics work involves stitching together a dozen tools with incompatible input
formats, installation requirements and output conventions. BioSuite Ultra takes the opposite
approach: a single installable Python package that covers the common analysis path end to end,
with no external binaries required for its core functionality.

Everything runs on the scientific Python stack (NumPy, SciPy, pandas, scikit-learn, Biopython,
matplotlib). Where an external tool such as BLAST+, MUSCLE or MAFFT is available, BioSuite will
use it; where it is not, a built-in pure-Python implementation takes over so that a pipeline
still runs. Those built-in engines are labelled as such in the code and in this document —
see [Scientific scope and limitations](#scientific-scope-and-limitations).

## Why BioSuite Ultra?

- **One dependency, not twelve.** `pip install biosuite-ultra` provides sequence analysis,
  alignment, phylogenetics, expression analysis, variant handling, cloning and plotting.
- **One core, five interfaces.** The same functions back the library, CLI, GUI, REST API and
  the MCP agent gateway, so an interactive exploration can be turned into a script, a service
  or an agent tool call without a rewrite.
- **Reproducibility is built in.** A provenance tracker records parameters and inputs, and
  pipelines are seedable and re-runnable.
- **Graceful degradation, honestly labelled.** Optional accelerators are used when present;
  the pure-Python fallbacks state their approximations rather than hiding them.
- **Tested and scanned on every change.** The suite runs on Python 3.10, 3.11, 3.12 and 3.13 in
  CI, with Ruff linting, a dedicated security-regression suite and a package build.

---

## Feature matrix

| Area | Capability |
|---|---|
| Sequence analysis | FASTA/FASTQ I/O, GC content, translation, reverse complement, ORF finding, codon usage, primer design, sequence validation |
| Alignment | Needleman–Wunsch and Smith–Waterman (exact DP), k-mer BLAST-style search, progressive MSA with optional Clustal Omega / MUSCLE / MAFFT back ends |
| Phylogenetics | p-distance, UPGMA, neighbour-joining, maximum-likelihood and Bayesian (MCMC) tree inference |
| Transcriptomics | CPM/TPM normalisation, differential expression, transcript quantification, GO/KEGG enrichment |
| Genomics / NGS | Read trimming, read alignment, assembly, variant calling, structural-variant and CNV detection, epigenomics and ChIP-seq peak calling |
| Single cell | scRNA-seq workflow (QC, normalisation, dimensionality reduction, clustering) via the optional `scanpy` stack |
| Population genetics | Allele and genotype frequencies, Hardy–Weinberg testing, F-statistics, GWAS |
| Proteomics & structure | Epitope prediction, structure handling and prediction, molecular docking, molecular-dynamics simulation |
| Metabolism | Metabolic modelling, metabolomics, pathway visualisation |
| Machine learning | Feature construction and model training helpers for biological data (`bio_ml`) |
| Molecular cloning | Restriction digestion with 169 enzymes, PCR simulation, plasmid maps, virtual gel electrophoresis |
| Visualisation | 12 plotting modules, 106 public plotting functions, 40 plot types in the GUI catalogue; matplotlib and Plotly back ends |
| Workflows | Declarative pipelines, batch processing across samples, report generation |
| Provenance | Parameter/input capture and audit records for reproducible runs |
| Databases | NCBI/Ensembl-style lookups and a local GO browser |
| Interfaces | Python library, interactive CLI (117 menu options, 24 direct subcommands), CustomTkinter GUI (12 tabs), FastAPI REST API (45 endpoints under `/api/v1/*`, including persistent local sequence jobs), MCP agent gateway (12 tools plus 8 routes under `/agent/v1/*`) |

---

## Installation

Requires **Python 3.10, 3.11, 3.12 or 3.13**.

```bash
pip install biosuite-ultra
```

The base install covers the core scientific functionality. Optional extras add the other
interfaces and heavier scientific dependencies:

| Extra | Install | Adds |
|---|---|---|
| `api` | `pip install "biosuite-ultra[api]"` | FastAPI, Uvicorn, JWT auth, rate limiting; also enables the four MCP job tools |
| `gui` | `pip install "biosuite-ultra[gui]"` | CustomTkinter desktop application |
| `notebook` | `pip install "biosuite-ultra[notebook]"` | IPython magics and ipywidgets |
| `bio` | `pip install "biosuite-ultra[bio]"` | goatools, gseapy, scanpy, scikit-bio, cobra and other domain packages |
| `dev` | `pip install "biosuite-ultra[dev]"` | pytest, pytest-cov, Ruff and the test toolchain |
| `full` | `pip install "biosuite-ultra[full]"` | All of the above |

Extras combine: `pip install "biosuite-ultra[api,gui,notebook]"`.

> **The GUI also needs Tk**, which cannot be installed from PyPI. On Debian/Ubuntu:
> `sudo apt-get install python3-tk`. The `gui` extra provides CustomTkinter; Tk itself comes
> from your operating system's Python packaging.

### From source

```bash
git clone https://github.com/sahandtkod-byte/BioSuite-Ultra.git
cd BioSuite-Ultra
pip install -e ".[api,gui,notebook,dev]"
pytest tests/ -q
```

---

## Quick start

```python
from biosuite.core.sequence import gc_content, reverse_complement, translate

gc_content("ATCGATCG")            # 50.0
reverse_complement("ATCG")        # 'CGAT'
translate("ATGAAATTTTAA")         # 'MKF*'  (stop codon retained)
```

A slightly more scientific example — align two sequences and score the result with the exact
dynamic-programming implementation:

```python
from biosuite.core.alignment import needleman_wunsch

aligned1, aligned2, score = needleman_wunsch("ACGTACGTAG", "ACGTTACGAG")
print(aligned1)   # ACG-TACGTAG
print(aligned2)   # ACGTTACG-AG
print(score)      # 5
```

Differential expression over a counts matrix returns a tidy `pandas.DataFrame`:

```python
import pandas as pd
from biosuite.core.expression import differential_expression

counts = pd.DataFrame(                                     # genes x samples
    {"ctrl_1": [120, 80, 40, 10], "ctrl_2": [115, 85, 38, 12],
     "treat_1": [400, 90, 42, 11], "treat_2": [390, 88, 45, 9]},
    index=["gene_a", "gene_b", "gene_c", "gene_d"])
res = differential_expression(counts, conditions=["ctrl", "ctrl", "treat", "treat"])
print(res.columns.tolist())                               # ['gene', 'log2FC', 'pvalue', 'padj']
print(res.nsmallest(10, "padj"))
```

---

## Interfaces

BioSuite Ultra is one platform with five ways to use it. They share the same core functions, so
results are identical whichever you choose.

| Interface | Best for |
|---|---|
| **Python library** | Scripting, notebooks, integration into an existing pipeline |
| **CLI** | Quick one-off calculations and shell pipelines |
| **GUI** | Interactive exploration, teaching, and users who prefer not to write code |
| **REST API** | Serving analyses to other applications or over a network |
| **Agent gateway (MCP)** | Letting an external AI agent discover and run the catalog safely |

### Command line

The `biosuite` console script runs an interactive menu with 117 options, or executes a
subcommand directly:

```bash
biosuite                              # interactive menu
biosuite gc ATCGATCG                  # GC content
biosuite translate ATCGATCG           # translate DNA
biosuite nw AGTACGCA TATGC            # Needleman-Wunsch alignment
biosuite --version
```

Available subcommands: `api`, `blast`, `crispr`, `digest`, `doctor`, `epitope`, `gc`, `gui`, `gwas`,
`hwe`, `manhattan`, `manifest`, `nw`, `pca`, `primers`, `revcomp`, `search`, `stats`, `sw`, `theme`,
`translate`, `volcano`. The agent gateway adds `tools`, `invoke` and `mcp` (see
[Agent gateway](#agent-gateway-mcp-and-rest)). Extensions and offline models add `plugin`
(`list`, `load`, `run`) and `ml` (`list-models`, `predict`, `train`), both backed by the
headless plugin registry: `biosuite plugin list`, `biosuite ml list-models`,
`biosuite ml predict primate_splice_site_kmer <sequence>`, `biosuite ml train ...`.
The shipped model classifies 60-nt primate donor (EI) versus acceptor (IE) splice
junctions: 1,527 clean junctions from the UCI splice-junction dataset (GenBank 64.1),
5-fold cross-validated accuracy 0.8887, ROC-AUC 0.9564, weights 6 KB. `biosuite plugin
watch` hot-reloads plugin folders (new, edited and removed plugins) without restarting,
and the GUI Plugins & Offline ML tab exposes the same actions under the same names
(`ml list-models`, `ml predict`, `plugin run <id>`, `Load plugin...`, `Reload`) with a
CLI command hint under the schema-driven form; CLI and GUI render failures as the same
`{"error": {"code", "message", "details"}}` JSON document. A plugin manifest can request
`"isolation": "worker"` to run its capabilities in a child process with a wall-clock
timeout (`timeout_seconds`) and an optional memory ceiling (`memory_limit_mb`), so a
crashing or runaway third-party plugin never takes the core process down. Plugin
capabilities (including the built-in `plugin.ml.*` ones) are discoverable and invocable
through `biosuite tools`, `biosuite invoke`, the MCP gateway and `/agent/v1/*` with the
same JSON Schema validation; the reviewed 341-entry catalog manifest is unchanged.

Tabular command inputs:

- `gwas`: CSV/TSV with `chrom`, `pos`, `snp_id`, `case_alt`, `case_ref`, `ctrl_alt` and
  `ctrl_ref` columns (`control_alt`/`control_ref` are accepted as aliases).
- `manhattan`: CSV/TSV with `chrom`, `pos` and `p_value` columns.
- `volcano`: two numeric files with one value per line; a single header row is ignored, and
  both files must contain the same number of values.
- `pca`: CSV/TSV; numeric columns are selected automatically.

### Desktop GUI

```bash
biosuite-gui           # console script
biosuite --gui         # or via the main CLI
python run.py --gui    # from a source checkout
```

A CustomTkinter application organised into 12 tabs (sequence analysis, transcriptomics,
genomics, visualisation, cloning, metabolomics, survival, databases, workflow, advanced,
plugins/offline ML, help),
with a plot catalogue of 40 chart types and four colour themes: **Dark** (default) and **Light**,
plus the optional **Green Cyber** and **Purple Cyber** themes.

Launching `biosuite` or `python run.py` without arguments is GUI-first on an interactive
terminal; if Tk or a display is unavailable it falls back to a plain, no-colour menu.
`biosuite --cli` (or `python run.py --cli`) forces that menu, and
`BIOSUITE_FORCE_COLOR=1` opts Windows back into ANSI colours.

**See it in action**

| Dark theme (default) | Light theme |
|---|---|
| ![Plots Gallery in the dark theme](docs/images/gui-plots-dark.png) | ![Plots Gallery in the light theme](docs/images/gui-plots-light.png) |

![Sequence Analysis tab with input and results cards](docs/images/gui-sequence-dark.png)

![GUI tour: Plots Gallery in Dark and Light, then the Sequence Analysis tab](docs/images/gui-demo.gif)

### REST API

```bash
pip install "biosuite-ultra[api]"
python -m biosuite.api.server --host 127.0.0.1 --port 8000
# or: biosuite api --port 8000
```

The API exposes 45 routes under `/api/v1/*`, plus an unauthenticated `/health` liveness
probe. It **will not start without credentials configured** — see [Security](#security).

```bash
curl -X POST "http://localhost:8000/api/v1/sequence/gc-content" \
     -H "X-API-Key: $BIOSUITE_API_KEY" \
     -H "Content-Type: application/json" \
     -d '{"sequence": "ATCGATCG"}'
```

Endpoint groups: `sequence`, `alignment`, `blast`, `phylogeny`, `expression`, `popgen`, `gwas`,
`crispr`, `epitope`, `metagenomics`, `database`, `file`, `plotting`, `provenance`, `workflow`,
`modules`, `admin`. Full details in [API_GUIDE.md](API_GUIDE.md).

### Agent gateway (MCP and REST)

An external agent can discover the reviewed catalog and run analyses without writing Python,
over MCP stdio or the `/agent/v1` routes. BioSuite ships **no model and no prompts**: it is the
tool layer the agent calls.

```bash
pip install biosuite-ultra                  # discovery + synchronous tools
pip install "biosuite-ultra[api]"           # adds the four job tools
biosuite mcp                                # MCP server on stdin/stdout
python -m biosuite.mcp                      # the same server

biosuite tools sequence                     # search the catalog from a terminal
biosuite tools describe sequence.gc_content
biosuite invoke sequence.gc_content '{"seq":"ATCGATCG"}'
```

Standard MCP client configuration for a local stdio server (no token needed):

```json
{
  "mcpServers": {
    "biosuite": {
      "command": "python",
      "args": ["-m", "biosuite.mcp"]
    }
  }
}
```

Set `BIOSUITE_AGENT_ALLOW_NETWORK=1` in the client's `env` block to let the agent use the twelve
public-database capabilities (NCBI, UniProt, PDB, KEGG, Ensembl); they are off by default.

The agent starts with discovery, then invokes — no Python required:

```text
search_capabilities  query="albumin mRNA"   -> NCBI NM_000477.7
describe_capability  capability_id="orf_finder.find_orfs"
invoke_capability    capability_id="sequence.translate" arguments={"seq": "<CDS>"}
```

MCP clients see twelve tools — `sequence.gc_content`, `sequence.reverse_complement`,
`sequence.translate`, `sequence.sequence_stats`, and the gateway tools
`search_capabilities`, `describe_capability`, `invoke_capability`, `job_submit`,
`job_status`, `job_result`, `job_cancel`, `gateway_health`. All 341 catalogued capabilities are
described with exact JSON Schemas, safety class and invocation mode; 306 are invocable
(225 synchronous, 81 job-capable) and the remaining 35 are reported as unsupported with the
reason. By availability the matrix is 232 `ready`, 62 `requires-engine`, 12 `network-required`,
27 `unsafe` and 8 `blocked`; a capability that cannot run still answers with a structured
refusal instead of disappearing.

**Safety model.**

- Arguments are validated against the published schema before any core code runs.
- File paths must be relative inside `.biosuite/agent-sandbox`; absolute paths, `..` traversal
  and output collisions are refused with `PATH_NOT_ALLOWED`.
- Payload size, result size and wall clock are bounded; failures use stable error codes.
- Network is off unless `BIOSUITE_AGENT_ALLOW_NETWORK=1`; the gateway runs no shell and needs
  no credentials.
- 27 `unsafe` and 8 `blocked` ids are refused; every `unsupported` id names its reason.

**Worked example.** With network enabled, a student-style request — “find albumin and translate
it” — resolves through `search_ncbi` → `fetch_ncbi_sequence` (`NM_000477.7`) → `find_orfs`
(609-aa CDS) → `sequence.translate`, and the translated sequence is byte-identical to the
UniProt reference `P02768`.

**What it is not.** BioSuite Ultra does not ship a model and does not decide what to run; the
calling agent does. The optional `BIOSUITE_AGENT_TOKEN` gate is for hand-written JSON-RPC
clients that can send `params.token`; standard MCP clients run without it on a local stdio pipe.

The job tools need the API extra (`pip install "biosuite-ultra[api]"`); without it they answer
with a structured `JOB_NOT_FOUND` while discovery and synchronous calls keep working. Setup and
the full protocol are in [docs/mcp_quickstart.rst](docs/mcp_quickstart.rst); the machine-facing
guide is [docs/for_agents.md](docs/for_agents.md).

### Notebooks

```bash
pip install "biosuite-ultra[notebook]"
```

`biosuite.notebook` provides IPython magics and ipywidgets helpers. Five worked notebooks are
in [`examples/`](examples/), alongside eight standalone tutorial scripts.

---

## Molecular cloning

A restriction table of **169 enzymes** with recognition sites and cut positions drives
digestion, fragment prediction and virtual gel electrophoresis:

```python
from biosuite.core.cloning import simulate_digestion

plasmid_sequence = "GAATTCGGATCCGAATTC"                  # an EcoRI site at each end
result = simulate_digestion(plasmid_sequence, enzyme="EcoRI")
print(result["fragments"], result["sizes"], result["cuts"])
```

Plasmid maps are drawn from a `PlasmidMap` object:

```python
from biosuite.plotting.plasmid_map import create_sample_plasmid, draw_plasmid

plasmid = create_sample_plasmid()
fig = draw_plasmid(plasmid)
fig.savefig("plasmid_map.png", dpi=150)
```

---

## Architecture

```
biosuite/
├── core/        47 analysis modules (44 domain modules + core/workflow/)
│   ├── sequence, alignment, msa, phylogeny, blast, crispr, cloning, ...
│   ├── provenance.py        run-level audit records
│   └── workflow/            pipeline.py, batch.py, report.py
├── plotting/    12 modules, 106 public plotting functions (matplotlib + Plotly)
├── cli/         menu.py — interactive menu and subcommand dispatch
├── gui/         CustomTkinter application: main_window.py, themes.py, tabs/ (11)
├── api/         FastAPI app, auth.py, security.py, server.py
└── notebook/    IPython magics and widgets
```

The dependency direction is one-way: **core → plotting → interfaces**. Analysis modules never
import from `gui`, `cli` or `api`, so the scientific code is usable headless and the GUI is an
optional layer. GUI and notebook imports are lazy, so importing `biosuite` does not require Tk
or IPython.

---

## Reproducibility and provenance

`biosuite.core.provenance` records the parameters, inputs and environment of an analysis so a
result can be traced back to the call that produced it. Pipelines in `biosuite.core.workflow`
accept explicit random seeds and keep per-run state isolated, so repeated execution of the same
pipeline with the same seed produces the same output. The REST API exposes provenance records
through its `/api/v1/provenance/*` endpoints.

---

## Security

The API is designed to fail closed.

- **No default credentials.** The server entry point (`python -m biosuite.api.server`)
  refuses to bind a socket and exits non-zero unless `BIOSUITE_API_KEY`,
  `BIOSUITE_JWT_SECRET` and `BIOSUITE_ADMIN_PASSWORD` are set. There is no built-in admin
  password and no fallback signing secret. Importing the `app` object in-process without them
  (as tests do) generates ephemeral random values and warns; those never serve traffic and do
  not survive a restart.
- **Layered authentication.** Every endpoint requires an `X-API-Key` header except the
  liveness and readiness probes: `GET /health` answers without a credential and returns only
  `{"status", "timestamp"}`; `GET /ready` and `GET /api/v1/ready` report readiness and missing
  optional engines without making their absence a service failure. Version and module
  inventory on `/health` still require the key.
  Discovery at `/api/v1/capabilities`, `/api/v1/capabilities/{id}` and
  `/.well-known/biosuite.json` is key-gated by default; `BIOSUITE_PUBLIC_MANIFEST=1`
  explicitly opens discovery, not execution.
  `/api/v1/modules` remains a deprecated ten-module alias with a live endpoint count
  and `Deprecation`/`Link` headers. Every response carries `X-Request-ID`.
  Send `X-BioSuite-Error-Envelope: 1` to opt into structured errors containing
  `code`, `status`, `detail` and `request_id`; default error bodies remain unchanged.
  `/api/v1/admin/*` additionally requires a JWT bearer token from `/api/v1/admin/login`.
  Login attempts are rate-limited.
- **Confined file access.** File endpoints resolve paths only inside `BIOSUITE_DATA_DIR`.
  Absolute paths, `..` traversal, percent-encoded traversal, dotfiles and symlinks that escape
  the directory are rejected.
- **Restricted CORS.** Origins come from `BIOSUITE_CORS_ORIGINS`; arbitrary origins are not
  reflected, and credentials are disabled when a wildcard is configured.
- **Documentation endpoints are closed by default.** `/docs` and `/openapi.json` require
  authentication unless `BIOSUITE_DEV_MODE=1`.

Configuration is via environment variables — see [`.env.example`](.env.example) and
[`biosuite_config.example.json`](biosuite_config.example.json). Never commit real secrets.

These are engineering controls, not a guarantee. The project has not undergone an external
security audit, and no claim of suitability for handling regulated or clinical data is made.
To report a vulnerability, see [SECURITY.md](.github/SECURITY.md).

> **Operators upgrading from an earlier revision:** credentials committed to this repository's
> history in the past must be treated as compromised and rotated. See the security notice in
> [CHANGELOG.md](CHANGELOG.md).

---

## Testing and quality

Every push and pull request runs the full suite on four interpreters, plus Ruff linting,
a security-regression suite, a coverage job, a package build, a packaged-manifest check, an
end-to-end execution of every shipped notebook and a Windows import/path smoke run. The job
list is in [`.github/workflows/ci.yml`](.github/workflows/ci.yml): `test`, `security`, `lint`,
`build`, `manifest`, `notebooks` and `windows-smoke`.

| Check | Result in the verified v8.0.1 release run |
|---|---|
| Tests — Windows 10, Python 3.10.22 (local release gate, 4 workers) | 11,123 passed, 24 skipped, 0 failed. CI runs the full suite on 3.10, 3.11, 3.12 and 3.13 under Xvfb; the local gate ran with Tk 8.6, so the GUI tests executed |
| Statement and branch coverage of `biosuite/` | 100.00% — 26,018 statements, 8,390 branches, nothing partial |
| Security regression suite (both `security` job lists) | 259 tests — 83 collected from `tests/api/test_api_security_regression.py`, `test_api_auth_security.py`, `test_api_startup_security.py`, `tests/cli/test_cli_safety.py`, `tests/core/test_temp_file_safety.py` and 176 from `tests/core/test_input_validation.py`, `test_popgen_precision.py`, `test_alignment_ordering.py`, `test_reproducibility.py`, `test_logging.py`, `tests/test_documentation_accuracy.py` |
| Ruff (`E9,F,B` as a hard gate) | passed |
| Package build (`build` + `twine check`) | passed |
| Packaged manifest | byte-identical; 341 capabilities |
| Notebook examples | all five execute end to end |

The 24 skips are environment-dependent: optional scientific engines/extras and checks
that need POSIX mode bits; `pytest -rs` reports each one. The figures above are the
measured totals of this tree's final gate run (Windows 10, Python 3.10.22, four workers,
Tk 8.6); counts differ by interpreter and by which optional engines are installed.

Run the suite locally with:

```bash
pytest tests/ -q                     # full suite
pytest tests/api tests/cli -q        # security-relevant subset
ruff check biosuite/ --select E9,F,B
```

### CI matrix

| | |
|---|---|
| Python | 3.10, 3.11, 3.12, 3.13 |
| OS | ubuntu-latest |
| Linting | Ruff (`E9,F,B` blocking; broader rule set advisory) |
| Coverage | `pytest --cov=biosuite`, uploaded as an artifact |
| Packaging | `python -m build` and `twine check` |

---

## Scientific scope and limitations

BioSuite Ultra is research software. Where an algorithm is simplified, heuristic or dependent
on external data, it is labelled as such in the code and its docstring. In particular:

- Built-in engines for BLAST-style search, read alignment and docking are **pure-Python
  approximations** intended to keep pipelines runnable without external binaries. Install the
  corresponding external tool for production-scale or publication-grade work.
- Docking scores are reported in **arbitrary units**, not kcal/mol.
- Enrichment analysis requires ontology data via the optional `bio` extra; without it the
  relevant functions report that the dependency is missing rather than returning a result.
- Structure prediction and molecular dynamics are simplified implementations for teaching and
  exploration, not replacements for dedicated MD or structure-prediction software.

No part of this project is validated for clinical or diagnostic use.

---

## Project status

The current version is **7.2.0**; see [CHANGELOG.md](CHANGELOG.md) for the full list of
changes in this release.

---

## Contributing

Contributions are welcome. Please read [CONTRIBUTING.md](CONTRIBUTING.md) and the
[Code of Conduct](.github/CODE_OF_CONDUCT.md) first.

```bash
git clone https://github.com/sahandtkod-byte/BioSuite-Ultra.git
cd BioSuite-Ultra
pip install -e ".[api,gui,notebook,dev]"
pytest tests/ -q
ruff check biosuite/ --select E9,F,B
```

New scientific behaviour should come with a test that fails before the change and passes after
it. The structural counts quoted in this README — analysis modules, REST endpoints, plotting
functions, plot types, restriction enzymes, GUI tabs, CLI menu options and supported Python
versions — are asserted by `tests/test_documentation_accuracy.py`, so if you add one, update
the documentation in the same commit or CI will fail. The pass/skip figures in the table above
are refreshed from the latest verified run (local or CI) and are not test-locked.

## Security reporting

Please do **not** open a public issue for security problems. Reporting instructions, scope and
response expectations are in [SECURITY.md](.github/SECURITY.md).

## License

Released under the [MIT License](LICENSE).

## Citation

If you use BioSuite Ultra in your research, please cite it using the metadata in
[`CITATION.cff`](CITATION.cff):

```bibtex
@software{biosuite_ultra,
  author  = {Sahand Touri},
  title   = {BioSuite Ultra: Comprehensive Open-Source Bioinformatics Platform},
  year    = {2026},
  version = {8.0.1},
  doi     = {10.5281/zenodo.24949509},
  url     = {https://github.com/sahandtkod-byte/BioSuite-Ultra}
}
```

## Links

- **Repository**: https://github.com/sahandtkod-byte/BioSuite-Ultra
- **PyPI**: https://pypi.org/project/biosuite-ultra/
- **bio.tools**: https://bio.tools/biosuite_ultra
- **Issues**: https://github.com/sahandtkod-byte/BioSuite-Ultra/issues
- **API guide**: [API_GUIDE.md](API_GUIDE.md)
- **Deployment**: [DEPLOY.md](docs/deployment/DEPLOY.md)

## Contributors

- **Faiz Mulla** ([@faizmullaa](https://github.com/faizmullaa)) — REST API authentication and
  rate limiting
