# BioSuite Ultra — Developer Guide

## Project Overview
BioSuite Ultra is a pure-Python bioinformatics platform. All numbers below were
measured from the tree — keep them accurate if you change the code.

- **47 analysis modules** in `biosuite/core/` (+ `biosuite/core/workflow/`)
- **12 plotting modules** exposing **172 functions** (106 public); the GUI plot catalogue lists **40 plot types** in 9 categories
- **12 GUI tabs**, **117 CLI menu options**, **24 direct subcommands**, **45 REST API endpoints** (under `/api/v1/*`), **12 MCP tools** and **8 agent routes** (under `/agent/v1/*`)
- **169 restriction enzymes** (`RESTRICTION_ENZYMES` in `biosuite/core/utils.py`)
- **53,175 lines** of Python across 140 modules in `biosuite/`
- **515 test files**; the run recorded under Current Status is the authoritative figure

## Architecture
```
biosuite/
├── core/           # 44 domain modules + core/workflow/ (3 modules)
├── gui/            # customtkinter app: main_window.py, themes.py, dialogs.py, tabs/ (11)
├── api/            # FastAPI app: 45 endpoints under /api/v1/* plus 8 under /agent/v1/*; discovery, readiness, errors and local SQLite jobs
├── agent/          # external-agent gateway: descriptors consumer, validation, sandbox, invoker, idempotency, MCP server
├── cli/            # menu.py — interactive CLI, 117 options; capabilities.py — manifest/doctor subcommands; agent.py — tools/invoke/mcp
├── mcp.py          # `python -m biosuite.mcp` entry point for the MCP stdio server
├── notebook/       # Jupyter magics + ipywidgets (optional IPython deps, guarded)
└── plotting/       # 12 modules, matplotlib + plotly backends
tests/              # 515 files
benchmarks/         # pytest-benchmark suite
examples/           # 8 tutorial scripts + 5 notebooks
docs/               # Sphinx
```

## Key Files
- `run.py` — GUI launcher entry point
- `biosuite/__init__.py` — **single source of truth for `__version__`**
- `biosuite_config.json` — user configuration (theme, API keys)
- `biotools.json` — external tool definitions
- `pyproject.toml` — package metadata; extras: `bio`, `gui`, `cloning`, `api`, `notebook`, `parallel`, `full`, `dev`

## Version Policy
`biosuite/__init__.py::__version__` is the only hard-coded version string in Python code.
`pyproject.toml`, `CITATION.cff`, `docs/conf.py`, `README.md` badge and the CHANGELOG must be
updated together on a release. The API, CLI banner, `--version` flag and GUI labels all import
`__version__` — never hard-code a version in them again.

## Code Style
- Python 3.10+ (CI matrix: 3.10, 3.11, 3.12, 3.13)
- Type hints on public functions, Google-style docstrings
- Max line length 100
- Plotting functions must **return the figure** and never call `plt.show()` or `plt.close()` —
  the caller (GUI/CLI) owns display and cleanup
- Heavy/optional deps (pymc, torch, openmm, scanpy, cobra) must be imported lazily inside
  functions, never at module level

## Build & Test
```bash
pip install -e ".[dev]"
pytest tests/ -q                 # full suite: see Current Status for the measured run
pytest tests/test_sequence.py -v # single file
pytest tests/ --cov=biosuite     # coverage
```
The API tests need `fastapi` + `httpx`; they read the key from `BIOSUITE_API_KEY`.

## Current Status
- Version: **7.3.0**
- Last verified release run: **11,100 passed, 24 skipped, 0 failed** on
  Windows 10 / Python 3.10.22 (local release gate, four workers, coverage gate),
  with **100.00%** statement and branch coverage of `biosuite/`. CI runs the full
  suite on 3.10, 3.11, 3.12 and 3.13 under Xvfb with Tk bindings installed.
- Coverage totals: **25,824 statements** with 0 missed and **8,364 branches**
  with 0 partial.
- Source size at this head: **53,175 lines** across **140** Python modules in
  `biosuite/`, with **515** test files under `tests/` (`find biosuite -name '*.py'`
  and `find tests -name 'test_*.py'`).
- The 24 skips are environment-dependent (optional scientific engines/extras and
  checks that need POSIX mode bits); they are reported by `pytest -rs` and are not
  failures. The local gate ran with Tk 8.6, so the GUI tests executed.
- CI runs the same suite on 3.10/3.11/3.12/3.13 with Tk bindings installed, plus lint,
  security, package-build and packaged-manifest jobs, and executes all five shipped
  notebooks (`.github/workflows/ci.yml`). The two `security` job file lists collect
  **259 tests** (83 + 176) with 0 failures on Linux.
- Published on PyPI as `biosuite-ultra`
- Zenodo DOI: 10.5281/zenodo.24949509

## Rules
- Never break existing tests
- Always add tests for new functions
- Keep backward compatibility
- New domain logic goes under `biosuite/core/`; never mix GUI code into core
- Do not commit build artifacts, `.bak` files, PNGs or release archives — they are gitignored
