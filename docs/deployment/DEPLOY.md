# BioSuite PyPI Deployment Guide

## Project Info
- **Package name:** `biosuite-ultra`
- **Internal module:** `biosuite`
- **PyPI page:** https://pypi.org/project/biosuite-ultra/
- **Source:** the repository root of this working tree (referred to below as `<repo-root>`)
- **Python:** 3.10+ (tested on 3.10, 3.11, 3.12, 3.13)
- **Build system:** setuptools + wheel

## How to Update and Publish

### Step 1: Bump version in pyproject.toml
Open `pyproject.toml` and change the version number. PyPI rejects duplicate versions.

```toml
version = "X.Y.Z"
```

Version rules:
- Patch (bugfix): 5.5.0 → 5.5.1
- Minor (new features): 5.5.0 → 5.6.0
- Major (breaking changes): 5.5.0 → 6.0.0

### Step 2: Clean old build files
```powershell
Remove-Item "dist\biosuite-ultra*" -Force -ErrorAction SilentlyContinue
Remove-Item "build" -Recurse -Force -ErrorAction SilentlyContinue
Remove-Item "biosuite-ultra.egg-info" -Recurse -Force -ErrorAction SilentlyContinue
```

### Step 3: Build
```bash
cd <repo-root>
python -m build
```

Creates two files in `dist/`:
- `biosuite-ultra-X.Y.Z-py3-none-any.whl`
- `biosuite-ultra-X.Y.Z.tar.gz`

### Step 4: Upload to PyPI
```bash
twine upload dist/biosuite-ultra-X.Y.Z*
```

Credentials are read by twine from your user-level PyPI config (`~/.pypirc`). No prompt needed.

### Step 5: Verify
- Check: https://pypi.org/project/biosuite-ultra/X.Y.Z/
- Test install: `pip install biosuite-ultra==X.Y.Z`

### Automated publishing (Trusted Publishing)
`.github/workflows/publish.yml` builds the sdist and wheel, runs `twine check` and
publishes to PyPI when a GitHub Release is published, using PyPI Trusted Publishing
(OIDC) instead of a stored token.  One-time setup on PyPI: open the project, go to
**Publishing**, and add a trusted publisher with owner `sahandtkod-byte`, repository
`BioSuite-Ultra`, workflow `publish.yml` and environment `pypi`.  Until that publisher
exists the workflow stops at the publish step and the manual `twine upload` above
remains the path.

## pyproject.toml Structure

```toml
[build-system]
requires = ["setuptools>=68.0", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "biosuite-ultra"
version = "X.Y.Z"          # <-- CHANGE THIS EACH TIME
description = "..."
dependencies = [...]        # All deps go here (not optional)

[project.scripts]
biosuite = "biosuite.cli.menu:main_cli"
biosuite-gui = "biosuite.cli.menu:main_cli_gui"

[tool.setuptools.packages.find]
include = ["biosuite*"]
```

## User Install Commands
```bash
pip install biosuite-ultra              # basic install
pip install biosuite-ultra==X.Y.Z      # specific version
pip install --upgrade biosuite-ultra    # get latest
pip install "biosuite-ultra[full]"      # all optional features
```

## After Install, Users Get
- `biosuite` command → CLI menu
- `biosuite-gui` command → launches GUI
- `from biosuite.core.sequence import ...` → Python API
- `from biosuite.core.parallel import ...` → Parallel processing

## Common Errors

| Error | Fix |
|-------|-----|
| `File already exists` | Version already on PyPI. Bump version number. |
| `Invalid distribution` | Clean old files from `dist/` before building. |
| `403 Forbidden` | API token expired. Create new at https://pypi.org/manage/account/token/ |
| `twine: command not found` | Run `pip install twine` |

## Current Version
**v7.3.0** — see [CHANGELOG.md](../../CHANGELOG.md) for the full entry.

7.3.0 is a sequence performance release. `gc_content`, `reverse_complement` and
the shared nucleotide validator now run on C-level string operations, and a
local comparative benchmark harness was added. The 45 `/api/v1` operations, the
agent gateway, the capability manifest and every existing scientific result are
unchanged.

### What's New in 7.3.0
- `gc_content` ~35x faster (78.6 ms -> 2.3 ms on a 300 kb sequence, now 2.1-2.4x
  faster than Biopython) with 12x less traced memory: `str.upper()` + `str.count`
  replaces the NumPy `U1` array
- `reverse_complement` ~10-12x faster (11.5 ms -> 0.93 ms at 300 kb): the
  complement table is built once at import
- `validate_nucleotide_sequence` uses a `str.translate` delete table instead of a
  per-character Python loop; `translate` gains ~1.3x as a side effect
- Outputs are byte-identical to 7.2.0 and to Biopython; coverage stays at 100.00%
- Local benchmark harness in `benchmarks/engines/compare_performance.py` with
  `benchmarks/README.md`; `benchmarks/datasets/` and `benchmarks/results/` are
  git-ignored

### What's New in 7.2.0
- Four GUI themes: **Dark** (default, neutral surfaces with a teal accent) and **Light**
  (reworked with a light sidebar), plus the optional **Green Cyber** and **Purple Cyber**
  palettes; `light-blue` is retired and a stored config naming it falls back to Dark
- WCAG AA (4.5:1) contrast for every text token and its paired foreground token, enforced
  by a test that recomputes the ratios for all four palettes
- Button hierarchy: primary, secondary, ghost, danger and success variants; one filled
  primary action per card, peer actions outlined, dialogs tokenised
- Fixed: sidebar search left a 200px gap; the status strip was 200px wide and clipped the
  theme label; the Sequence tab clipped its Copy button; plotting test config leak;
  Windows symlink test skip; theme-switch test flakiness
- README screenshots and a four-theme note in the getting-started guide

### What's New in 7.1.0
- MCP server over stdio with twelve tools and three resources, optional token auth
- `search_capabilities`, `describe_capability`, `invoke_capability` and the four job tools
- Sandboxed invocation: schema validation, path confinement, no network, stable error codes
- Descriptors for all 341 catalogued capabilities (306 invocable: 225 synchronous,
  81 job-capable; 35 with a stated reason)
- 8 routes under `/agent/v1/*`; the 45 `/api/v1` operations are unchanged
- `biosuite tools`, `biosuite invoke` and `biosuite mcp` on the CLI

### What's New in 7.0.0
- Pairwise alignment, ChIP-seq peak calling and coverage, docking, multiple sequence
  alignment and differential expression
- Security hardening: no default credentials, confined file access, restricted CORS,
  authenticated documentation endpoints
- 169 restriction enzymes for molecular cloning
- Reproducible workflows with provenance tracking
- CI on Python 3.10, 3.11 and 3.12 with Ruff linting, a security regression suite,
  a coverage job and a package build
