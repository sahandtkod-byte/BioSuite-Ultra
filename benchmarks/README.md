# Benchmarks (local workspace)

This directory holds the comparative performance harness for BioSuite Ultra.
The data produced here feeds the "Performance and Benchmarking" section of the
JOSS submission and the validation notes in the documentation.

## Layout

```
benchmarks/
  datasets/               generated FASTA / FASTQ inputs (git-ignored, heavy)
  engines/                benchmark scripts (tracked code)
    compare_performance.py
  results/                raw JSON / CSV / Markdown reports (git-ignored)
  test_core_benchmarks.py  existing pytest timing guards (tracked)
  README.md
```

`benchmarks/datasets/` and `benchmarks/results/` are listed in `.gitignore` so
that generated inputs and raw results never enter the repository history.
The scripts in `benchmarks/engines/` are plain Python and are meant to be
committed once the structure and results are reviewed.

## Running

Use the project's Python environment (3.10+, with Biopython and NumPy; psutil
is optional and only adds the RSS column):

```bash
python benchmarks/engines/compare_performance.py --scale small
python benchmarks/engines/compare_performance.py --scale medium --repeats 2
python benchmarks/engines/compare_performance.py --scale small --cases fasta_parse,gc_content
```

Scale presets (kept modest for a 4-core / 8 GB machine; grow only after the
smaller run is stable):

| Scale | FASTA | FASTQ | Long sequence | Alignment sizes | Repeats |
|---|---|---|---|---|---|
| small | 500 x 500 bp | 500 x 250 bp | 99,999 bp | 200, 500, 1000 | 3 |
| medium | 2,000 x 1,000 bp | 2,000 x 300 bp | 299,997 bp | 500, 1000, 2000 | 2 |
| large | 10,000 x 1,000 bp | 10,000 x 300 bp | 999,999 bp | 1000, 2000, 3000 | 1 |

Inputs are deterministic for a given `--seed` (default 42) and are generated on
first use into `benchmarks/datasets/`.

## Cases

| Case | BioSuite function | Reference |
|---|---|---|
| `fasta_parse` | `biosuite.core.sequence.read_fasta` | `Bio.SeqIO.parse(..., "fasta")` |
| `fastq_parse` | `biosuite.core.sequence.read_fastq` | `Bio.SeqIO.parse(..., "fastq")` |
| `gc_content` | `biosuite.core.sequence.gc_content` | `Bio.SeqUtils.gc_fraction` x 100 |
| `reverse_complement` | `biosuite.core.sequence.reverse_complement` | `Bio.Seq.Seq.reverse_complement` |
| `translate` | `biosuite.core.sequence.translate` | `Bio.Seq.Seq.translate` |
| `needleman_wunsch` | `biosuite.core.alignment.needleman_wunsch` | `Bio.Align.PairwiseAligner` (global, match 1, mismatch -1, linear gap -2) |
| `smith_waterman` | `biosuite.core.alignment.smith_waterman` | `Bio.Align.PairwiseAligner` (local, same scores) |

## What is measured

- **Time:** median wall-clock seconds of repeated calls inside a fresh child
  process. Imports and input preparation happen before the timer starts.
- **Memory:** `tracemalloc` peak of one extra call (Python allocations,
  including NumPy arrays) and the process RSS delta across the timed calls.
- **Agreement:** the parent compares a SHA-256 digest of the normalised output
  from both engines; the `Agrees` column is `yes` only when they are identical.

Caveats:

- `tracemalloc` does not see C-level allocations inside a reference library
  (for example the score matrix of `PairwiseAligner`). The reference memory
  column is therefore a lower bound; compare the BioSuite column across sizes.
- Numbers are single-machine results (the environment block in the JSON records
  Python, library versions, CPU and RAM).
- The synthetic inputs are random ACGT sequences with a small insertion in the
  alignment pairs; they are not biological sequences.

## Outputs

Each run writes three files to `benchmarks/results/`:

- `bench_<scale>_<UTC timestamp>.json` - full structured results, environment
  block and dataset checksums
- `bench_<scale>_<UTC timestamp>.csv` - one row per case and engine
- `bench_<scale>_<UTC timestamp>.md` - readable summary table
