#!/usr/bin/env python3
"""Comparative performance harness for BioSuite Ultra (local benchmark engine).

Measures wall-clock time and memory of BioSuite's parsers and core sequence /
alignment functions against independent reference implementations from
Biopython, on deterministic synthetic inputs.

Layout:
    benchmarks/datasets/   generated inputs (git-ignored)
    benchmarks/engines/    this harness
    benchmarks/results/    JSON / CSV / Markdown reports (git-ignored)

Usage:
    python benchmarks/engines/compare_performance.py --scale small
    python benchmarks/engines/compare_performance.py --scale medium --repeats 2
    python benchmarks/engines/compare_performance.py --scale small --cases fasta_parse,gc_content

Each measurement runs in a fresh child process: imports and input preparation
happen before the timer starts, and the child reports the median of repeated
timed calls, the Python-traced peak (tracemalloc) and the process RSS delta.
The parent process compares the result digests of the two engines, so an
"agrees" column shows whether the outputs are identical.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCH_DIR = ROOT / "benchmarks"
DEFAULT_DATASETS_DIR = BENCH_DIR / "datasets"
DEFAULT_RESULTS_DIR = BENCH_DIR / "results"

#: Scale presets.  Sizes are deliberately modest: the reference machine is a
#: 4-core desktop with 8 GB of RAM, so the harness starts small and grows the
#: input only when the smaller run is stable.
SCALES = {
    "small": {
        "fasta": {"records": 500, "length": 500},
        "fastq": {"records": 500, "length": 250},
        "long_seq": 99_999,          # multiple of 3 for translate
        "alignment_sizes": [200, 500, 1000],
        "repeats": 3,
    },
    "medium": {
        "fasta": {"records": 2000, "length": 1000},
        "fastq": {"records": 2000, "length": 300},
        "long_seq": 299_997,
        "alignment_sizes": [500, 1000, 2000],
        "repeats": 2,
    },
    "large": {
        "fasta": {"records": 10000, "length": 1000},
        "fastq": {"records": 10000, "length": 300},
        "long_seq": 999_999,
        "alignment_sizes": [1000, 2000, 3000],
        "repeats": 1,
    },
}

ENGINES = ("biosuite", "biopython")
ALPHABET = b"ACGT"
_LOOKUP = None


# ── deterministic synthetic inputs ──────────────────────────────────────────

def _lookup():
    global _LOOKUP
    if _LOOKUP is None:
        import numpy as np
        _LOOKUP = np.frombuffer(ALPHABET, dtype=np.uint8)
    return _LOOKUP


def random_dna(rng, n: int) -> str:
    """Return a random ACGT string of length *n* drawn from a numpy Generator."""
    idx = rng.integers(0, 4, size=n)
    return _lookup()[idx].tobytes().decode("ascii")


def make_alignment_pair(size: int, seed: int) -> tuple[str, str]:
    """Two related sequences: ~10% substitutions plus a small insertion."""
    import numpy as np
    rng = np.random.default_rng(seed + 1000 + size)
    first = random_dna(rng, size)
    arr = list(first)
    for _ in range(max(1, size // 10)):
        pos = int(rng.integers(0, size))
        arr[pos] = "ACGT"[int(rng.integers(0, 4))]
    second = "".join(arr)
    pos = size // 3
    second = second[:pos] + "ACG" + second[pos:size - 2]
    return first, second


def _fasta_path(datasets_dir: Path, scale: str) -> Path:
    spec = SCALES[scale]["fasta"]
    return datasets_dir / f"{scale}_fasta_{spec['records']}x{spec['length']}.fasta"


def _fastq_path(datasets_dir: Path, scale: str) -> Path:
    spec = SCALES[scale]["fastq"]
    return datasets_dir / f"{scale}_fastq_{spec['records']}x{spec['length']}.fastq"


def _long_seq_path(datasets_dir: Path, scale: str) -> Path:
    return datasets_dir / f"{scale}_long_{SCALES[scale]['long_seq']}.fasta"


def _write_fasta(path: Path, records: int, length: int, rng) -> None:
    with path.open("w", encoding="ascii", newline="\n") as fh:
        for i in range(records):
            seq = random_dna(rng, length)
            fh.write(f">seq_{i:05d}\n")
            for j in range(0, len(seq), 70):
                fh.write(seq[j:j + 70] + "\n")


def _write_fastq(path: Path, records: int, length: int, rng) -> None:
    import numpy as np
    qualities = np.frombuffer(bytes(range(33, 74)), dtype=np.uint8)
    with path.open("w", encoding="ascii", newline="\n") as fh:
        for i in range(records):
            seq = random_dna(rng, length)
            qidx = rng.integers(0, len(qualities), size=length)
            qual = qualities[qidx].tobytes().decode("ascii")
            fh.write(f"@read_{i:05d}\n{seq}\n+\n{qual}\n")


def _file_meta(path: Path, **extra) -> dict:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"name": path.name, "size_bytes": path.stat().st_size,
            "sha256": digest, **extra}


def ensure_datasets(scale: str, datasets_dir: Path, seed: int) -> list[dict]:
    """Generate the deterministic inputs for *scale* if they are missing."""
    import numpy as np
    spec = SCALES[scale]
    datasets_dir.mkdir(parents=True, exist_ok=True)
    metas = []

    fasta = _fasta_path(datasets_dir, scale)
    if not fasta.exists():
        _write_fasta(fasta, spec["fasta"]["records"], spec["fasta"]["length"],
                     np.random.default_rng(seed + 1))
    metas.append(_file_meta(fasta, kind="fasta", records=spec["fasta"]["records"],
                            record_length=spec["fasta"]["length"]))

    fastq = _fastq_path(datasets_dir, scale)
    if not fastq.exists():
        _write_fastq(fastq, spec["fastq"]["records"], spec["fastq"]["length"],
                     np.random.default_rng(seed + 2))
    metas.append(_file_meta(fastq, kind="fastq", records=spec["fastq"]["records"],
                            record_length=spec["fastq"]["length"]))

    long_seq = _long_seq_path(datasets_dir, scale)
    if not long_seq.exists():
        _write_fasta(long_seq, 1, spec["long_seq"], np.random.default_rng(seed + 3))
    metas.append(_file_meta(long_seq, kind="long_sequence", records=1,
                            record_length=spec["long_seq"]))
    return metas


def _read_long_seq(datasets_dir: Path, scale: str) -> str:
    lines = _long_seq_path(datasets_dir, scale).read_text(encoding="ascii").splitlines()
    return "".join(line.strip() for line in lines if not line.startswith(">"))


# ── child process: one case, one engine ─────────────────────────────────────

def _rss_bytes():
    try:
        import psutil
        return psutil.Process().memory_info().rss
    except Exception:
        return None


def _digest_text(text: str) -> str:
    return hashlib.sha256(text.encode("ascii", "replace")).hexdigest()


def _normalise(case: str, engine: str, result):
    """Map a library result onto the shared canonical form used for digests."""
    if case == "fasta_parse":
        if engine == "biosuite":
            return [(h, s) for h, s in result]
        return [(rec.description, str(rec.seq)) for rec in result]
    if case == "fastq_parse":
        if engine == "biosuite":
            return [(n, s, tuple(ord(c) - 33 for c in q)) for n, s, q in result]
        return [(rec.description, str(rec.seq),
                 tuple(rec.letter_annotations["phred_quality"])) for rec in result]
    if case == "gc_content":
        return f"{float(result):.6f}"
    if case in ("reverse_complement", "translate"):
        return str(result)
    if case in ("needleman_wunsch", "smith_waterman"):
        if engine == "biosuite":
            return int(result[2])
        return int(round(float(result)))
    raise ValueError(case)


def _digest(case: str, engine: str, result) -> tuple[str, dict]:
    value = _normalise(case, engine, result)
    if case in ("fasta_parse", "fastq_parse"):
        h = hashlib.sha256()
        for record in value:
            h.update(("\t".join(str(x) for x in record) + "\n").encode("ascii", "replace"))
        preview = {"records": len(value),
                   "total_length": sum(len(record[1]) for record in value)}
        return h.hexdigest(), preview
    if case in ("reverse_complement", "translate"):
        return _digest_text(value), {"length": len(value)}
    return _digest_text(str(value)), {"value": value}


def _run_child(args) -> int:
    case = args.child_case
    engine = args.child_engine
    size = args.child_size
    repeats = args.child_repeats
    datasets_dir = Path(args.datasets_dir)

    # Imports and input preparation are excluded from the timed region.
    import numpy as np  # noqa: F401  (ensures identical import state for both engines)
    pair = None
    long_seq = None
    fasta_path = fastq_path = None
    if case == "fasta_parse":
        fasta_path = str(_fasta_path(datasets_dir, args.scale))
    elif case == "fastq_parse":
        fastq_path = str(_fastq_path(datasets_dir, args.scale))
    elif case in ("gc_content", "reverse_complement", "translate"):
        long_seq = _read_long_seq(datasets_dir, args.scale)
    elif case in ("needleman_wunsch", "smith_waterman"):
        pair = make_alignment_pair(size, args.seed)

    if engine == "biosuite":
        from biosuite.core import alignment as bs_alignment
        from biosuite.core import sequence as bs_sequence

        def call():
            if case == "fasta_parse":
                return bs_sequence.read_fasta(fasta_path)
            if case == "fastq_parse":
                return bs_sequence.read_fastq(fastq_path)
            if case == "gc_content":
                return bs_sequence.gc_content(long_seq)
            if case == "reverse_complement":
                return bs_sequence.reverse_complement(long_seq)
            if case == "translate":
                return bs_sequence.translate(long_seq)
            if case == "needleman_wunsch":
                return bs_alignment.needleman_wunsch(pair[0], pair[1])
            if case == "smith_waterman":
                return bs_alignment.smith_waterman(pair[0], pair[1])
            raise ValueError(case)
    else:
        from Bio import Align, SeqIO
        from Bio.Seq import Seq
        from Bio.SeqUtils import gc_fraction

        def call():
            if case == "fasta_parse":
                return list(SeqIO.parse(fasta_path, "fasta"))
            if case == "fastq_parse":
                return list(SeqIO.parse(fastq_path, "fastq"))
            if case == "gc_content":
                return float(gc_fraction(Seq(long_seq))) * 100.0
            if case == "reverse_complement":
                return str(Seq(long_seq).reverse_complement())
            if case == "translate":
                return str(Seq(long_seq).translate())
            if case in ("needleman_wunsch", "smith_waterman"):
                aligner = Align.PairwiseAligner()
                aligner.mode = "global" if case == "needleman_wunsch" else "local"
                aligner.match_score = 1
                aligner.mismatch_score = -1
                aligner.open_gap_score = -2
                aligner.extend_gap_score = -2
                return float(aligner.score(pair[0], pair[1]))
            raise ValueError(case)

    gc.collect()
    rss_before = _rss_bytes()
    times = []
    result = None
    for _ in range(repeats):
        start = time.perf_counter()
        result = call()
        times.append(time.perf_counter() - start)
    rss_after = _rss_bytes()
    digest, preview = _digest(case, engine, result)
    del result

    gc.collect()
    tracemalloc.start()
    result = call()
    _current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del result

    payload = {
        "case": case,
        "size": size,
        "engine": engine,
        "repeats": repeats,
        "times_s": times,
        "median_s": statistics.median(times),
        "min_s": min(times),
        "mean_s": statistics.fmean(times),
        "peak_traced_mb": peak / 1e6,
        "rss_delta_mb": (None if rss_before is None or rss_after is None
                         else (rss_after - rss_before) / 1e6),
        "digest": digest,
        "preview": preview,
    }
    print(json.dumps(payload))
    return 0


# ── parent process: orchestration and reports ───────────────────────────────

def _cpu_model() -> str:
    try:
        import winreg
        key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                             r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        value, _ = winreg.QueryValueEx(key, "ProcessorNameString")
        return str(value).strip()
    except Exception:
        return platform.processor() or platform.machine()


def _environment() -> dict:
    from importlib import metadata
    def version(name):
        try:
            return metadata.version(name)
        except Exception:
            return None
    ram_gb = None
    try:
        import psutil
        ram_gb = round(psutil.virtual_memory().total / (1024 ** 3), 1)
    except Exception:
        pass
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "cpu_model": _cpu_model(),
        "total_ram_gb": ram_gb,
        "biosuite": version("biosuite-ultra"),
        "biopython": version("biopython"),
        "numpy": version("numpy"),
        "psutil": version("psutil"),
    }


def _size_label(case: str, size, scale: str) -> str:
    spec = SCALES[scale]
    if case == "fasta_parse":
        return f"{spec['fasta']['records']} rec x {spec['fasta']['length']} bp"
    if case == "fastq_parse":
        return f"{spec['fastq']['records']} rec x {spec['fastq']['length']} bp"
    if case in ("gc_content", "reverse_complement", "translate"):
        return f"{spec['long_seq']:,} bp"
    return f"{size} x {size}"


def _build_cases(scale: str, selected: list[str] | None) -> list[tuple[str, int | None]]:
    spec = SCALES[scale]
    cases: list[tuple[str, int | None]] = [
        ("fasta_parse", None), ("fastq_parse", None),
        ("gc_content", None), ("reverse_complement", None), ("translate", None),
    ]
    for size in spec["alignment_sizes"]:
        cases.append(("needleman_wunsch", size))
        cases.append(("smith_waterman", size))
    if selected:
        wanted = {name.strip() for name in selected if name.strip()}
        cases = [c for c in cases if c[0] in wanted]
    return cases


def _run_child_case(case: str, size, engine: str, args) -> dict:
    script = str(Path(__file__).resolve())
    cmd = [
        sys.executable, script,
        "--child-case", case, "--child-engine", engine,
        "--child-repeats", str(args.repeats),
        "--scale", args.scale, "--seed", str(args.seed),
        "--datasets-dir", str(Path(args.datasets_dir)),
    ]
    if size is not None:
        cmd += ["--child-size", str(size)]
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=str(ROOT),
                          timeout=args.timeout)
    if proc.returncode != 0:
        return {"engine": engine, "error": (proc.stderr or proc.stdout)[-1200:]}
    line = [ln for ln in proc.stdout.splitlines() if ln.strip()][-1]
    return json.loads(line)


def _write_reports(payload: dict, results_dir: Path, stamp: str, scale: str) -> tuple[Path, Path, Path]:
    results_dir.mkdir(parents=True, exist_ok=True)
    json_path = results_dir / f"bench_{scale}_{stamp}.json"
    csv_path = results_dir / f"bench_{scale}_{stamp}.csv"
    md_path = results_dir / f"bench_{scale}_{stamp}.md"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["case", "size", "size_label", "engine", "median_s", "min_s",
                         "mean_s", "repeats", "peak_traced_mb", "rss_delta_mb", "agrees"])
        for row in payload["cases"]:
            for engine in ENGINES:
                data = row["engines"].get(engine, {})
                writer.writerow([row["case"], row["size"], row["size_label"], engine,
                                 data.get("median_s"), data.get("min_s"),
                                 data.get("mean_s"), data.get("repeats"),
                                 data.get("peak_traced_mb"), data.get("rss_delta_mb"),
                                 row.get("agrees")])

    env = payload["environment"]
    lines = [
        f"# BioSuite Ultra benchmark - scale: {scale}",
        "",
        f"Generated: {payload['generated_utc']}  ",
        f"Python {env['python']} | {env['platform']} | CPU: {env['cpu_model']} "
        f"({env['cpu_count']} logical) | RAM: {env['total_ram_gb']} GB  ",
        f"BioSuite {env['biosuite']} | Biopython {env['biopython']} | NumPy {env['numpy']}  ",
        f"seed={payload['seed']} | repeats={payload['repeats']}",
        "",
        "| Case | Input | BioSuite median (s) | Biopython median (s) | Ratio ref/BS | "
        "BS traced peak (MB) | Ref traced peak (MB) | Agrees |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in payload["cases"]:
        bs = row["engines"].get("biosuite", {})
        ref = row["engines"].get("biopython", {})
        if "error" in bs or "error" in ref:
            lines.append(f"| {row['case']} | {row['size_label']} | ERROR | ERROR | - | - | - | - |")
            continue
        ratio = row.get("speed_ratio_ref_over_biosuite")
        ratio_s = "-" if ratio is None else f"{ratio:.2f}"
        lines.append(
            f"| {row['case']} | {row['size_label']} | "
            f"{bs['median_s']:.4g} | {ref['median_s']:.4g} | {ratio_s} | "
            f"{bs['peak_traced_mb']:.3g} | {ref['peak_traced_mb']:.3g} | "
            f"{'yes' if row.get('agrees') else 'NO'} |")
    lines += [
        "",
        "Notes:",
        "- Ratio ref/BS > 1 means BioSuite is faster than the reference on this case.",
        "- 'traced peak' is the tracemalloc high-water mark of one call (Python",
        "  allocations, including NumPy arrays).  C-level allocations made inside",
        "  a reference library are not visible to tracemalloc, so the reference",
        "  memory column is a lower bound; use it for the BioSuite column only.",
        "- Each engine ran in a fresh child process; imports and input preparation",
        "  were outside the timer.  Timings are single-machine numbers.",
        "",
    ]
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, csv_path, md_path


def _run_parent(args) -> int:
    datasets_dir = Path(args.datasets_dir)
    results_dir = Path(args.results_dir)
    spec = SCALES[args.scale]
    if args.repeats is None:
        args.repeats = spec["repeats"]

    datasets = ensure_datasets(args.scale, datasets_dir, args.seed)
    cases = _build_cases(args.scale, args.cases)
    if not cases:
        print("no cases selected", file=sys.stderr)
        return 2

    payload = {
        "schema": "biosuite-benchmark/1",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "scale": args.scale,
        "seed": args.seed,
        "repeats": args.repeats,
        "environment": _environment(),
        "datasets": datasets,
        "cases": [],
    }

    for case, size in cases:
        row = {"case": case, "size": size, "size_label": _size_label(case, size, args.scale),
               "engines": {}}
        for engine in ENGINES:
            started = time.perf_counter()
            data = _run_child_case(case, size, engine, args)
            data["wall_s"] = time.perf_counter() - started
            row["engines"][engine] = data
        bs = row["engines"].get("biosuite", {})
        ref = row["engines"].get("biopython", {})
        if "error" in bs or "error" in ref:
            row["agrees"] = False
        else:
            row["agrees"] = bs.get("digest") == ref.get("digest")
            row["speed_ratio_ref_over_biosuite"] = (
                ref["median_s"] / bs["median_s"] if bs["median_s"] else None)
        payload["cases"].append(row)
        status = "ok" if row.get("agrees") else "CHECK"
        print(f"{case:18s} {row['size_label']:22s} "
              f"bs={bs.get('median_s', float('nan')):.4g}s "
              f"ref={ref.get('median_s', float('nan')):.4g}s "
              f"agree={status}", flush=True)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    json_path, csv_path, md_path = _write_reports(payload, results_dir, stamp, args.scale)
    print("\nwrote:")
    for path in (json_path, csv_path, md_path):
        print(f"  {path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scale", choices=sorted(SCALES), default="small")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=None,
                        help="timed repeats per case (default: scale preset)")
    parser.add_argument("--cases", default="",
                        help="comma-separated case names to run (default: all)")
    parser.add_argument("--datasets-dir", default=str(DEFAULT_DATASETS_DIR))
    parser.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    parser.add_argument("--timeout", type=int, default=900,
                        help="seconds allowed per child measurement")
    # Child-process switches (set by the parent only).
    parser.add_argument("--child-case", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--child-engine", default=None, choices=ENGINES, help=argparse.SUPPRESS)
    parser.add_argument("--child-size", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--child-repeats", type=int, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args.child_case:
        args.child_repeats = args.child_repeats or 1
        return _run_child(args)
    args.cases = [c for c in args.cases.split(",")] if args.cases else None
    return _run_parent(args)


if __name__ == "__main__":
    raise SystemExit(main())
