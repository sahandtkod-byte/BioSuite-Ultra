"""Reviewed path-parameter classification for the agent gateway.

A capability function names its file and directory parameters; the gateway
must know whether each one is read, written, a file or a directory before it
can confine it to the sandbox.  Name rules cover the common spellings, and the
``OVERRIDES`` table records the reviewed exceptions where a name alone would
classify the parameter backwards (``index_dir`` built by ``build_salmon_index``
is an output; the ``reference`` of ``read_cram`` is an input).

Modes
-----
``input_file``        must exist and be a regular file inside the sandbox
``input_dir``         must exist and be a directory inside the sandbox
``input_conditional`` a plain name (for example a BLAST database name) passes
                      through; anything path-like is confined as an input
``output_file``       created inside the sandbox, parent directories included
``output_dir``        created inside the sandbox
"""
from __future__ import annotations

import re
from typing import Optional

__all__ = ["DIRECTORY_NAME", "INPUT_NAME", "OUTPUT_NAME", "OVERRIDES", "classify"]

OUTPUT_NAME = re.compile(r"\A(out|outdir|output)(_.+)?\Z")
DIRECTORY_NAME = re.compile(r"(dir|directory)\Z", re.IGNORECASE)
INPUT_NAME = re.compile(r"(file|path|fasta|fastq|dir|_r[12])\Z", re.IGNORECASE)

#: (capability_id, parameter) -> mode, for the reviewed exceptions.
OVERRIDES = {
    ("file_formats.read_cram", "reference"): "input_file",
    ("quantification.build_salmon_index", "index_dir"): "output_dir",
    ("quantification.kallisto_index", "index_file"): "output_file",
    ("quantification.salmon_quant", "index_dir"): "input_dir",
    ("quantification.kallisto_quant", "index_file"): "input_file",
    ("blast.run_blast", "database"): "input_conditional",
    ("blast.run_blast_quick", "database"): "input_conditional",
    ("metagenomics.classify_reads", "database"): "input_conditional",
}


def classify(capability_id: str, parameter: str) -> Optional[str]:
    """Return the sandbox mode for one parameter, or ``None`` when not a path."""
    mode = OVERRIDES.get((capability_id, parameter))
    if mode is not None:
        return mode
    if OUTPUT_NAME.search(parameter):
        return "output_dir" if DIRECTORY_NAME.search(parameter) else "output_file"
    if INPUT_NAME.search(parameter):
        return "input_dir" if DIRECTORY_NAME.search(parameter) else "input_file"
    return None
