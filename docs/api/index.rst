API Reference
=============

This reference is generated from the source docstrings with Sphinx autodoc
(`docs/conf.py` enables ``autodoc``, ``napoleon`` for Google and NumPy
docstrings, and ``viewcode``).  Every public module of the package is listed
below, grouped by area.  Task-oriented walkthroughs live in
:doc:`../tutorials/index` and :doc:`../getting_started`.

Quick examples
--------------

Runnable snippets for the ten priority modules.  They run on a base install;
functions that need an optional package (``scanpy``, ``goatools``, ``kaleido``)
say so in their docstring or return an explanatory message.

.. code-block:: python

   # Sequence analysis
   from biosuite.core.sequence import gc_content, reverse_complement, translate

   seq = "ATGGCCATTGTAATGGGCCGCTGAAAGGGTGCCCGATAG"
   gc_content(seq)                # 56.41 (percent)
   reverse_complement("ATGCC")    # 'GGCAT'
   translate("ATGGCC")            # 'MA'

.. code-block:: python

   # Pairwise alignment (Needleman-Wunsch global, Smith-Waterman local)
   from biosuite.core.alignment import needleman_wunsch, smith_waterman

   needleman_wunsch("GATTACA", "GCATGCU")   # ('GATTACA', 'GCATGCU', -1)
   smith_waterman("TTTTACGTAAAA", "ACGT")   # ('ACGT', 'ACGT', 4)

.. code-block:: python

   # Molecular cloning: find sites, digest, print a report
   from biosuite.core.cloning import (
       find_restriction_sites, simulate_digestion, format_digest_report)

   seq = "GAATTC" + "A" * 20 + "GGATCC"
   find_restriction_sites(seq, enzyme="EcoRI")          # [0]
   result = simulate_digestion(seq, "EcoRI", topology="linear")
   print(format_digest_report(result))                  # fragments [1, 31] bp

.. code-block:: python

   # CRISPR guide design (built-in pure-Python designer)
   from biosuite.core.crispr import design_guides, format_crispr_report

   result = design_guides("ACGTACGTACGTACGTACGT" + "AGG" + "TTTTGGGGCCCCAAAA")
   print(format_crispr_report(result))                  # four guides with PAMs

.. code-block:: python

   # Differential expression on a small count table
   import pandas as pd
   from biosuite.core.expression import cpm_normalization, differential_expression

   counts = pd.DataFrame(
       {"ctrl_1": [10, 20], "ctrl_2": [12, 22], "treat_1": [40, 5], "treat_2": [44, 6]},
       index=["geneA", "geneB"])
   cpm_normalization(counts)
   differential_expression(counts, conditions=["ctrl", "ctrl", "treat", "treat"])

.. code-block:: python

   # Plot API: one export helper for matplotlib and Plotly figures
   from biosuite.plotting.plot_api import volcano, save_figure

   fig = volcano([2.0, -2.5, 0.5], [0.001, 0.4, 0.2])
   save_figure(fig, "volcano.png", dpi=150)             # PNG, PDF, SVG or TIFF
   interactive = volcano([2.0, -2.5], [0.001, 0.4], interactive=True)
   save_figure(interactive, "volcano.html")             # static export: [export] extra

.. code-block:: python

   # Database helpers: format an offline result; live searches need network
   from biosuite.core.databases import DBResult, format_search_results, cache_info

   result = DBResult(source="uniprot", query="p53 human",
                     records=[{"accession": "P04637"}])
   print(format_search_results(result))                 # '  1. accession: P04637'
   cache_info()                                         # entries per service

.. code-block:: python

   # Enrichment: which engines imported; run_ora / run_gsea need goatools / gseapy
   from biosuite.core.enrichment import check_enrichment_tools

   check_enrichment_tools()                             # {'goatools': ..., 'gseapy': ...}

.. code-block:: python

   # Single-cell: report formatting works without scanpy; the pipeline needs it
   from biosuite.core.single_cell import (
       SingleCellReport, check_single_cell_tools, format_sc_report)

   check_single_cell_tools()                            # {'scanpy': ..., 'anndata': ...}
   report = SingleCellReport(num_cells=1200, num_genes=2000, num_clusters=2,
                             cluster_counts={"0": 700, "1": 500})
   print(format_sc_report(report))

.. code-block:: python

   # NGS: parse one SAM alignment line
   from biosuite.core.ngs import parse_sam_read

   read = parse_sam_read("r1\t0\tchr1\t100\t60\t4M\t*\t0\t0\tACGT\tIIII")
   read["RNAME"], read["POS"], read["CIGAR"]            # ('chr1', 100, '4M')

Core Modules
------------

Sequence, alignment and search
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Sequence Analysis
^^^^^^^^^^^^^^^^^

.. automodule:: biosuite.core.sequence
   :members:
   :undoc-members:

Pairwise Alignment
^^^^^^^^^^^^^^^^^^

.. automodule:: biosuite.core.alignment
   :members:
   :undoc-members:

BLAST Search
^^^^^^^^^^^^

.. automodule:: biosuite.core.blast
   :members:
   :undoc-members:

Multiple Sequence Alignment
^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. automodule:: biosuite.core.msa
   :members:
   :undoc-members:

ORF Finder
^^^^^^^^^^

.. automodule:: biosuite.core.orf_finder
   :members:
   :undoc-members:

Codon Usage
^^^^^^^^^^^

.. automodule:: biosuite.core.codon_usage
   :members:
   :undoc-members:

File Formats
^^^^^^^^^^^^

.. automodule:: biosuite.core.file_formats
   :members:
   :undoc-members:

Validators
^^^^^^^^^^

.. automodule:: biosuite.core.validators
   :members:
   :undoc-members:

Parallel Processing
^^^^^^^^^^^^^^^^^^^

.. automodule:: biosuite.core.parallel
   :members:
   :undoc-members:

Phylogenetics, population genetics and GWAS
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Phylogenetics
^^^^^^^^^^^^^

.. automodule:: biosuite.core.phylogeny
   :members:
   :undoc-members:

Bayesian Phylogeny
^^^^^^^^^^^^^^^^^^

.. automodule:: biosuite.core.bayesian_phylogeny
   :members:
   :undoc-members:

Maximum-Likelihood Phylogeny
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. automodule:: biosuite.core.ml_phylogeny
   :members:
   :undoc-members:

Population Genetics
^^^^^^^^^^^^^^^^^^^

.. automodule:: biosuite.core.popgen
   :members:
   :undoc-members:

GWAS
^^^^

.. automodule:: biosuite.core.gwas
   :members:
   :undoc-members:

Expression, single-cell and enrichment
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Expression Analysis
^^^^^^^^^^^^^^^^^^^

.. automodule:: biosuite.core.expression
   :members:
   :undoc-members:

Single-Cell RNA-seq
^^^^^^^^^^^^^^^^^^^

.. automodule:: biosuite.core.single_cell
   :members:
   :undoc-members:

Transcript Quantification
^^^^^^^^^^^^^^^^^^^^^^^^^

.. automodule:: biosuite.core.quantification
   :members:
   :undoc-members:

GO and KEGG Enrichment
^^^^^^^^^^^^^^^^^^^^^^

.. automodule:: biosuite.core.enrichment
   :members:
   :undoc-members:

GO Browser
^^^^^^^^^^

.. automodule:: biosuite.core.go_browser
   :members:
   :undoc-members:

Survival Analysis
^^^^^^^^^^^^^^^^^

.. automodule:: biosuite.core.survival
   :members:
   :undoc-members:

Genomics and NGS
~~~~~~~~~~~~~~~~

NGS Utilities
^^^^^^^^^^^^^

.. automodule:: biosuite.core.ngs
   :members:
   :undoc-members:

Read Trimming
^^^^^^^^^^^^^

.. automodule:: biosuite.core.trimming
   :members:
   :undoc-members:

Read Alignment
^^^^^^^^^^^^^^

.. automodule:: biosuite.core.read_aligner
   :members:
   :undoc-members:

Variant Calling
^^^^^^^^^^^^^^^

.. automodule:: biosuite.core.variant_calling
   :members:
   :undoc-members:

Genome Assembly
^^^^^^^^^^^^^^^

.. automodule:: biosuite.core.assembly
   :members:
   :undoc-members:

Peak Calling
^^^^^^^^^^^^

.. automodule:: biosuite.core.peak_calling
   :members:
   :undoc-members:

Epigenomics
^^^^^^^^^^^

.. automodule:: biosuite.core.epigenomics
   :members:
   :undoc-members:

Metagenomics
^^^^^^^^^^^^

.. automodule:: biosuite.core.metagenomics
   :members:
   :undoc-members:

Cloning and CRISPR
~~~~~~~~~~~~~~~~~~

Molecular Cloning
^^^^^^^^^^^^^^^^^

.. automodule:: biosuite.core.cloning
   :members:
   :undoc-members:

CRISPR Guide Design
^^^^^^^^^^^^^^^^^^^

.. automodule:: biosuite.core.crispr
   :members:
   :undoc-members:

Structure, docking and epitopes
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Protein Structure
^^^^^^^^^^^^^^^^^

.. automodule:: biosuite.core.structure
   :members:
   :undoc-members:

Structure Prediction
^^^^^^^^^^^^^^^^^^^^

.. automodule:: biosuite.core.structure_prediction
   :members:
   :undoc-members:

Molecular Docking
^^^^^^^^^^^^^^^^^

.. automodule:: biosuite.core.docking
   :members:
   :undoc-members:

Epitope Prediction
^^^^^^^^^^^^^^^^^^

.. automodule:: biosuite.core.epitope
   :members:
   :undoc-members:

Metabolism and metabolomics
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Metabolism
^^^^^^^^^^

.. automodule:: biosuite.core.metabolism
   :members:
   :undoc-members:

Metabolomics
^^^^^^^^^^^^

.. automodule:: biosuite.core.metabolomics
   :members:
   :undoc-members:

Pathway Visualisation
^^^^^^^^^^^^^^^^^^^^^

.. automodule:: biosuite.core.pathway_viz
   :members:
   :undoc-members:

Machine learning and simulation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Machine Learning
^^^^^^^^^^^^^^^^

.. automodule:: biosuite.core.bio_ml
   :members:
   :undoc-members:

Molecular Dynamics
^^^^^^^^^^^^^^^^^^

.. automodule:: biosuite.core.md_simulation
   :members:
   :undoc-members:

Data sources and infrastructure
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Biological Databases
^^^^^^^^^^^^^^^^^^^^

.. automodule:: biosuite.core.databases
   :members:
   :undoc-members:

Logging
^^^^^^^

.. automodule:: biosuite.core.log
   :members:
   :undoc-members:

Plugin System
^^^^^^^^^^^^^

.. automodule:: biosuite.core.plugin
   :members:
   :undoc-members:

Provenance Tracking
^^^^^^^^^^^^^^^^^^^

.. automodule:: biosuite.core.provenance
   :members:
   :undoc-members:

Shared Utilities
^^^^^^^^^^^^^^^^

.. automodule:: biosuite.core.utils
   :members:
   :undoc-members:

Workflow
--------

Pipeline Builder
~~~~~~~~~~~~~~~~

.. automodule:: biosuite.core.workflow.pipeline
   :members:
   :undoc-members:

Batch Processing
~~~~~~~~~~~~~~~~

.. automodule:: biosuite.core.workflow.batch
   :members:
   :undoc-members:

Report Generation
~~~~~~~~~~~~~~~~~

.. automodule:: biosuite.core.workflow.report
   :members:
   :undoc-members:

Plotting
--------

Plot API
~~~~~~~~

.. automodule:: biosuite.plotting.plot_api
   :members:
   :undoc-members:

Interactive Plots
~~~~~~~~~~~~~~~~~

.. automodule:: biosuite.plotting.interactive_plots
   :members:
   :undoc-members:

Biological Plots
~~~~~~~~~~~~~~~~

.. automodule:: biosuite.plotting.biological_plots
   :members:
   :undoc-members:

Conservation Plots
~~~~~~~~~~~~~~~~~~

.. automodule:: biosuite.plotting.conservation_plots
   :members:
   :undoc-members:

Genome Browser
~~~~~~~~~~~~~~

.. automodule:: biosuite.plotting.genome_browser
   :members:
   :undoc-members:

Mathematical Plots
~~~~~~~~~~~~~~~~~~

.. automodule:: biosuite.plotting.math_plots
   :members:
   :undoc-members:

Network Plots
~~~~~~~~~~~~~

.. automodule:: biosuite.plotting.network_plots
   :members:
   :undoc-members:

Plasmid Maps
~~~~~~~~~~~~

.. automodule:: biosuite.plotting.plasmid_map
   :members:
   :undoc-members:

Sequence Viewer
~~~~~~~~~~~~~~~

.. automodule:: biosuite.plotting.sequence_viewer
   :members:
   :undoc-members:

Specialized Plots
~~~~~~~~~~~~~~~~~

.. automodule:: biosuite.plotting.specialized_plots
   :members:
   :undoc-members:

Synteny Dotplots
~~~~~~~~~~~~~~~~

.. automodule:: biosuite.plotting.synteny
   :members:
   :undoc-members:

UpSet Plots
~~~~~~~~~~~

.. automodule:: biosuite.plotting.upset_plots
   :members:
   :undoc-members:

Notebook Integration
--------------------

.. automodule:: biosuite.notebook
   :members:
   :undoc-members:
