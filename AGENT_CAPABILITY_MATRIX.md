# Agent capability matrix (BioSuite Ultra v7.1.0)

One row per catalog id. `mode` is the descriptor's invocation mode (`sync`, `both` = sync+job, `unsupported`). `availability` says why a capability is not callable through the generic path: `ready`, `requires-engine`, `network-required`, `unsafe` or `blocked`. No id is missing, duplicated or dropped, and every id has an input and output schema; `schema-missing` is impossible by construction and asserted by the test suite.

| # | id | title | safety | schema | mode | availability | reason | smallest fix |
|---|---|---|---|---|---|---|---|---|
| 1 | `alignment.needleman_wunsch` | Global pairwise alignment using Needleman-Wunsch algorithm | read_only | typed in/out | both | ready |  | - |
| 2 | `alignment.smith_waterman` | Local pairwise alignment using Smith-Waterman algorithm | read_only | typed in/out | both | ready |  | - |
| 3 | `alignment.multiple_alignment` | Progressive multiple sequence alignment | read_only | typed in/out | both | ready |  | - |
| 4 | `assembly.check_assembly_tools` | Detect spades/megahit availability | external_engine | typed in/out | both | ready |  | - |
| 5 | `assembly.assemble` | Assemble reads auto-selecting engine | file_output | typed in/out | both | requires-engine | requires local engine(s): megahit-core, spades, spades.py | install megahit-core, spades, spades.py and put it on PATH |
| 6 | `assembly.format_assembly_report` | Format AssemblyResult with stats table and top-contig preview | external_engine | typed in/out | both | requires-engine | requires local engine(s): megahit-core, spades, spades.py | install megahit-core, spades, spades.py and put it on PATH |
| 7 | `bayesian_phylogeny.check_bayesian_tools` | Detect mrbayes availability | external_engine | typed in/out | both | ready |  | - |
| 8 | `bayesian_phylogeny.run_bayesian` | Run Bayesian phylogeny | file_input | typed in/out | both | requires-engine | requires local engine(s): mb | install mb and put it on PATH |
| 9 | `bayesian_phylogeny.format_bayesian_report` | Format a BayesianResult as a plain-text report | external_engine | typed in/out | both | requires-engine | requires local engine(s): mb | install mb and put it on PATH |
| 10 | `bio_ml.check_ml_tools` | Public entry point of biosuite.core.bio_ml. | read_only | typed in/out | sync | ready |  | - |
| 11 | `bio_ml.train_random_forest` | Train Random Forest classifier with cross-validation | read_only | permissive in/out | sync | ready |  | - |
| 12 | `bio_ml.train_svm` | Train SVM classifier | read_only | permissive in/out | sync | ready |  | - |
| 13 | `bio_ml.train_random_forest_regressor` | Train Random Forest regressor for continuous outcomes | read_only | permissive in/out | sync | ready |  | - |
| 14 | `bio_ml.compute_roc_curve` | Compute ROC curve data points | read_only | permissive in/out | sync | ready |  | - |
| 15 | `bio_ml.select_features` | Rank feature columns and return the top ``n_features`` of them | read_only | permissive in/out | sync | ready |  | - |
| 16 | `bio_ml.format_ml_report` | Public entry point of biosuite.core.bio_ml. | read_only | permissive in/out | sync | ready |  | - |
| 17 | `blast.check_blast_installed` | Public availability probe mirroring other core modules | external_engine | typed in/out | both | ready |  | - |
| 18 | `blast.make_database` | Create a BLAST database from a FASTA file, and return what to pass as `database` | file_output | typed in/out | both | requires-engine | requires local engine(s): blastn | install blastn and put it on PATH |
| 19 | `blast.run_blast` | Run a BLAST search, auto-selecting the engine that is available | file_input | typed in/out | both | requires-engine | requires local engine(s): blastn | install blastn and put it on PATH |
| 20 | `blast.run_blast_quick` | One-liner convenience search of a raw query string | file_input | typed in/out | both | requires-engine | requires local engine(s): blastn | install blastn and put it on PATH |
| 21 | `blast.format_blast_result` | Format a BlastResult as a fixed-width text table | external_engine | typed in/out | both | requires-engine | requires local engine(s): blastn | install blastn and put it on PATH |
| 22 | `cloning.find_restriction_sites` | Find all restriction sites in *sequence* | read_only | typed in/out | sync | ready |  | - |
| 23 | `cloning.simulate_digestion` | Simulate restriction enzyme digestion | read_only | permissive in/out | sync | ready |  | - |
| 24 | `cloning.simulate_ligation` | Simulate ligation of DNA fragments with compatibility checking | read_only | typed in/out | sync | ready |  | - |
| 25 | `cloning.design_primers` | Design forward and reverse primers from the start and end of *target_seq* | read_only | typed in/out | sync | ready |  | - |
| 26 | `cloning.simulate_pcr` | Simulate PCR amplification | read_only | typed in/out | sync | ready |  | - |
| 27 | `cloning.verify_insert` | Verify that an insert is present and correctly oriented in a ligated product | read_only | typed in/out | sync | ready |  | - |
| 28 | `cloning.plot_virtual_gel` | Plot a virtual agarose gel with multiple sample lanes support | read_only | typed in/out | sync | ready |  | - |
| 29 | `cloning.format_digest_report` | Return a formatted text report for a digestion result | read_only | typed in/out | sync | ready |  | - |
| 30 | `cloning.format_primer_report` | Return a formatted text report for a primer pair dict | read_only | typed in/out | sync | ready |  | - |
| 31 | `cloning.format_pcr_report` | Return a formatted text report for a PCR result | read_only | typed in/out | sync | ready |  | - |
| 32 | `cloning.format_ligation_report` | Return a formatted text report for a ligation result | read_only | typed in/out | sync | ready |  | - |
| 33 | `codon_usage.codon_usage_table` | Codon frequencies for a coding sequence | read_only | permissive in/out | sync | ready |  | - |
| 34 | `codon_usage.kmer_composition` | k-mer counts and frequencies for a nucleotide sequence | read_only | permissive in/out | sync | ready |  | - |
| 35 | `codon_usage.sequence_complexity` | Sliding-window linguistic complexity of a nucleotide sequence | read_only | permissive in/out | sync | ready |  | - |
| 36 | `codon_usage.format_codon_usage` | Public entry point of biosuite.core.codon_usage. | read_only | permissive in/out | sync | ready |  | - |
| 37 | `codon_usage.format_kmer_composition` | Public entry point of biosuite.core.codon_usage. | read_only | permissive in/out | sync | ready |  | - |
| 38 | `crispr.check_crispr_tools` | Public entry point of biosuite.core.crispr. | read_only | typed in/out | sync | ready |  | - |
| 39 | `crispr.design_guides` | Design guide RNAs against a target sequence | read_only | permissive in/out | sync | ready |  | - |
| 40 | `crispr.format_crispr_report` | Public entry point of biosuite.core.crispr. | read_only | permissive in/out | sync | ready |  | - |
| 41 | `databases.search_ncbi` | Search NCBI databases via Entrez API | network_optional | typed in/out | sync | network-required | contacts a public database | set BIOSUITE_AGENT_ALLOW_NETWORK=1 and review the outbound policy |
| 42 | `databases.fetch_ncbi_sequence` | Fetch a sequence record from NCBI by accession number | network_optional | typed in/out | sync | network-required | contacts a public database | set BIOSUITE_AGENT_ALLOW_NETWORK=1 and review the outbound policy |
| 43 | `databases.search_uniprot` | Search UniProt protein database | network_optional | typed in/out | sync | network-required | contacts a public database | set BIOSUITE_AGENT_ALLOW_NETWORK=1 and review the outbound policy |
| 44 | `databases.fetch_uniprot` | Fetch a UniProt record by accession | network_optional | typed in/out | sync | network-required | contacts a public database | set BIOSUITE_AGENT_ALLOW_NETWORK=1 and review the outbound policy |
| 45 | `databases.search_pdb` | Search RCSB PDB for protein structures | network_optional | typed in/out | sync | network-required | contacts a public database | set BIOSUITE_AGENT_ALLOW_NETWORK=1 and review the outbound policy |
| 46 | `databases.search_kegg` | Search KEGG database | network_optional | typed in/out | sync | network-required | contacts a public database | set BIOSUITE_AGENT_ALLOW_NETWORK=1 and review the outbound policy |
| 47 | `databases.fetch_kegg_pathway` | Fetch a KEGG pathway record | network_optional | typed in/out | sync | network-required | contacts a public database | set BIOSUITE_AGENT_ALLOW_NETWORK=1 and review the outbound policy |
| 48 | `databases.search_ensembl` | Look up one Ensembl gene symbol | network_optional | typed in/out | sync | network-required | contacts a public database | set BIOSUITE_AGENT_ALLOW_NETWORK=1 and review the outbound policy |
| 49 | `databases.invalidate_cache` | Invalidate cached results | network_optional | typed in/out | sync | network-required | contacts a public database | set BIOSUITE_AGENT_ALLOW_NETWORK=1 and review the outbound policy |
| 50 | `databases.cache_info` | Return cache statistics: number of entries per service | network_optional | typed in/out | sync | network-required | contacts a public database | set BIOSUITE_AGENT_ALLOW_NETWORK=1 and review the outbound policy |
| 51 | `databases.search_all` | Search multiple databases sequentially | network_optional | typed in/out | sync | network-required | contacts a public database | set BIOSUITE_AGENT_ALLOW_NETWORK=1 and review the outbound policy |
| 52 | `databases.format_search_results` | Format search results as readable string | network_optional | permissive in/out | sync | network-required | contacts a public database | set BIOSUITE_AGENT_ALLOW_NETWORK=1 and review the outbound policy |
| 53 | `docking.check_docking_tools` | Public entry point of biosuite.core.docking. | external_engine | typed in/out | both | ready |  | - |
| 54 | `docking.dock` | Dock *ligand_file* into *receptor_file* | file_input | permissive in/out | both | requires-engine | requires local engine(s): autodock-vina, vina | install autodock-vina, vina and put it on PATH |
| 55 | `docking.format_docking_report` | Public entry point of biosuite.core.docking. | external_engine | permissive in/out | both | requires-engine | requires local engine(s): autodock-vina, vina | install autodock-vina, vina and put it on PATH |
| 56 | `enrichment.check_enrichment_tools` | Check which enrichment tools are available | read_only | typed in/out | sync | ready |  | - |
| 57 | `enrichment.run_ora` | Over-Representation Analysis (ORA) for Gene Ontology terms | file_input | permissive in/out | sync | ready |  | - |
| 58 | `enrichment.run_gsea` | Gene Set Enrichment Analysis (GSEA) using gseapy | read_only | permissive in/out | sync | ready |  | - |
| 59 | `enrichment.run_kegg_enrichment` | KEGG pathway enrichment analysis | read_only | permissive in/out | sync | ready |  | - |
| 60 | `enrichment.format_enrichment_report` | Format EnrichmentReport as readable string | read_only | permissive in/out | sync | ready |  | - |
| 61 | `epigenomics.parse_bisulfite_bed` | Parse bisulfite sequencing BED file with methylation calls | file_input | permissive in/out | sync | ready |  | - |
| 62 | `epigenomics.calculate_methylation_levels` | Calculate methylation statistics from bisulfite sites | read_only | permissive in/out | sync | ready |  | - |
| 63 | `epigenomics.find_dmrs` | Find differentially methylated regions between two groups | read_only | permissive in/out | sync | ready |  | - |
| 64 | `epigenomics.parse_atac_peaks` | Parse ATAC-seq peak BED file | file_input | permissive in/out | sync | ready |  | - |
| 65 | `epigenomics.atac_peak_stats` | Public entry point of biosuite.core.epigenomics. | read_only | permissive in/out | sync | ready |  | - |
| 66 | `epigenomics.format_epigenomics_report` | Public entry point of biosuite.core.epigenomics. | read_only | permissive in/out | sync | ready |  | - |
| 67 | `epitope.predict_t_cell_epitopes` | Predict T-cell epitopes based on MHC binding affinity | read_only | permissive in/out | sync | ready |  | - |
| 68 | `epitope.predict_b_cell_epitopes` | Predict B-cell epitopes based on surface accessibility and propensity | read_only | typed in/out | sync | ready |  | - |
| 69 | `epitope.predict_linear_epitopes` | Predict linear B-cell epitopes using multiple properties | read_only | permissive in/out | sync | ready |  | - |
| 70 | `epitope.cleavage_site_prediction` | Predict proteasomal cleavage sites (immunoproteasome) | read_only | permissive in/out | sync | ready |  | - |
| 71 | `epitope.iedb_to_table` | Format epitope results as a table | read_only | permissive in/out | sync | ready |  | - |
| 72 | `epitope.format_epitope_report` | Format combined T-cell and B-cell epitope results | read_only | permissive in/out | sync | ready |  | - |
| 73 | `expression.read_counts_matrix` | Read a gene count matrix (featureCounts/HTSeq output) | file_input | typed in/out | sync | ready |  | - |
| 74 | `expression.cpm_normalization` | Convert raw counts to Counts Per Million (CPM) | read_only | typed in/out | sync | ready |  | - |
| 75 | `expression.tpm_normalization` | Transcripts Per Million (TPM) normalization | read_only | permissive in/out | sync | ready |  | - |
| 76 | `expression.deseq2_normalization` | Median-of-ratios normalization (DESeq2 size factors) | read_only | typed in/out | sync | ready |  | - |
| 77 | `expression.variance_stabilizing_transformation` | Variance Stabilizing Transformation (VST) for count data | read_only | permissive in/out | sync | ready |  | - |
| 78 | `expression.calculate_fold_change` | Calculate log2 fold-change between two groups | read_only | typed in/out | sync | ready |  | - |
| 79 | `expression.calculate_effect_size` | Calculate effect size measures for differential expression | read_only | typed in/out | sync | ready |  | - |
| 80 | `expression.differential_expression` | Perform differential expression analysis between two groups | read_only | typed in/out | sync | ready |  | - |
| 81 | `file_formats.parse_bed` | Parse BED file into list of BEDRecord objects | file_input | permissive in/out | sync | ready |  | - |
| 82 | `file_formats.parse_gff` | Parse GFF3 file into list of GFFRecord objects | file_input | permissive in/out | sync | ready |  | - |
| 83 | `file_formats.parse_newick` | Parse Newick format tree string into TreeNode objects | read_only | permissive in/out | sync | ready |  | - |
| 84 | `file_formats.tree_to_newick` | Convert TreeNode to a Newick format string | read_only | permissive in/out | sync | ready |  | - |
| 85 | `file_formats.tree_to_ascii` | Convert tree to ASCII art for display | read_only | permissive in/out | sync | ready |  | - |
| 86 | `file_formats.parse_stockholm` | Parse Stockholm format alignment file | file_input | permissive in/out | sync | ready |  | - |
| 87 | `file_formats.bed_to_dataframe` | Convert BED records to pandas DataFrame | read_only | permissive in/out | sync | ready |  | - |
| 88 | `file_formats.gff_to_dataframe` | Convert GFF records to pandas DataFrame | read_only | permissive in/out | sync | ready |  | - |
| 89 | `file_formats.format_bed_summary` | Public entry point of biosuite.core.file_formats. | read_only | permissive in/out | sync | ready |  | - |
| 90 | `file_formats.format_gff_summary` | Public entry point of biosuite.core.file_formats. | read_only | permissive in/out | sync | ready |  | - |
| 91 | `file_formats.read_bigwig` | Read BigWig file as numpy array | file_input | permissive in/out | sync | ready |  | - |
| 92 | `file_formats.bigwig_summary` | Summarize BigWig data into bins | file_input | permissive in/out | sync | ready |  | - |
| 93 | `file_formats.format_bigwig_summary` | Format BigWig summary as text, listing at most BIGWIG_REPORT_ROWS bins | read_only | permissive in/out | sync | ready |  | - |
| 94 | `file_formats.read_cram` | Read CRAM file and return alignment records | file_input | permissive in/out | sync | ready |  | - |
| 95 | `file_formats.read_bam` | Read BAM file and return alignment records (pysam-backed) | file_input | permissive in/out | sync | ready |  | - |
| 96 | `file_formats.read_bcf` | Read a BCF file (the binary VCF) into a list of variant records | file_input | permissive in/out | sync | ready |  | - |
| 97 | `file_formats.parse_gtf` | Parse GTF (Gene Transfer Format) file | file_input | permissive in/out | sync | ready |  | - |
| 98 | `file_formats.parse_saf` | Parse SAF (Simple Annotation Format) file | file_input | permissive in/out | sync | ready |  | - |
| 99 | `file_formats.read_bam_index` | Read BAM index (.bai) file and return basic metadata | file_input | permissive in/out | sync | ready |  | - |
| 100 | `file_formats.read_vcf_index` | Read VCF tabix index (.tbi) file | file_input | permissive in/out | sync | ready |  | - |
| 101 | `file_formats.detect_file_format` | Detect bioinformatics file format from extension | file_input | permissive in/out | sync | ready |  | - |
| 102 | `file_formats.read_file` | Universal file reader that auto-detects format from the file's extension | file_input | permissive in/out | sync | ready |  | - |
| 103 | `file_formats.format_file_summary` | Format file read result as human-readable text | read_only | permissive in/out | sync | ready |  | - |
| 104 | `go_browser.go_enrichment` | Score each GO term against a gene list with Fisher's exact test | read_only | permissive in/out | sync | ready |  | - |
| 105 | `go_browser.format_go_results` | Format GO term search results | read_only | permissive in/out | sync | ready |  | - |
| 106 | `gwas.gwas_chi_squared` | Perform chi-squared test for one SNP | read_only | typed in/out | sync | ready |  | - |
| 107 | `gwas.run_gwas` | Run GWAS on a DataFrame of SNP data | read_only | permissive in/out | sync | ready |  | - |
| 108 | `gwas.detect_lead_snps` | Detect lead (top) SNPs per locus | read_only | permissive in/out | sync | ready |  | - |
| 109 | `gwas.generate_gwas_data` | Generate simulated GWAS data for testing/demo | read_only | typed in/out | sync | ready |  | - |
| 110 | `gwas.format_gwas_report` | Format GWAS results as text report | read_only | permissive in/out | sync | ready |  | - |
| 111 | `log.get_logger` | Get a logger for a module | unsafe | typed in/out | unsupported | unsafe | returns a configured process logger | do not expose to agents; run the equivalent in-process with explicit operator consent |
| 112 | `log.log_performance` | Log performance metrics for an analysis step | unsafe | typed in/out | unsupported | unsafe | writes to the process log | do not expose to agents; run the equivalent in-process with explicit operator consent |
| 113 | `log.log_exception` | Log exception type and frame locations without private messages or source | unsafe | typed in/out | unsupported | unsafe | requires a live in-process object that JSON cannot carry; no JSON form: logger (Logger) | do not expose to agents; run the equivalent in-process with explicit operator consent |
| 114 | `log.log_warning` | Log a warning message | unsafe | typed in/out | unsupported | unsafe | writes to the process log | do not expose to agents; run the equivalent in-process with explicit operator consent |
| 115 | `log.log_error` | Log an error with optional exception info | unsafe | typed in/out | unsupported | unsafe | writes to the process log | do not expose to agents; run the equivalent in-process with explicit operator consent |
| 116 | `log.log_step` | Log an analysis step (replaces print-based step logging) | unsafe | typed in/out | unsupported | unsafe | writes to the process log | do not expose to agents; run the equivalent in-process with explicit operator consent |
| 117 | `md_simulation.parse_pdb` | Parse a PDB file into a PDBStructure | file_input | typed in/out | both | ready |  | - |
| 118 | `md_simulation.assign_lj_parameters` | Assign LJ parameters from atom names / element types | read_only | typed in/out | both | ready |  | - |
| 119 | `md_simulation.lj_cutoff_correction` | Long-range tail correction for the LJ energy of ``n`` atoms | read_only | typed in/out | both | ready |  | - |
| 120 | `md_simulation.compute_lj_energy` | Compute Lennard-Jones energy and forces with cutoff and tail correction | read_only | typed in/out | both | ready |  | - |
| 121 | `md_simulation.compute_bond_energy` | Harmonic bond potential: E = 0.5 * k * (r - r0)^2 | read_only | typed in/out | both | ready |  | - |
| 122 | `md_simulation.compute_angle_energy` | Harmonic angle potential: E = 0.5 * k * (theta - theta0)^2 | read_only | typed in/out | both | ready |  | - |
| 123 | `md_simulation.compute_forces` | Total potential energy and forces from LJ + bonds + angles | read_only | typed in/out | both | ready |  | - |
| 124 | `md_simulation.minimize_energy` | Steepest-descent energy minimisation | read_only | typed in/out | both | ready |  | - |
| 125 | `md_simulation.compute_temperature` | Instantaneous temperature from kinetic energy | read_only | typed in/out | both | ready |  | - |
| 126 | `md_simulation.berendsen_thermostat` | Berendsen velocity rescaling thermostat | read_only | typed in/out | both | ready |  | - |
| 127 | `md_simulation.velocity_verlet_step` | One Velocity Verlet step with Berendsen thermostat | read_only | typed in/out | both | ready |  | - |
| 128 | `md_simulation.compute_rmsd` | Root-mean-square deviation between two coordinate sets | read_only | typed in/out | both | ready |  | - |
| 129 | `md_simulation.compute_radius_of_gyration` | Mass-weighted radius of gyration | read_only | typed in/out | both | ready |  | - |
| 130 | `md_simulation.write_pdb` | Write a PDB file, preserving original metadata when available | file_output | typed in/out | both | ready |  | - |
| 131 | `md_simulation.check_md_tools` | Which optional MD engines this install can reach | read_only | typed in/out | both | ready |  | - |
| 132 | `md_simulation.run_simulation` | Run molecular dynamics simulation | file_output | permissive in/out | both | ready |  | - |
| 133 | `md_simulation.format_md_report` | Human-readable report string | read_only | typed in/out | both | ready |  | - |
| 134 | `metabolism.check_metabolism_tools` | Public entry point of biosuite.core.metabolism. | read_only | typed in/out | sync | ready |  | - |
| 135 | `metabolism.run_fba` | Maximise an objective flux, with COBRApy when a model file can be solved | file_input | permissive in/out | sync | ready |  | - |
| 136 | `metabolism.knockout_analysis` | Simulate single-gene knockouts. Needs COBRApy: without it, nothing is tested | file_input | permissive in/out | sync | ready |  | - |
| 137 | `metabolism.create_stoichiometric_matrix` | Build the S matrix (metabolites x reactions) of a parsed reaction dict | read_only | permissive in/out | sync | ready |  | - |
| 138 | `metabolism.format_flux_report` | The text a user reads as the result of an FBA run | read_only | permissive in/out | sync | ready |  | - |
| 139 | `metabolomics.detect_peaks` | Detect peaks in a chromatogram or mass spectrum | read_only | permissive in/out | sync | ready |  | - |
| 140 | `metabolomics.detect_features_from_matrix` | Detect features across multiple samples from a 2D intensity matrix | read_only | permissive in/out | sync | ready |  | - |
| 141 | `metabolomics.align_features` | Align detected features across samples | read_only | permissive in/out | sync | ready |  | - |
| 142 | `metabolomics.anova_test` | Perform ANOVA test across groups for each feature | read_only | permissive in/out | sync | ready |  | - |
| 143 | `metabolomics.pca_feature_matrix` | PCA of metabolomics feature matrix | read_only | permissive in/out | sync | ready |  | - |
| 144 | `metabolomics.format_metabolomics_report` | Public entry point of biosuite.core.metabolomics. | read_only | permissive in/out | sync | ready |  | - |
| 145 | `metagenomics.check_metagenomics_tools` | Which external metagenomics engines this machine can run | external_engine | typed in/out | sync | ready |  | - |
| 146 | `metagenomics.shannon_entropy` | Public entry point of biosuite.core.metagenomics. | external_engine | permissive in/out | sync | requires-engine | requires local engine(s): kraken2 | install kraken2 and put it on PATH |
| 147 | `metagenomics.simpson_index` | Public entry point of biosuite.core.metagenomics. | external_engine | permissive in/out | sync | requires-engine | requires local engine(s): kraken2 | install kraken2 and put it on PATH |
| 148 | `metagenomics.chao1_estimator` | Chao1 richness: the singleton/doubleton counts decide the extrapolation | external_engine | permissive in/out | sync | requires-engine | requires local engine(s): kraken2 | install kraken2 and put it on PATH |
| 149 | `metagenomics.bray_curtis_distance` | Public entry point of biosuite.core.metagenomics. | external_engine | permissive in/out | sync | requires-engine | requires local engine(s): kraken2 | install kraken2 and put it on PATH |
| 150 | `metagenomics.compute_alpha_diversity` | Public entry point of biosuite.core.metagenomics. | external_engine | permissive in/out | sync | requires-engine | requires local engine(s): kraken2 | install kraken2 and put it on PATH |
| 151 | `metagenomics.compute_beta_diversity` | Pairwise Bray-Curtis distances between samples | external_engine | permissive in/out | sync | requires-engine | requires local engine(s): kraken2 | install kraken2 and put it on PATH |
| 152 | `metagenomics.classify_reads` | Classify the reads of a FASTQ file | file_input | permissive in/out | sync | requires-engine | requires local engine(s): kraken2 | install kraken2 and put it on PATH |
| 153 | `metagenomics.analyze_diversity` | Per-sample alpha diversity plus the pairwise beta matrix | external_engine | permissive in/out | sync | requires-engine | requires local engine(s): kraken2 | install kraken2 and put it on PATH |
| 154 | `metagenomics.format_metagenomics_report` | Public entry point of biosuite.core.metagenomics. | external_engine | permissive in/out | sync | requires-engine | requires local engine(s): kraken2 | install kraken2 and put it on PATH |
| 155 | `metagenomics.classify_16s_rna` | Classify 16S rRNA sequences against a reference database | external_engine | permissive in/out | sync | requires-engine | requires local engine(s): kraken2 | install kraken2 and put it on PATH |
| 156 | `metagenomics.alpha_diversity_single` | Compute alpha diversity for a single sample | external_engine | permissive in/out | sync | requires-engine | requires local engine(s): kraken2 | install kraken2 and put it on PATH |
| 157 | `metagenomics.format_16s_report` | Format 16S rRNA classification results | external_engine | permissive in/out | sync | requires-engine | requires local engine(s): kraken2 | install kraken2 and put it on PATH |
| 158 | `ml_phylogeny.check_phylo_tools` | Which external phylogenetics engines are usable | external_engine | typed in/out | both | ready |  | - |
| 159 | `ml_phylogeny.build_tree` | Build a phylogenetic tree | file_input | permissive in/out | both | requires-engine | requires local engine(s): RAxML, iqtree, raxml-ng | install RAxML, iqtree, raxml-ng and put it on PATH |
| 160 | `ml_phylogeny.parse_newick` | Read a Newick string into a ``Bio.Phylo`` tree, or return None | external_engine | permissive in/out | both | requires-engine | requires local engine(s): RAxML, iqtree, raxml-ng | install RAxML, iqtree, raxml-ng and put it on PATH |
| 161 | `ml_phylogeny.format_phylo_report` | Public entry point of biosuite.core.ml_phylogeny. | external_engine | permissive in/out | both | requires-engine | requires local engine(s): RAxML, iqtree, raxml-ng | install RAxML, iqtree, raxml-ng and put it on PATH |
| 162 | `msa.check_tools` | Detect availability of external MSA tools | external_engine | typed in/out | both | ready |  | - |
| 163 | `msa.auto_align` | Align sequences, choosing the engine ``method`` asks for | external_engine | typed in/out | both | requires-engine | requires local engine(s): clustalo, mafft, muscle | install clustalo, mafft, muscle and put it on PATH |
| 164 | `msa.run_clustal_omega` | Explicit Clustal Omega wrapper (raises if it is not installed) | external_engine | typed in/out | both | requires-engine | requires local engine(s): clustalo, mafft, muscle | install clustalo, mafft, muscle and put it on PATH |
| 165 | `msa.run_muscle` | Explicit MUSCLE wrapper (raises if it is not installed) | external_engine | typed in/out | both | requires-engine | requires local engine(s): clustalo, mafft, muscle | install clustalo, mafft, muscle and put it on PATH |
| 166 | `msa.run_mafft` | Explicit MAFFT wrapper (raises if it is not installed) | external_engine | typed in/out | both | requires-engine | requires local engine(s): clustalo, mafft, muscle | install clustalo, mafft, muscle and put it on PATH |
| 167 | `msa.compute_conservation` | Per-column conservation scores from an alignment | external_engine | typed in/out | both | requires-engine | requires local engine(s): clustalo, mafft, muscle | install clustalo, mafft, muscle and put it on PATH |
| 168 | `msa.consensus_sequence` | Build consensus sequence from an MSA using majority rule | external_engine | typed in/out | both | requires-engine | requires local engine(s): clustalo, mafft, muscle | install clustalo, mafft, muscle and put it on PATH |
| 169 | `msa.alignment_statistics` | Summary statistics for an alignment | external_engine | typed in/out | both | requires-engine | requires local engine(s): clustalo, mafft, muscle | install clustalo, mafft, muscle and put it on PATH |
| 170 | `msa.format_alignment` | Render an alignment as wrapped text with optional conservation row | external_engine | typed in/out | both | requires-engine | requires local engine(s): clustalo, mafft, muscle | install clustalo, mafft, muscle and put it on PATH |
| 171 | `msa.read_fasta_for_msa` | Read unaligned FASTA sequences for MSA input | file_input | typed in/out | both | requires-engine | requires local engine(s): clustalo, mafft, muscle | install clustalo, mafft, muscle and put it on PATH |
| 172 | `ngs.read_bam_header` | Return header dictionary from BAM file | file_input | permissive in/out | sync | ready |  | - |
| 173 | `ngs.read_vcf` | Read VCF file and return DataFrame with CHROM, POS, REF, ALT, QUAL, INFO | file_input | permissive in/out | sync | ready |  | - |
| 174 | `ngs.manhattan_from_vcf` | Convert VCF DataFrame to Manhattan plot data (chrom, pos, -log10(p)) | read_only | permissive in/out | sync | ready |  | - |
| 175 | `ngs.read_sam` | Read a SAM file and return a list of parsed read records | file_input | permissive in/out | sync | ready |  | - |
| 176 | `ngs.parse_sam_header` | Parse header lines from a SAM file into a line-classified dict | file_input | permissive in/out | sync | ready |  | - |
| 177 | `ngs.parse_sam_read` | Parse a single SAM alignment line into a dict | read_only | permissive in/out | sync | ready |  | - |
| 178 | `ngs.compute_coverage` | Compute per-base or windowed coverage from a BAM file | file_input | permissive in/out | sync | ready |  | - |
| 179 | `ngs.intersect_bed_vcf` | Intersect BED intervals with VCF variant positions | file_input | permissive in/out | sync | ready |  | - |
| 180 | `ngs.coverage_from_bed` | Compute mean coverage over each BED interval | file_input | permissive in/out | sync | ready |  | - |
| 181 | `ngs.vcf_summary` | Compute summary statistics from a VCF file | file_input | permissive in/out | sync | ready |  | - |
| 182 | `ngs.compute_ts_tv_ratio` | Compute transition/transversion ratio from a VCF file | file_input | permissive in/out | sync | ready |  | - |
| 183 | `orf_finder.find_orfs` | Find all open reading frames in a sequence | read_only | permissive in/out | sync | ready |  | - |
| 184 | `orf_finder.find_restriction_sites` | Find restriction enzyme cut sites in a sequence | read_only | permissive in/out | sync | ready |  | - |
| 185 | `orf_finder.design_primers` | Design PCR primers for a target region | read_only | permissive in/out | sync | ready |  | - |
| 186 | `orf_finder.format_orf_results` | Public entry point of biosuite.core.orf_finder. | read_only | permissive in/out | sync | ready |  | - |
| 187 | `orf_finder.format_restriction_sites` | Public entry point of biosuite.core.orf_finder. | read_only | permissive in/out | sync | ready |  | - |
| 188 | `orf_finder.format_primers` | Public entry point of biosuite.core.orf_finder. | read_only | permissive in/out | sync | ready |  | - |
| 189 | `parallel.get_optimal_workers` | Determine optimal number of workers based on system resources | read_only | typed in/out | sync | ready |  | - |
| 190 | `parallel.parallel_map` | Apply a function to all items in parallel | unsafe | typed in/out | unsupported | unsafe | requires a live in-process object that JSON cannot carry; no JSON form: func (Callable) | do not expose to agents; run the equivalent in-process with explicit operator consent |
| 191 | `parallel.parallel_submit` | Submit heterogeneous tasks in parallel | read_only | typed in/out | sync | ready |  | - |
| 192 | `parallel.parallel_gc_content` | Calculate GC content for multiple sequences in parallel | read_only | typed in/out | sync | ready |  | - |
| 193 | `parallel.parallel_reverse_complement` | Compute reverse complement for multiple sequences in parallel | read_only | typed in/out | sync | ready |  | - |
| 194 | `parallel.parallel_translate` | Translate multiple DNA sequences in parallel | read_only | typed in/out | sync | ready |  | - |
| 195 | `parallel.parallel_align_pairs` | Align multiple sequence pairs in parallel | read_only | typed in/out | sync | ready |  | - |
| 196 | `parallel.get_default_pool` | Get or create a default worker pool for reuse | unsafe | typed in/out | unsupported | unsafe | returns the process-wide worker pool | do not expose to agents; run the equivalent in-process with explicit operator consent |
| 197 | `parallel.shutdown_default_pool` | Shutdown the default worker pool | unsafe | typed in/out | unsupported | unsafe | shuts down the process-wide worker pool | do not expose to agents; run the equivalent in-process with explicit operator consent |
| 198 | `pathway_viz.draw_pathway` | Draw a pathway map | read_only | permissive in/out | sync | ready |  | - |
| 199 | `pathway_viz.create_kegg_style_pathway` | Create a sample KEGG-style MAPK signaling pathway | read_only | typed in/out | sync | ready |  | - |
| 200 | `pathway_viz.create_custom_pathway` | Create a custom pathway from gene names | read_only | permissive in/out | sync | ready |  | - |
| 201 | `pathway_viz.format_pathway_report` | Format pathway info as text | read_only | permissive in/out | sync | ready |  | - |
| 202 | `peak_calling.check_peak_tools` | Public entry point of biosuite.core.peak_calling. | external_engine | typed in/out | both | ready |  | - |
| 203 | `peak_calling.call_peaks` | Call ChIP-seq peaks, preferring MACS2 when it is installed | file_output | permissive in/out | both | requires-engine | requires local engine(s): macs2 | install macs2 and put it on PATH |
| 204 | `peak_calling.annotate_peaks_with_genes` | Public entry point of biosuite.core.peak_calling. | file_input | permissive in/out | both | requires-engine | requires local engine(s): macs2 | install macs2 and put it on PATH |
| 205 | `peak_calling.format_peak_report` | Public entry point of biosuite.core.peak_calling. | external_engine | permissive in/out | both | requires-engine | requires local engine(s): macs2 | install macs2 and put it on PATH |
| 206 | `phylogeny.p_distance` | Proportion of differing sites (ignoring gaps) | read_only | permissive in/out | sync | ready |  | - |
| 207 | `phylogeny.distance_matrix` | Compute pairwise p-distance matrix for list of sequences (same length) | read_only | permissive in/out | sync | ready |  | - |
| 208 | `phylogeny.upgma_tree` | Build a UPGMA linkage matrix with SciPy (method='average') | read_only | permissive in/out | sync | ready |  | - |
| 209 | `phylogeny.plot_phylogenetic_tree` | Plot dendrogram from linkage matrix | read_only | permissive in/out | sync | ready |  | - |
| 210 | `plugin.get_plugin_manager` | Get or create the global plugin manager | unsafe | typed in/out | unsupported | unsafe | returns the live plugin manager and mutates process-wide plugin state | do not expose to agents; run the equivalent in-process with explicit operator consent |
| 211 | `popgen.hardy_weinberg_test` | Chi-square test of Hardy-Weinberg equilibrium at a biallelic locus | read_only | permissive in/out | sync | ready |  | - |
| 212 | `popgen.calculate_fst` | Calculate pairwise FST between populations (Nei's Gst estimator) | read_only | permissive in/out | sync | ready |  | - |
| 213 | `popgen.nucleotide_diversity` | Average per-site nucleotide diversity (pi) of one population | read_only | permissive in/out | sync | ready |  | - |
| 214 | `popgen.tajimas_d` | Calculate Tajima's D from a diploid genotype matrix | read_only | permissive in/out | sync | ready |  | - |
| 215 | `popgen.linkage_disequilibrium` | Calculate pairwise LD (r-squared) between sites | read_only | permissive in/out | sync | ready |  | - |
| 216 | `popgen.pca_genotypes` | PCA of genotype data | read_only | permissive in/out | sync | ready |  | - |
| 217 | `popgen.full_analysis` | Run complete population genetics analysis | read_only | permissive in/out | sync | ready |  | - |
| 218 | `popgen.format_popgen_report` | Public entry point of biosuite.core.popgen. | read_only | permissive in/out | sync | ready |  | - |
| 219 | `provenance.dumps_params` | Serialise step parameters, never raising on exotic scientific objects | read_only | permissive in/out | sync | ready |  | - |
| 220 | `provenance.tracked` | Decorator that automatically records function calls to a ProvenanceTracker | unsafe | permissive in/out | unsupported | unsafe | decorator that registers a tracker on a live callable | do not expose to agents; run the equivalent in-process with explicit operator consent |
| 221 | `provenance.get_global_tracker` | Get or create the global provenance tracker (thread-safe) | unsafe | typed in/out | unsupported | unsafe | returns the live provenance tracker singleton | do not expose to agents; run the equivalent in-process with explicit operator consent |
| 222 | `provenance.set_global_tracker` | Set the global provenance tracker (pass None to drop it) | read_only | permissive in/out | sync | ready |  | - |
| 223 | `provenance.record_step` | Record a step to the global tracker | read_only | permissive in/out | sync | ready |  | - |
| 224 | `quantification.check_quantification_tools` | Public entry point of biosuite.core.quantification. | external_engine | typed in/out | both | ready |  | - |
| 225 | `quantification.build_salmon_index` | Public entry point of biosuite.core.quantification. | file_output | permissive in/out | both | requires-engine | requires local engine(s): kallisto, salmon | install kallisto, salmon and put it on PATH |
| 226 | `quantification.kallisto_index` | Public entry point of biosuite.core.quantification. | file_output | permissive in/out | both | requires-engine | requires local engine(s): kallisto, salmon | install kallisto, salmon and put it on PATH |
| 227 | `quantification.salmon_quant` | Quantify with Salmon, building an index from the transcriptome if asked | file_output | permissive in/out | both | requires-engine | requires local engine(s): kallisto, salmon | install kallisto, salmon and put it on PATH |
| 228 | `quantification.kallisto_quant` | Quantify with Kallisto, building an index from the transcriptome if asked | file_output | permissive in/out | both | requires-engine | requires local engine(s): kallisto, salmon | install kallisto, salmon and put it on PATH |
| 229 | `quantification.quantify_reads` | Quantify RNA-seq reads against a transcriptome using built-in engine | file_input | permissive in/out | both | requires-engine | requires local engine(s): kallisto, salmon | install kallisto, salmon and put it on PATH |
| 230 | `quantification.merge_quantification_results` | Merge per-sample TPM columns into one transcript x sample matrix | external_engine | permissive in/out | both | requires-engine | requires local engine(s): kallisto, salmon | install kallisto, salmon and put it on PATH |
| 231 | `quantification.format_quant_report` | Public entry point of biosuite.core.quantification. | external_engine | permissive in/out | both | requires-engine | requires local engine(s): kallisto, salmon | install kallisto, salmon and put it on PATH |
| 232 | `read_aligner.check_aligner_tools` | Detect bwa/bowtie2 availability on PATH | external_engine | typed in/out | both | ready |  | - |
| 233 | `read_aligner.align_reads` | Align reads auto-selecting best available engine | file_output | typed in/out | both | requires-engine | requires local engine(s): bowtie2, bwa | install bowtie2, bwa and put it on PATH |
| 234 | `read_aligner.format_alignment_report` | Format AlignmentReport with mapping-rate breakdown table | external_engine | typed in/out | both | requires-engine | requires local engine(s): bowtie2, bwa | install bowtie2, bwa and put it on PATH |
| 235 | `sequence.read_fasta` | Parse a FASTA file into (header, sequence) tuples | file_input | typed in/out | sync | ready |  | - |
| 236 | `sequence.read_fastq` | Parse a FASTQ file into (name, sequence, quality) tuples | file_input | typed in/out | sync | ready |  | - |
| 237 | `sequence.read_genbank` | Parse a GenBank file into (id, sequence, features) tuples | file_input | typed in/out | sync | ready |  | - |
| 238 | `sequence.validate_nucleotide_sequence` | Return *seq* as a string after checking it really is nucleotides | read_only | permissive in/out | sync | ready |  | - |
| 239 | `sequence.gc_content` | Calculate GC content as a percentage | read_only | typed in/out | sync | ready |  | - |
| 240 | `sequence.reverse_complement` | Compute the reverse complement of a DNA sequence | read_only | typed in/out | sync | ready |  | - |
| 241 | `sequence.translate` | Translate a nucleotide sequence to protein using the standard genetic code | read_only | typed in/out | sync | ready |  | - |
| 242 | `sequence.sequence_stats` | Compute base composition statistics for a nucleotide sequence | read_only | typed in/out | sync | ready |  | - |
| 243 | `sequence.quality_stats` | Compute Phred quality score statistics from a FASTQ quality string | read_only | typed in/out | sync | ready |  | - |
| 244 | `single_cell.check_single_cell_tools` | Report each engine by what actually imported | read_only | typed in/out | sync | ready |  | - |
| 245 | `single_cell.load_count_matrix` | Public entry point of biosuite.core.single_cell. | file_input | permissive in/out | sync | ready |  | - |
| 246 | `single_cell.qc_filter` | Public entry point of biosuite.core.single_cell. | read_only | permissive in/out | sync | ready |  | - |
| 247 | `single_cell.normalize_and_log` | Public entry point of biosuite.core.single_cell. | read_only | permissive in/out | sync | ready |  | - |
| 248 | `single_cell.find_highly_variable_genes` | Public entry point of biosuite.core.single_cell. | read_only | permissive in/out | sync | ready |  | - |
| 249 | `single_cell.scale_and_pca` | Scale and reduce to ``n_pcs`` principal components | read_only | permissive in/out | sync | ready |  | - |
| 250 | `single_cell.compute_neighbors` | Public entry point of biosuite.core.single_cell. | read_only | permissive in/out | sync | ready |  | - |
| 251 | `single_cell.run_umap` | Public entry point of biosuite.core.single_cell. | read_only | permissive in/out | sync | ready |  | - |
| 252 | `single_cell.cluster_leiden` | Public entry point of biosuite.core.single_cell. | read_only | permissive in/out | sync | ready |  | - |
| 253 | `single_cell.cluster_louvain` | Public entry point of biosuite.core.single_cell. | read_only | permissive in/out | sync | ready |  | - |
| 254 | `single_cell.find_marker_genes` | Public entry point of biosuite.core.single_cell. | read_only | permissive in/out | sync | ready |  | - |
| 255 | `single_cell.compute_pseudotime` | Diffusion maps and diffusion pseudotime | read_only | permissive in/out | sync | ready |  | - |
| 256 | `single_cell.run_full_pipeline` | Public entry point of biosuite.core.single_cell. | read_only | permissive in/out | sync | ready |  | - |
| 257 | `single_cell.format_sc_report` | Public entry point of biosuite.core.single_cell. | read_only | permissive in/out | sync | ready |  | - |
| 258 | `structure.check_structure_tools` | Public entry point of biosuite.core.structure. | external_engine | typed in/out | both | ready |  | - |
| 259 | `structure.parse_pdb` | Public entry point of biosuite.core.structure. | file_input | permissive in/out | both | requires-engine | requires local engine(s): dssp, mkdssp | install dssp, mkdssp and put it on PATH |
| 260 | `structure.get_structure_info` | Public entry point of biosuite.core.structure. | external_engine | permissive in/out | both | requires-engine | requires local engine(s): dssp, mkdssp | install dssp, mkdssp and put it on PATH |
| 261 | `structure.compute_secondary_structure` | Public entry point of biosuite.core.structure. | file_input | permissive in/out | both | requires-engine | requires local engine(s): dssp, mkdssp | install dssp, mkdssp and put it on PATH |
| 262 | `structure.compute_ramachandran` | Return the backbone angles as two lists that stay in step | external_engine | permissive in/out | both | requires-engine | requires local engine(s): dssp, mkdssp | install dssp, mkdssp and put it on PATH |
| 263 | `structure.compute_sasa` | Total solvent-accessible surface in Å², or 0.0 when it cannot be computed | external_engine | permissive in/out | both | requires-engine | requires local engine(s): dssp, mkdssp | install dssp, mkdssp and put it on PATH |
| 264 | `structure.find_binding_sites` | Residues with an atom within ``radius`` of any atom of ``ligand_residue`` | external_engine | permissive in/out | both | requires-engine | requires local engine(s): dssp, mkdssp | install dssp, mkdssp and put it on PATH |
| 265 | `structure.load_pdb` | Public entry point of biosuite.core.structure. | file_input | permissive in/out | both | requires-engine | requires local engine(s): dssp, mkdssp | install dssp, mkdssp and put it on PATH |
| 266 | `structure.full_analysis` | Public entry point of biosuite.core.structure. | file_input | permissive in/out | both | requires-engine | requires local engine(s): dssp, mkdssp | install dssp, mkdssp and put it on PATH |
| 267 | `structure.format_structure_report` | Public entry point of biosuite.core.structure. | external_engine | permissive in/out | both | requires-engine | requires local engine(s): dssp, mkdssp | install dssp, mkdssp and put it on PATH |
| 268 | `structure_prediction.check_prediction_tools` | Public entry point of biosuite.core.structure_prediction. | read_only | typed in/out | both | ready |  | - |
| 269 | `structure_prediction.predict_structure` | Predict a structure, AlphaFold DB first when a UniProt ID is given | file_output | permissive in/out | both | ready |  | - |
| 270 | `structure_prediction.format_prediction_report` | Public entry point of biosuite.core.structure_prediction. | read_only | permissive in/out | both | ready |  | - |
| 271 | `survival.kaplan_meier` | Compute Kaplan-Meier survival estimate | read_only | permissive in/out | sync | ready |  | - |
| 272 | `survival.log_rank_test` | Perform log-rank test comparing two survival curves | read_only | permissive in/out | sync | ready |  | - |
| 273 | `survival.cox_ph_summary` | Median-split approximation of a one-covariate survival comparison | read_only | permissive in/out | sync | ready |  | - |
| 274 | `survival.format_km_result` | Public entry point of biosuite.core.survival. | read_only | permissive in/out | sync | ready |  | - |
| 275 | `trimming.check_trimming_tools` | Detect cutadapt availability | read_only | typed in/out | both | ready |  | - |
| 276 | `trimming.trim_fastq` | Single-end trim, cutadapt first and the built-in 3' trimmer as fallback | file_output | typed in/out | both | ready |  | - |
| 277 | `trimming.trim_pair_end` | Paired-end trim keeping mate synchronization intact | file_output | typed in/out | both | ready |  | - |
| 278 | `trimming.analyze_fastq_quality` | Pooled quality statistics over at most ``max_reads`` records | file_input | typed in/out | both | ready |  | - |
| 279 | `trimming.format_trim_report` | Format TrimReport with before/after retention statistics | read_only | typed in/out | both | ready |  | - |
| 280 | `utils.run_in_background` | Run a function in a background thread with an optional callback | read_only | permissive in/out | unsupported | blocked | requires a live in-process object that JSON cannot carry; no JSON form: args (*args) | use the paired data/text capability; a live object has no JSON call |
| 281 | `utils.run_with_progress` | Run a function with progress updates | read_only | permissive in/out | unsupported | blocked | requires a live in-process object that JSON cannot carry; no JSON form: args (*args) | use the paired data/text capability; a live object has no JSON call |
| 282 | `utils.get_app_dir` | Get the application directory, works with PyInstaller | read_only | typed in/out | sync | ready |  | - |
| 283 | `utils.center_window` | Center a Tk window on the primary display with margins | read_only | permissive in/out | sync | ready |  | - |
| 284 | `utils.user_config_dir` | Directory holding per-user BioSuite state | read_only | typed in/out | sync | ready |  | - |
| 285 | `utils.get_config_file` | Absolute path of the active config file (re-read on every call) | read_only | typed in/out | sync | ready |  | - |
| 286 | `utils.get_session_file` | Absolute path of the active session file (re-read on every call) | read_only | typed in/out | sync | ready |  | - |
| 287 | `utils.load_config` | Load user config from the user configuration directory | unsafe | typed in/out | unsupported | unsafe | reads user configuration that may hold credentials | do not expose to agents; run the equivalent in-process with explicit operator consent |
| 288 | `utils.save_config` | Persist the given config dict to the user configuration directory | unsafe | typed in/out | unsupported | unsafe | writes the user configuration file outside a bounded sandbox | do not expose to agents; run the equivalent in-process with explicit operator consent |
| 289 | `utils.load_session` | Load last saved session (recent files, last tab) if present | unsafe | typed in/out | unsupported | unsafe | reads persisted user session state | do not expose to agents; run the equivalent in-process with explicit operator consent |
| 290 | `utils.save_session` | Save session state dict to disk for next-launch restore | unsafe | typed in/out | unsupported | unsafe | writes the user session file outside a bounded sandbox | do not expose to agents; run the equivalent in-process with explicit operator consent |
| 291 | `utils.autosave_session` | Best-effort autosave that silently ignores write errors | unsafe | typed in/out | unsupported | unsafe | writes the user session file outside a bounded sandbox | do not expose to agents; run the equivalent in-process with explicit operator consent |
| 292 | `utils.get_api_key` | Get API key for a service (ncbi, uniprot, kegg, alphafold, etc.) | unsafe | typed in/out | unsupported | unsafe | returns a stored credential | do not expose to agents; run the equivalent in-process with explicit operator consent |
| 293 | `utils.set_api_key` | Save API key for a service | unsafe | typed in/out | unsupported | unsafe | stores a credential | do not expose to agents; run the equivalent in-process with explicit operator consent |
| 294 | `utils.prompt_api_key` | Prompt user to enter API key if not already set | unsafe | typed in/out | unsupported | unsafe | interactive credential prompt | do not expose to agents; run the equivalent in-process with explicit operator consent |
| 295 | `utils.set_theme` | Apply a named theme to the running application | unsafe | typed in/out | unsupported | unsafe | mutates process-wide matplotlib settings | do not expose to agents; run the equivalent in-process with explicit operator consent |
| 296 | `utils.safe_float_input` | Prompt for a float with validation and optional persistence key | unsafe | typed in/out | unsupported | unsafe | interactive terminal prompt; would block an unattended agent | do not expose to agents; run the equivalent in-process with explicit operator consent |
| 297 | `utils.safe_int_input` | Prompt for an int with validation and optional persistence key | unsafe | typed in/out | unsupported | unsafe | interactive terminal prompt; would block an unattended agent | do not expose to agents; run the equivalent in-process with explicit operator consent |
| 298 | `utils.safe_list_input` | Prompt once for a comma-separated list and cast every item | unsafe | permissive in/out | unsupported | unsafe | interactive terminal prompt; would block an unattended agent | do not expose to agents; run the equivalent in-process with explicit operator consent |
| 299 | `utils.load_dataframe_safe` | Read CSV/TSV/Excel into a DataFrame without raising | file_input | typed in/out | sync | ready |  | - |
| 300 | `utils.load_dataframe_safe_interactive` | Load dataframe and optionally show summary stats (interactive use only) | file_input | typed in/out | sync | ready |  | - |
| 301 | `utils.maybe_downsample` | Uniformly downsample long series for responsive plotting | read_only | typed in/out | sync | ready |  | - |
| 302 | `utils.apply_glass_ax` | Style an Axes with the dark glass look used across BioSuite plots | read_only | permissive in/out | sync | ready |  | - |
| 303 | `utils.ask_save_plot` | Save the current figure, then close it — in every branch, cancellation | unsafe | typed in/out | unsupported | unsafe | interactive save dialog; writes wherever the user points it | do not expose to agents; run the equivalent in-process with explicit operator consent |
| 304 | `utils.report_boxplot_stats` | Compute boxplot summary stats per group for report panels | read_only | typed in/out | sync | ready |  | - |
| 305 | `utils.report_scatter_stats` | Pearson correlation and its p-value, for the scatter report | read_only | typed in/out | sync | ready |  | - |
| 306 | `utils.report_volcano_stats` | Volcano-plot summary: up/down counts at the given cutoffs | read_only | permissive in/out | sync | ready |  | - |
| 307 | `utils.report_pca_stats` | Explained-variance ratios from a fitted PCA object | read_only | permissive in/out | sync | ready |  | - |
| 308 | `utils.report_manhattan_stats` | Manhattan summary: significant SNPs at *threshold* (a p-value) and the top hit | read_only | typed in/out | sync | ready |  | - |
| 309 | `utils.add_ttest_to_boxplot` | Overlay a significance annotation on a boxplot Axes | read_only | permissive in/out | sync | ready |  | - |
| 310 | `utils.add_regression_eq` | Annotate the regression equation and R² onto a scatter Axes | read_only | permissive in/out | sync | ready |  | - |
| 311 | `utils.has_tool` | Whether an external command-line tool can be run | read_only | typed in/out | sync | ready |  | - |
| 312 | `utils.smart_open` | Open a possibly compressed file transparently — one point of truth for input | file_input | typed in/out | sync | ready |  | - |
| 313 | `utils.read_fasta_simple` | Read a FASTA file into (id, sequence) tuples without Biopython | file_input | typed in/out | sync | ready |  | - |
| 314 | `utils.reverse_complement_dna` | Compute the reverse complement of a DNA sequence | read_only | typed in/out | sync | ready |  | - |
| 315 | `utils.enzyme_cut_type` | Return 'blunt' / '5prime' / '3prime' for *name*, or 'unverified' | read_only | typed in/out | sync | ready |  | - |
| 316 | `utils.secure_temp_path` | Reserve a unique temporary path safely and return it | unsafe | typed in/out | unsupported | unsafe | creates temporary files outside a request-scoped sandbox | do not expose to agents; run the equivalent in-process with explicit operator consent |
| 317 | `utils.wrote_output` | True if `path` is a file that holds at least one byte | file_input | typed in/out | sync | ready |  | - |
| 318 | `utils.count_analysis_modules` | Number of analysis modules this installation ships: ``biosuite.core`` plus | read_only | typed in/out | sync | ready |  | - |
| 319 | `utils.count_test_files` | ``test_*.py`` files under ``./tests``, or 0 outside a source checkout | read_only | typed in/out | sync | ready |  | - |
| 320 | `validators.validate_sequence` | Decorator that validates the DNA/RNA sequence argument of a function | read_only | typed in/out | unsupported | blocked | returns a decorator, not JSON data | use the paired data/text capability; a live object has no JSON call |
| 321 | `validators.validate_file_extension` | Decorator that validates a file path has an allowed extension | read_only | typed in/out | unsupported | blocked | returns a decorator, not JSON data | use the paired data/text capability; a live object has no JSON call |
| 322 | `validators.validate_dataframe_columns` | Decorator that validates a pandas DataFrame argument has required columns | read_only | typed in/out | unsupported | blocked | returns a decorator, not JSON data | use the paired data/text capability; a live object has no JSON call |
| 323 | `validators.validate_range` | Decorator that validates a numeric argument is within a range | read_only | typed in/out | unsupported | blocked | returns a decorator, not JSON data | use the paired data/text capability; a live object has no JSON call |
| 324 | `validators.retry_on_error` | Decorator that retries a function on failure with exponential backoff | read_only | typed in/out | unsupported | blocked | returns a decorator, not JSON data | use the paired data/text capability; a live object has no JSON call |
| 325 | `validators.safe_execute` | Execute a function safely, returning a ``(result, error)`` tuple | unsafe | permissive in/out | unsupported | unsafe | requires a live in-process object that JSON cannot carry; no JSON form: args (*args), func (Callable) | do not expose to agents; run the equivalent in-process with explicit operator consent |
| 326 | `variant_calling.check_variant_tools` | Public entry point of biosuite.core.variant_calling. | external_engine | typed in/out | sync | ready |  | - |
| 327 | `variant_calling.call_variants` | Public entry point of biosuite.core.variant_calling. | file_output | permissive in/out | sync | requires-engine | requires local engine(s): bcftools, freebayes | install bcftools, freebayes and put it on PATH |
| 328 | `variant_calling.filter_variants` | Public entry point of biosuite.core.variant_calling. | external_engine | permissive in/out | sync | requires-engine | requires local engine(s): bcftools, freebayes | install bcftools, freebayes and put it on PATH |
| 329 | `variant_calling.variant_summary` | Public entry point of biosuite.core.variant_calling. | external_engine | permissive in/out | sync | requires-engine | requires local engine(s): bcftools, freebayes | install bcftools, freebayes and put it on PATH |
| 330 | `variant_calling.detect_structural_variants` | Detect structural variants from coverage depth analysis | external_engine | permissive in/out | sync | requires-engine | requires local engine(s): bcftools, freebayes | install bcftools, freebayes and put it on PATH |
| 331 | `variant_calling.detect_cnv` | Detect copy number variations from coverage data | external_engine | permissive in/out | sync | requires-engine | requires local engine(s): bcftools, freebayes | install bcftools, freebayes and put it on PATH |
| 332 | `variant_calling.format_sv_report` | Format structural variant results | external_engine | permissive in/out | sync | requires-engine | requires local engine(s): bcftools, freebayes | install bcftools, freebayes and put it on PATH |
| 333 | `variant_calling.format_cnv_report` | Format CNV results | external_engine | permissive in/out | sync | requires-engine | requires local engine(s): bcftools, freebayes | install bcftools, freebayes and put it on PATH |
| 334 | `workflow/batch.batch_run` | Quick batch run — apply func to each sample_id | read_only | permissive in/out | unsupported | blocked | requires a live in-process object that JSON cannot carry; no JSON form: args (*args) | use the paired data/text capability; a live object has no JSON call |
| 335 | `workflow/batch.format_batch_report` | Format batch results as text report | read_only | permissive in/out | sync | ready |  | - |
| 336 | `workflow/pipeline.build_pipeline_from_steps` | Build a pipeline from a list of step config dicts | read_only | permissive in/out | sync | ready |  | - |
| 337 | `workflow/pipeline.run_quick_pipeline` | Run a simple pipeline and return the final result | read_only | permissive in/out | sync | ready |  | - |
| 338 | `workflow/pipeline.format_pipeline_report` | Format a pipeline run as a text report | read_only | permissive in/out | sync | ready |  | - |
| 339 | `workflow/report.create_report` | Public entry point of biosuite.core.workflow/report. | read_only | typed in/out | sync | ready |  | - |
| 340 | `workflow/report.generate_pipeline_report` | Generate an HTML report from a pipeline run | file_output | permissive in/out | sync | ready |  | - |
| 341 | `workflow/report.generate_batch_report` | Generate an HTML report from batch processing results | file_output | permissive in/out | sync | ready |  | - |

Totals: 341 rows; ready 232, requires-engine 62, network-required 12, unsafe 27, blocked 8.
