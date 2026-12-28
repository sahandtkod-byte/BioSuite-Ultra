"""
Single-cell RNA-seq analysis using scanpy.

Provides a complete scRNA-seq pipeline: QC, normalization, dimensionality
reduction, clustering, marker detection, and visualization.
Requires: scanpy, anndata (pip installable).
"""
import os
from dataclasses import dataclass, field

import numpy as np

try:
    import anndata as ad  # noqa: F401 — availability probe (see HAS_ANNDATA)
    HAS_ANNDATA = True
except ImportError:
    HAS_ANNDATA = False

try:
    import scanpy as sc
    HAS_SCANPY = True
except ImportError:
    HAS_SCANPY = False


@dataclass
class SingleCellReport:
    num_cells: int = 0
    num_genes: int = 0
    num_clusters: int = 0
    cluster_counts: dict = field(default_factory=dict)
    top_markers: list = field(default_factory=list)
    qc_stats: dict = field(default_factory=dict)
    message: str = ""


def check_single_cell_tools():
    """Report each engine by what actually imported.

    ``anndata`` used to be reported as ``HAS_SCANPY``: with anndata installed and
    scanpy missing, the probe said neither was available.
    """
    return {'scanpy': HAS_SCANPY, 'anndata': HAS_ANNDATA}


def load_count_matrix(filepath, file_format='auto'):
    """Read a count matrix into an AnnData object.

    Args:
        filepath: path to a ``.h5ad``, ``.h5`` (10x HDF5), ``.csv``, ``.tsv``
            or ``.txt`` file, or a 10x export directory (matrix.mtx with genes
            and barcodes).
        file_format: ``'auto'`` infers the format from the path; ``'h5ad'``
            forces the AnnData reader.

    Returns:
        tuple: ``(adata, None)`` on success, or ``(None, message)`` when scanpy
        is not installed or the input cannot be read.
    """
    if not HAS_SCANPY:
        return None, "scanpy not installed. Run: pip install scanpy anndata"

    try:
        if file_format == 'h5ad' or filepath.endswith('.h5ad'):
            adata = sc.read_h5ad(filepath)
        elif filepath.endswith('.h5'):
            adata = sc.read_10x_h5(filepath)
        elif filepath.endswith('.csv'):
            adata = sc.read_csv(filepath).T
        elif filepath.endswith('.tsv') or filepath.endswith('.txt'):
            adata = sc.read_csv(filepath, sep='\t').T
        elif os.path.isdir(filepath):
            # 10x export = DIRECTORY with matrix.mtx + genes.tsv + barcodes.tsv.
            # Passing a plain file here used to misroute to read_10x_mtx.
            adata = sc.read_10x_mtx(filepath)
        else:
            return None, ("Unrecognized input: expected .h5ad/.h5/.csv/.tsv/.txt file "
                          "or a 10x directory")
        return adata, None
    except Exception as e:
        return None, str(e)


def qc_filter(adata, min_genes=200, min_cells=3, max_pct_mito=20):
    """Filter cells and genes by quality thresholds.

    Args:
        adata: AnnData object with cells as observations.
        min_genes: minimum genes per cell for a cell to be kept.
        min_cells: minimum cells expressing a gene for the gene to be kept.
        max_pct_mito: maximum mitochondrial read percentage per cell.

    Returns:
        tuple: ``(adata, message)``; the message records how many cells were
        kept and how many high-mitochondrial cells were removed.
    """
    if not HAS_SCANPY:
        return adata, "scanpy not installed"

    adata.var_names_make_unique()
    sc.pp.filter_cells(adata, min_genes=min_genes)
    sc.pp.filter_genes(adata, min_cells=min_cells)

    adata.var['mt'] = adata.var_names.str.startswith('MT-') | adata.var_names.str.startswith('mt-')
    sc.pp.calculate_qc_metrics(adata, qc_vars=['mt'], percent_top=None, log1p=False, inplace=True)

    before = adata.n_obs
    adata = adata[adata.obs.pct_counts_mt < max_pct_mito, :].copy()
    after = adata.n_obs

    return adata, f"QC: {before} → {after} cells (filtered {before - after} high-MT cells)"


def normalize_and_log(adata):
    """Library-size normalise to 10,000 counts per cell and apply ``log1p``.

    Args:
        adata: AnnData object with raw counts.

    Returns:
        AnnData: the same object, normalised and log-transformed in place.
    """
    if not HAS_SCANPY:
        return adata
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    return adata


def find_highly_variable_genes(adata, n_top_genes=2000):
    """Select highly variable genes and subset the matrix to them.

    Args:
        adata: AnnData object (normalised and log-transformed).
        n_top_genes: number of highly variable genes to keep.

    Returns:
        tuple: ``(adata, hvg_names)`` where ``adata`` is subset to the selected
        genes and ``hvg_names`` lists their names.
    """
    if not HAS_SCANPY:
        return adata, []
    sc.pp.highly_variable_genes(adata, n_top_genes=n_top_genes, flavor='seurat')
    hvg = adata.var_names[adata.var.highly_variable].tolist()
    adata = adata[:, adata.var.highly_variable].copy()
    return adata, hvg


def scale_and_pca(adata, n_pcs=50):
    """Scale and reduce to ``n_pcs`` principal components.

    arpack cannot return more components than the smaller matrix dimension, so the
    request is capped by the gene count *and* the cell count; capping by genes
    alone crashed on a well-measured panel of few cells.

    Args:
        adata: AnnData object with highly variable genes.
        n_pcs: requested number of principal components.

    Returns:
        AnnData: the same object with ``X_pca`` in ``obsm``.

    Raises:
        ValueError: if the object has fewer than two cells or two genes.
    """
    if not HAS_SCANPY:
        return adata
    if adata.n_obs < 2 or adata.n_vars < 2:
        raise ValueError(
            f"PCA needs at least two cells and two genes, got {adata.n_obs} cells "
            f"and {adata.n_vars} genes.")
    sc.pp.scale(adata, max_value=10)
    n_comps = min(n_pcs, adata.n_vars - 1, adata.n_obs - 1)
    sc.tl.pca(adata, svd_solver='arpack', n_comps=n_comps)
    return adata


def compute_neighbors(adata, n_pcs=30):
    """Build the k-nearest-neighbour graph on the PCA embedding.

    Args:
        adata: AnnData object with ``X_pca`` computed.
        n_pcs: number of principal components to use (capped by the embedding width).

    Returns:
        AnnData: the same object with the neighbour graph stored in ``obsp``.
    """
    if not HAS_SCANPY:
        return adata
    sc.pp.neighbors(adata, n_neighbors=15, n_pcs=min(n_pcs, adata.obsm['X_pca'].shape[1]))
    return adata


def run_umap(adata):
    """Compute a UMAP embedding from the neighbour graph.

    Args:
        adata: AnnData object with neighbours computed.

    Returns:
        AnnData: the same object with ``X_umap`` in ``obsm``.
    """
    if not HAS_SCANPY:
        return adata
    sc.tl.umap(adata)
    return adata


def cluster_leiden(adata, resolution=0.5):
    """Cluster cells with the Leiden algorithm.

    Args:
        adata: AnnData object with neighbours computed.
        resolution: clustering resolution; higher values give more clusters.

    Returns:
        tuple: ``(adata, n_clusters)`` with labels in ``obs['leiden']``.
    """
    if not HAS_SCANPY:
        return adata, 0
    sc.tl.leiden(adata, resolution=resolution)
    n_clusters = adata.obs['leiden'].nunique()
    return adata, n_clusters


def cluster_louvain(adata, resolution=0.5):
    """Cluster cells with the Louvain algorithm.

    Args:
        adata: AnnData object with neighbours computed.
        resolution: clustering resolution; higher values give more clusters.

    Returns:
        tuple: ``(adata, n_clusters)`` with labels in ``obs['louvain']``.
    """
    if not HAS_SCANPY:
        return adata, 0
    sc.tl.louvain(adata, resolution=resolution)
    n_clusters = adata.obs['louvain'].nunique()
    return adata, n_clusters


def find_marker_genes(adata, groupby='leiden', n_genes=10):
    """Rank marker genes for every cluster (Wilcoxon test).

    Args:
        adata: AnnData object with cluster labels and an expression matrix.
        groupby: ``obs`` column holding the cluster labels.
        n_genes: number of top marker genes to keep per cluster.

    Returns:
        dict: cluster label mapped to its top ``n_genes`` gene names (empty when
        scanpy is not installed).
    """
    if not HAS_SCANPY:
        return {}
    sc.tl.rank_genes_groups(adata, groupby=groupby, method='wilcoxon')
    markers = {}
    for cluster in adata.obs[groupby].unique():
        genes = sc.get.rank_genes_groups_df(adata, group=str(cluster))
        markers[cluster] = genes.head(n_genes)['names'].tolist()
    return markers


def compute_pseudotime(adata, n_nodes=10):
    """Diffusion maps and diffusion pseudotime.

    scanpy's ``dpt()`` reads ``adata.uns['iroot']`` and raises KeyError when it is
    absent, so this used to fail on any object the caller had not rooted by hand.
    When no root was set, the cell furthest along PC1 is used — the convention the
    scanpy tutorial applies — and an existing ``iroot`` is never overwritten.

    Args:
        adata: AnnData object with neighbours computed.
        n_nodes: number of diffusion components to use.

    Returns:
        AnnData: the same object with diffusion pseudotime in
        ``obs['dpt_pseudotime']``.
    """
    if not HAS_SCANPY:
        return adata
    sc.tl.diffmap(adata)
    if 'iroot' not in adata.uns:
        pca = adata.obsm.get('X_pca')
        adata.uns['iroot'] = int(np.argmax(pca[:, 0])) if pca is not None and pca.size else 0
    sc.tl.dpt(adata, n_dcs=n_nodes)
    return adata


def run_full_pipeline(adata, min_genes=200, max_pct_mito=20,
                      n_top_genes=2000, resolution=0.5):
    """Run QC, normalisation, PCA, UMAP, clustering and markers in order.

    Args:
        adata: AnnData object with raw counts.
        min_genes: minimum genes per cell for the QC filter.
        max_pct_mito: maximum mitochondrial read percentage per cell.
        n_top_genes: number of highly variable genes to keep.
        resolution: Leiden clustering resolution.

    Returns:
        tuple: ``(adata, report)`` where ``report`` is a :class:`SingleCellReport`
        with cell, gene, cluster and marker counts.
    """
    if not HAS_SCANPY:
        return adata, SingleCellReport(message="scanpy not installed")

    log_messages = []

    adata, msg = qc_filter(adata, min_genes=min_genes, max_pct_mito=max_pct_mito)
    log_messages.append(msg)

    adata = normalize_and_log(adata)
    log_messages.append("Normalized and log-transformed")

    adata, hvg = find_highly_variable_genes(adata, n_top_genes=n_top_genes)
    log_messages.append(f"Found {len(hvg)} highly variable genes")

    adata = scale_and_pca(adata)
    log_messages.append("PCA computed")

    adata = compute_neighbors(adata)
    log_messages.append("Neighbors computed")

    adata = run_umap(adata)
    log_messages.append("UMAP computed")

    adata, n_clusters = cluster_leiden(adata, resolution=resolution)
    log_messages.append(f"Leiden clustering: {n_clusters} clusters")

    markers = find_marker_genes(adata)
    log_messages.append(f"Marker genes found for {len(markers)} clusters")

    cluster_counts = adata.obs['leiden'].value_counts().to_dict()

    report = SingleCellReport(
        num_cells=adata.n_obs,
        num_genes=adata.n_vars,
        num_clusters=n_clusters,
        cluster_counts=cluster_counts,
        top_markers=markers,
        qc_stats={'hvg_count': len(hvg)},
        message=' | '.join(log_messages)
    )

    return adata, report


def format_sc_report(report):
    """Format a :class:`SingleCellReport` as a readable text report.

    Args:
        report: a :class:`SingleCellReport` instance.

    Returns:
        str: multi-line report with cell, gene and cluster counts, cluster sizes
        and the pipeline log.
    """
    lines = [
        "=== Single-Cell RNA-seq Report ===",
        f"Cells: {report.num_cells}",
        f"Genes: {report.num_genes}",
        f"Clusters: {report.num_clusters}",
    ]
    if report.cluster_counts:
        lines.append("\nCluster sizes:")
        for cl, count in sorted(report.cluster_counts.items(), key=lambda x: int(x[0])):
            lines.append(f"  Cluster {cl}: {count} cells")
    if report.message:
        lines.append(f"\nPipeline: {report.message}")
    return '\n'.join(lines)
