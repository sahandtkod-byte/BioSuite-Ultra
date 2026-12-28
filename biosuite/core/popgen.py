"""
Population genetics analysis.

Pure Python implementations of Hardy-Weinberg, FST, nucleotide diversity,
Tajima's D, PCA, and linkage disequilibrium. All pip-installable dependencies.
"""
import math
from dataclasses import dataclass, field

import numpy as np
from scipy import stats as sp_stats


@dataclass
class PopGenReport:
    num_sites: int = 0
    num_populations: int = 0
    fst: dict = field(default_factory=dict)
    nucleotide_diversity: float = 0.0
    tajima_d: float = 0.0
    hw_test: dict = field(default_factory=dict)
    ld: dict = field(default_factory=dict)
    message: str = ""


def hardy_weinberg_test(genotype_counts):
    """Chi-square test of Hardy-Weinberg equilibrium at a biallelic locus.

    Args:
        genotype_counts: mapping with keys ``'AA'``, ``'Aa'``, ``'aa'`` and
            non-negative integer counts.

    Returns:
        dict: ``chi2``, ``p_value`` (1 degree of freedom), the estimated allele
        frequencies, the expected genotype counts, ``in_hwe`` (p > 0.05) and
        ``chi2_approximation_valid``.

    Raises:
        TypeError: if a count is not a real number.
        ValueError: if a count is negative or the population is empty.

    Note:
        The chi-square approximation requires every expected count to be at
        least 5.  ``chi2_approximation_valid`` reports whether that holds; use
        an exact test when it does not.
    """
    counts = {}
    for key in ('AA', 'Aa', 'aa'):
        value = genotype_counts.get(key, 0)
        if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
            raise TypeError(f"genotype count {key!r} must be a number, got {type(value).__name__}")
        if value != value or value in (float('inf'), float('-inf')):
            raise ValueError(f"genotype count {key!r} must be finite, got {value!r}")
        if value < 0:
            raise ValueError(f"genotype count {key!r} must be non-negative, got {value!r}")
        counts[key] = float(value)

    n_AA, n_Aa, n_aa = counts['AA'], counts['Aa'], counts['aa']
    n = n_AA + n_Aa + n_aa

    if n == 0:
        # Returning chi2=0 / p=1.0 here reported "in Hardy-Weinberg
        # equilibrium" for a population with no individuals.
        raise ValueError("cannot test Hardy-Weinberg equilibrium on an empty "
                         "population: all genotype counts are zero")

    p = (2 * n_AA + n_Aa) / (2 * n)
    q = 1 - p

    exp_AA = p**2 * n
    exp_Aa = 2 * p * q * n
    exp_aa = q**2 * n

    observed = np.array([n_AA, n_Aa, n_aa])
    expected = np.array([exp_AA, exp_Aa, exp_aa])

    nonzero = expected > 0
    chi2 = float(np.sum((observed[nonzero] - expected[nonzero])**2 / expected[nonzero]))
    # Survival function keeps precision for small p; `1 - cdf` underflows to 0.
    p_value = float(sp_stats.chi2.sf(chi2, df=1))
    # Results are returned at full precision and rounded only for display (see
    # format_popgen_report).  Rounding p_value to 6 dp here reported every p
    # below 5e-7 as exactly 0.0 - never a valid p-value for a continuous
    # distribution - which made -log10(p) infinite for Manhattan plots and FDR
    # correction, and silently undid the switch to chi2.sf.
    #
    # log10_p_value stays finite where p_value itself underflows to 0.0.
    # scipy's chi2.logsf also returns -inf above chi2 ~ 1400, so use the exact
    # identity  sf_chi2(x; df=1) = 2 * sf_normal(sqrt(x)).  This is an
    # identity, not an approximation; tests assert it against chi2.logsf
    # wherever chi2.logsf is finite.
    log10_p = ((math.log(2.0) + float(sp_stats.norm.logsf(math.sqrt(chi2))))
               / math.log(10.0)) if chi2 > 0 else 0.0

    return {
        'chi2': chi2,
        'p_value': p_value,
        'log10_p_value': log10_p,
        'allele_freq_p': p,
        'allele_freq_q': q,
        'expected': {'AA': exp_AA, 'Aa': exp_Aa, 'aa': exp_aa},
        'in_hwe': bool(p_value > 0.05),
        'chi2_approximation_valid': bool(np.all(expected >= 5)),
    }


def calculate_fst(population_genotype_matrices):
    """Calculate pairwise FST between populations (Nei's Gst estimator).

    Args:
        population_genotype_matrices: list of numpy arrays (n_samples x n_sites).
            Values: 0=ref/ref, 1=ref/alt, 2=alt/alt.

    Returns:
        Dict mapping (pop_i, pop_j) to FST value.
    """
    n_pops = len(population_genotype_matrices)
    fst_pairs = {}

    for k, gt in enumerate(population_genotype_matrices):
        if gt.shape[0] == 0:
            raise ValueError(
                f"population {k} has no samples. Its allele frequency is NaN, "
                "which used to collapse the pair silently to FST 0.0 — reported "
                "as 'no differentiation' for a population that was never measured.")

    for i in range(n_pops):
        for j in range(i + 1, n_pops):
            gt_i = population_genotype_matrices[i]
            gt_j = population_genotype_matrices[j]

            freqs_i = gt_i.mean(axis=0) / 2
            freqs_j = gt_j.mean(axis=0) / 2

            n_i = gt_i.shape[0]
            n_j = gt_j.shape[0]

            p_bar = (freqs_i * n_i + freqs_j * n_j) / (n_i + n_j)
            var_between = ((freqs_i - p_bar)**2 * n_i + (freqs_j - p_bar)**2 * n_j) / (n_i + n_j)

            het_i = 2 * freqs_i * (1 - freqs_i)
            het_j = 2 * freqs_j * (1 - freqs_j)
            var_within = (het_i * n_i + het_j * n_j) / (n_i + n_j)

            total_var = var_between + var_within / 2
            with np.errstate(divide='ignore', invalid='ignore'):
                fst = np.where(total_var > 0, var_between / total_var, 0)

            avg_fst = float(np.mean(fst))
            fst_pairs[(i, j)] = round(avg_fst, 4)

    return fst_pairs


def nucleotide_diversity(genotype_matrix):
    """Average per-site nucleotide diversity (pi) of one population.

    Args:
        genotype_matrix: numpy array (n_samples x n_sites).
            Values: 0=ref/ref, 1=ref/alt, 2=alt/alt.

    Returns:
        float: the mean of the per-site diversity.  It used to promise "per-site
        and average" while returning only the average, and it answered NaN for a
        matrix with no sites at all — with a numpy "Mean of empty slice" warning.
    """
    if genotype_matrix.shape[1] == 0:
        return 0.0
    n = genotype_matrix.shape[0]
    if n < 2:
        return 0.0

    allele_freqs = genotype_matrix.mean(axis=0) / 2
    per_site_pi = 2 * allele_freqs * (1 - allele_freqs) * n / (n - 1)
    return float(np.mean(per_site_pi))


def tajimas_d(genotype_matrix):
    """Calculate Tajima's D from a diploid genotype matrix.

    Args:
        genotype_matrix: numpy array (n_samples x n_sites), dosage 0/1/2.
            n = 2 * n_samples chromosomes are used in the variance terms.

    Returns:
        Tajima's D statistic (Tajima 1989).

    Note: the previous implementation divided theta_pi by the number of
    chromosome pairs (a ~n^2 / 2 error) and used a variance formula with no
    dependence on the number of segregating sites — D collapsed to a
    near-constant strong negative.  This is the textbook estimator::

        D = (theta_pi - S / a1) / sqrt(e1*S + e2*S*(S-1))
    """
    n_samples = genotype_matrix.shape[0]
    n_sites = genotype_matrix.shape[1]
    n = 2 * n_samples  # chromosome count for diploid dosages

    if n < 4 or n_sites < 2:
        return 0.0

    gm = genotype_matrix.astype(float)

    # Segregating sites and theta_pi (sum of per-site mean pairwise
    # chromosome differences, computed exactly from dosages).
    seg = (gm.max(axis=0) != gm.min(axis=0))
    S = int(seg.sum())
    if S == 0:
        return 0.0

    # Per-site: mean |d_i - d_j| over chromosome pairs with diploid dosages
    # equals 2*c_alt*c_ref / (n*(n-1)) where c_alt = sum of dosages.
    c_alt_all = gm.sum(axis=0)
    c_alt = c_alt_all[seg]
    c_ref = n - c_alt
    k_site = 2 * c_alt * c_ref / (n * (n - 1))
    theta_pi = float(k_site.sum())

    a1 = sum(1.0 / i for i in range(1, n))
    a2 = sum(1.0 / i**2 for i in range(1, n))
    b1 = (n + 1) / (3 * (n - 1))
    b2 = 2 * (n**2 + n + 3) / (9 * n * (n - 1))
    c1 = b1 - 1.0 / a1
    c2 = b2 - (n + 2) / (a1 * n) + a2 / a1**2
    e1 = c1 / a1
    e2 = c2 / (a1**2 + a2)

    var_d = e1 * S + e2 * S * (S - 1)
    # var_d is strictly positive for every reachable input: over n = 4..7998 and
    # every S >= 1 both e1 and e2 stay positive (measured), and S == 0 and n < 4
    # returned above — so no guard against a non-positive variance is needed here.
    d = (theta_pi - S / a1) / np.sqrt(var_d)
    return round(float(d), 4)


def linkage_disequilibrium(genotype_matrix, max_pairs=1000):
    """Calculate pairwise LD (r-squared) between sites.

    Args:
        genotype_matrix: numpy array (n_samples x n_sites).
        max_pairs: maximum number of site pairs to compute; at least 1.  Sites
            are strided and only the nearest 20 of each are paired, so on a wide
            matrix this is a sample of the pairs, not all of them.
    Returns:
        Dict of (site_i, site_j) -> r2.
    Raises:
        ValueError: If ``max_pairs`` is below 1.  Zero divided the stride
            computation and a negative value made ``sqrt`` return NaN, which
            ``int()`` then refused.
    """
    if not isinstance(max_pairs, (int, np.integer)) or max_pairs < 1:
        raise ValueError(f"max_pairs must be an integer >= 1, got {max_pairs!r}.")

    n_sites = genotype_matrix.shape[1]
    ld = {}

    pairs = []
    step = max(1, n_sites // int(np.sqrt(max_pairs)))
    for i in range(0, n_sites, step):
        for j in range(i + 1, min(i + 20, n_sites)):
            pairs.append((i, j))
    pairs = pairs[:max_pairs]

    for i, j in pairs:
        a = genotype_matrix[:, i]
        b = genotype_matrix[:, j]
        if np.std(a) == 0 or np.std(b) == 0:
            continue
        r = np.corrcoef(a, b)[0, 1]
        ld[(i, j)] = round(r**2, 4)

    return ld


def pca_genotypes(genotype_matrix, n_components=2):
    """PCA of genotype data.

    Args:
        genotype_matrix: numpy array (n_samples x n_sites).
        n_components: number of principal components.

    Returns:
        Transformed coordinates (n_samples x n_components).
    """
    try:
        from sklearn.decomposition import PCA
    except ImportError as exc:
        raise ImportError(
            "scikit-learn is required for PCA. "
            "Install with: pip install scikit-learn"
        ) from exc
    centered = genotype_matrix - genotype_matrix.mean(axis=0)
    pca = PCA(n_components=n_components)
    coords = pca.fit_transform(centered)
    return coords, pca.explained_variance_ratio_


def full_analysis(genotype_matrix, population_labels=None):
    """Run complete population genetics analysis.

    Args:
        genotype_matrix: numpy array (n_samples x n_sites).
        population_labels: optional list of population IDs per sample.

    Returns:
        PopGenReport with all statistics.
    """
    report = PopGenReport(
        num_sites=genotype_matrix.shape[1],
        num_populations=len(np.unique(population_labels)) if population_labels is not None else 1
    )

    report.nucleotide_diversity = nucleotide_diversity(genotype_matrix)
    report.tajima_d = tajimas_d(genotype_matrix)

    # HWE for first site
    if genotype_matrix.shape[1] == 0:
        # There is no site to genotype: the per-site block used to die with
        # "IndexError: index 0 is out of bounds for axis 1 with size 0".
        report.message = ("No sites in the genotype matrix, so no per-site "
                          "statistic was computed.")
        return report

    genotypes = genotype_matrix[:, 0]
    report.hw_test = hardy_weinberg_test({
        'AA': int((genotypes == 0).sum()),
        'Aa': int((genotypes == 1).sum()),
        'aa': int((genotypes == 2).sum())
    })

    # LD
    report.ld = linkage_disequilibrium(genotype_matrix, max_pairs=100)

    # The caller handed over population labels, so the statistic that needs them
    # has to be computed — `fst` was a field nothing ever filled, and
    # `num_populations` was the only trace the labels left in the report.
    if population_labels is not None:
        labels = np.asarray(population_labels)
        groups = [genotype_matrix[labels == name] for name in np.unique(labels)]
        report.fst = calculate_fst(groups)

    return report


def format_popgen_report(report):
    lines = [
        "=== Population Genetics Report ===",
        f"Sites: {report.num_sites}",
        f"Populations: {report.num_populations}",
        f"Nucleotide diversity (pi): {report.nucleotide_diversity:.6f}",
        f"Tajima's D: {report.tajima_d:.4f}",
    ]
    if report.hw_test:
        _p = report.hw_test.get('p_value', 1)
        # Format, do not round the stored value: a tiny p must not display as 0.
        _p_txt = f"{_p:.4f}" if _p >= 1e-4 else f"{_p:.3e}"
        lines.append(f"HWE (site 0): chi2={report.hw_test.get('chi2', 0):.2f}, p={_p_txt}")
        lines.append(f"  In HWE: {'Yes' if report.hw_test.get('in_hwe') else 'No'}")
    if report.ld:
        avg_ld = np.mean(list(report.ld.values()))
        lines.append(f"Avg LD (r2): {avg_ld:.4f} across {len(report.ld)} pairs")
    if report.fst:
        avg_fst = float(np.mean(list(report.fst.values())))
        lines.append(f"FST (Nei's Gst): {avg_fst:.4f} across {len(report.fst)} pairs")
    if report.message:
        lines.append(f"Note: {report.message}")
    return '\n'.join(lines)
