"""
Pairwise sequence alignment algorithms.

Implements Needleman-Wunsch (global alignment) and Smith-Waterman (local
alignment) using vectorized numpy operations for the DP fill step.  Scores
are kept in two rolling rows and the traceback direction in a one-byte
matrix, so memory is one byte per cell instead of two full int64 matrices.
The traceback remains sequential (inherently so).

References:
    - Needleman & Wunsch (1970) J. Mol. Biol. 48(3):443-453
    - Smith & Waterman (1981) J. Mol. Biol. 147(1):195-197
"""
import numpy as np


def _match_array(
    s1: str, s2: str, match: int, mismatch: int
) -> np.ndarray:
    """Precompute match/mismatch score matrix for all character pairs.

    Creates an (len(s1) x len(s2)) matrix where entry [i,j] is `match`
    if s1[i] == s2[j], otherwise `mismatch`. Uses numpy broadcasting
    for ~10-50x speedup over Python loops for sequences >100bp.

    Args:
        s1: First sequence string.
        s2: Second sequence string.
        match: Score awarded for matching characters.
        mismatch: Score penalty for mismatched characters.

    Returns:
        numpy int32 array of shape (len(s1), len(s2)).
    """
    # Use frombuffer for faster conversion than list()
    s1_arr = np.frombuffer(s1.encode(), dtype='S1').reshape(-1, 1)
    s2_arr = np.frombuffer(s2.encode(), dtype='S1').reshape(1, -1)
    eq = s1_arr == s2_arr
    return np.where(eq, match, mismatch)


def _require_single_byte(seq: str, which: str) -> None:
    """Reject a sequence whose characters are not one byte each.

    The vectorised fill compares the two sequences as S1 byte arrays, so a
    multi-byte character — a stray accented letter, a full-width character from a
    label pasted into a FASTA line — makes the byte matrix longer than the
    ``len()``-based DP grid, and numpy then fails with an opaque
    "operands could not be broadcast together with shapes (4,) (5,)".
    """
    if len(seq.encode('utf-8')) != len(seq):
        offset = next(i for i, ch in enumerate(seq) if len(ch.encode('utf-8')) != 1)
        raise ValueError(
            f"{which} must hold single-byte residue codes, but character "
            f"{seq[offset]!r} at position {offset} is not one. Remove it or "
            "replace it with '-' for an unknown position.")


#: Traceback step codes stored one byte per DP cell.
_DIAG, _UP, _LEFT, _STOP = 0, 1, 2, 3


def needleman_wunsch(
    seq1: str,
    seq2: str,
    match: int = 1,
    mismatch: int = -1,
    gap: int = -2
) -> tuple[str, str, int]:
    """Global pairwise alignment using Needleman-Wunsch algorithm.

    Finds the optimal alignment that spans the entire length of both
    sequences, inserting gaps as needed. Useful for comparing sequences
    of similar length and high similarity (e.g., orthologous genes).

    The scores are filled with vectorized numpy row operations over two
    rolling rows, and each cell's traceback direction is stored in a one-byte
    matrix.  Memory is one byte per cell plus O(len(seq2)) working rows: a
    15 kb x 15 kb pair needs about 225 MiB instead of the ~3.4 GiB the two
    full int64 matrices took.

    Args:
        seq1: First nucleotide or protein sequence.
        seq2: Second nucleotide or protein sequence.
        match: Score for matching characters (default: 1).
        mismatch: Score for mismatched characters (default: -1).
        gap: Gap penalty per position (default: -2).

    Returns:
        Tuple of (aligned_seq1, aligned_seq2, alignment_score).
        Gaps are represented as '-' characters.
    Raises:
        ValueError: If either sequence carries a character wider than one byte.
    """
    _require_single_byte(seq1, "seq1")
    _require_single_byte(seq2, "seq2")
    n, m = len(seq1), len(seq2)
    # The border of the grid is gap-only: row 0 walks left, column 0 walks up.
    trace = np.full((n + 1, m + 1), _LEFT, dtype=np.uint8)
    if n:
        trace[1:, 0] = _UP
    seq1_bytes = np.frombuffer(seq1.encode("utf-8"), dtype=np.uint8)
    seq2_bytes = np.frombuffer(seq2.encode("utf-8"), dtype=np.uint8)
    cols = np.arange(m + 1, dtype=np.int64) * gap
    prev = cols.copy()
    row = np.empty(m + 1, dtype=np.int64)
    for i in range(1, n + 1):
        # Candidates that depend only on the *previous* row.
        diag = prev[:m] + np.where(seq2_bytes == seq1_bytes[i - 1], match, mismatch)
        up = prev[1:] + gap
        best = np.empty(m + 1, dtype=np.int64)
        best[0] = prev[0] + gap
        best[1:] = np.maximum(diag, up)
        # The horizontal predecessor dp[i, j-1] + gap is an *intra-row*
        # dependency and cannot be read from the previous row.  For a linear
        # gap penalty the closed form of the recurrence
        #     dp[i, j] = max(best[j], dp[i, j-1] + gap)
        # is the max-plus prefix scan
        #     dp[i, j] = j*gap + max_{k<=j} (best[k] - k*gap),
        # which numpy evaluates exactly with a cumulative maximum.
        np.add(cols, np.maximum.accumulate(best - cols), out=row)
        if m:
            # Same priority the scalar traceback always used: diagonal first,
            # then up, then left.
            is_diag = row[1:] == diag
            is_up = ~is_diag & (row[1:] == up)
            trace[i, 1:] = np.where(is_diag, _DIAG, np.where(is_up, _UP, _LEFT))
        trace[i, 0] = _UP
        prev, row = row, prev
    score = int(prev[m])
    # Traceback
    align1, align2 = [], []
    i, j = n, m
    while i > 0 or j > 0:
        step = trace[i, j]
        if step == _DIAG:
            align1.append(seq1[i - 1])
            align2.append(seq2[j - 1])
            i -= 1; j -= 1
        elif step == _UP:
            align1.append(seq1[i - 1])
            align2.append('-')
            i -= 1
        else:
            align1.append('-')
            align2.append(seq2[j - 1])
            j -= 1
    return ''.join(reversed(align1)), ''.join(reversed(align2)), score


def smith_waterman(
    seq1: str,
    seq2: str,
    match: int = 1,
    mismatch: int = -1,
    gap: int = -2
) -> tuple[str, str, int]:
    """Local pairwise alignment using Smith-Waterman algorithm.

    Finds the highest-scoring region of similarity between two sequences,
    allowing the alignment to start and end at any position. Ideal for
    finding conserved domains or motifs within longer sequences.

    Unlike Needleman-Wunsch, cells in the DP matrix can be reset to 0,
    preventing negative scores from propagating.  Like the global aligner it
    keeps only two rolling score rows plus a one-byte traceback matrix.

    Args:
        seq1: First nucleotide or protein sequence.
        seq2: Second nucleotide or protein sequence.
        match: Score for matching characters (default: 1).
        mismatch: Score for mismatched characters (default: -1).
        gap: Gap penalty per position (default: -2).

    Returns:
        Tuple of (aligned_seq1, aligned_seq2, alignment_score).
        The aligned sequences contain only the local region with positive score.
    Raises:
        ValueError: If either sequence carries a character wider than one byte.
    """
    _require_single_byte(seq1, "seq1")
    _require_single_byte(seq2, "seq2")
    n, m = len(seq1), len(seq2)
    # 0 is also _DIAG, which is harmless: zero cells are stored as _STOP and
    # cells on row/column 0 are never read by the traceback.
    trace = np.zeros((n + 1, m + 1), dtype=np.uint8)
    seq1_bytes = np.frombuffer(seq1.encode("utf-8"), dtype=np.uint8)
    seq2_bytes = np.frombuffer(seq2.encode("utf-8"), dtype=np.uint8)
    cols = np.arange(m + 1, dtype=np.int64) * gap
    prev = np.zeros(m + 1, dtype=np.int64)
    row = np.empty(m + 1, dtype=np.int64)
    max_score = 0
    max_pos = (0, 0)
    for i in range(1, n + 1):
        diag = prev[:m] + np.where(seq2_bytes == seq1_bytes[i - 1], match, mismatch)
        up = prev[1:] + gap
        best = np.zeros(m + 1, dtype=np.int64)
        best[1:] = np.maximum(0, np.maximum(diag, up))
        # Same max-plus prefix scan as in needleman_wunsch; the local
        # zero-floor is preserved because every ``best`` entry is >= 0 and
        # the k == j term of the scan is ``best[j]``.
        np.add(cols, np.maximum.accumulate(best - cols), out=row)
        row_max = int(np.max(row[1:])) if m else 0
        if m:
            is_diag = row[1:] == diag
            is_up = ~is_diag & (row[1:] == up)
            step = np.where(is_diag, _DIAG, np.where(is_up, _UP, _LEFT))
            trace[i, 1:] = np.where(row[1:] > 0, step, _STOP)
        if row_max > max_score:
            max_score = row_max
            max_pos = (i, int(np.argmax(row[1:])) + 1)
        prev, row = row, prev
    # Traceback from highest-scoring cell; zero cells stop the walk.
    align1, align2 = [], []
    i, j = max_pos
    while i > 0 and j > 0:
        step = trace[i, j]
        if step == _STOP:
            break
        if step == _DIAG:
            align1.append(seq1[i - 1])
            align2.append(seq2[j - 1])
            i -= 1; j -= 1
        elif step == _UP:
            align1.append(seq1[i - 1])
            align2.append('-')
            i -= 1
        else:
            align1.append('-')
            align2.append(seq2[j - 1])
            j -= 1
    return ''.join(reversed(align1)), ''.join(reversed(align2)), max_score


def multiple_alignment(
    sequences: list,
    match: int = 1,
    mismatch: int = -1,
    gap: int = -2
) -> list:
    """Progressive multiple sequence alignment.

    Implements a Clustal-like progressive alignment strategy:
    1. Compute all pairwise distances using the Needleman-Wunsch score.
    2. Build a UPGMA guide tree from the distance matrix.
    3. Walk the tree bottom-up, merging sub-alignments at each node.

    This is a pure-Python/numpy implementation — no external tools
    required.

    Args:
        sequences: List of unaligned sequence strings (>=2).
        match: Match score for pairwise step (default: 1).
        mismatch: Mismatch penalty for pairwise step (default: -1).
        gap: Gap penalty for pairwise step (default: -2).

    Returns:
        List of aligned sequence strings (same length, gaps = '-').
        Returns the input list unchanged if fewer than 2 sequences.

    Raises:
        ValueError: If fewer than 2 sequences are provided.
    """
    if len(sequences) < 2:
        raise ValueError("Need at least 2 sequences for multiple alignment.")

    n = len(sequences)

    # ── Step 1: Pairwise distance matrix ──────────────────────────────────
    dist = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            _, _, score = needleman_wunsch(
                sequences[i], sequences[j],
                match=match, mismatch=mismatch, gap=gap
            )
            # Convert score to distance: 1 - (score / max_possible)
            max_len = max(len(sequences[i]), len(sequences[j]))
            max_score = max_len * match
            d = 1.0 - (score / max_score) if max_score > 0 else 0.0
            d = max(0.0, d)
            dist[i][j] = d
            dist[j][i] = d

    # ── Step 2: UPGMA guide tree ──────────────────────────────────────────
    tree = _upgma_tree(dist, n)

    # ── Step 3: Progressive alignment ──────────────────────────────────────
    # Each leaf is a single-sequence alignment (list of one string)
    aligned = {i: [sequences[i]] for i in range(n)}

    next_id = n  # UPGMA uses IDs n, n+1, n+2, ... for internal nodes
    for left, right, _ in tree:
        left_seqs = aligned.pop(left)
        right_seqs = aligned.pop(right)
        merged = _merge_alignments(
            left_seqs, right_seqs,
            match=match, mismatch=mismatch, gap=gap
        )
        aligned[next_id] = merged
        next_id += 1

    # The last remaining key holds the full alignment
    result_id = list(aligned.keys())[0]
    return aligned[result_id]


def _upgma_tree(dist, n):
    """Build a UPGMA guide tree from a pairwise distance matrix.

    Args:
        dist: Symmetric (n x n) numpy distance matrix.
        n: Number of taxa.

    Returns:
        List of (left_cluster, right_cluster, merge_distance) tuples
        representing the merge order (bottom-up).
    """
    clusters = {i: [i] for i in range(n)}
    merge_order = []
    dmat = dist.copy()
    active = list(range(n))

    while len(active) > 1:
        # Find the closest pair
        min_d = float('inf')
        min_i, min_j = -1, -1
        for idx_a in range(len(active)):
            for idx_b in range(idx_a + 1, len(active)):
                i, j = active[idx_a], active[idx_b]
                if dmat[i][j] < min_d:
                    min_d = dmat[i][j]
                    min_i, min_j = idx_a, idx_b

        ci, cj = active[min_i], active[min_j]
        merge_order.append((ci, cj, min_d))

        # Create new cluster
        new_id = max(clusters.keys()) + 1
        new_cluster = clusters[ci] + clusters[cj]
        clusters[new_id] = new_cluster

        # Expand distance matrix
        old_size = dmat.shape[0]
        new_mat = np.zeros((old_size + 1, old_size + 1), dtype=np.float64)
        new_mat[:old_size, :old_size] = dmat

        # Compute distances from new cluster to all others (average linkage)
        ni, nj = len(clusters[ci]), len(clusters[cj])
        for k in active:
            if k == ci or k == cj:
                continue
            d_new = (dmat[ci][k] * ni + dmat[cj][k] * nj) / (ni + nj)
            new_mat[new_id][k] = d_new
            new_mat[k][new_id] = d_new

        dmat = new_mat

        # Update active list
        active.remove(ci)
        active.remove(cj)
        active.append(new_id)

    return merge_order


def _merge_alignments(aligned1, aligned2, match=1, mismatch=-1, gap=-2):
    """Merge two groups of aligned sequences by aligning their consensus.

    Uses a consensus sequence (most frequent base at each column) from
    each group, aligns the consensus sequences, then projects the gaps
    back to all sequences.

    Args:
        aligned1: List of aligned strings (group 1).
        aligned2: List of aligned strings (group 2).
        match, mismatch, gap: Scoring parameters.

    Returns:
        List of all aligned strings (group1 + group2) with gaps
        inserted to maintain column alignment.
    """
    # Build consensus for each group
    cons1 = _consensus(aligned1)
    cons2 = _consensus(aligned2)

    # Align the consensus pair
    a1, a2, _ = needleman_wunsch(
        cons1, cons2, match=match, mismatch=mismatch, gap=gap
    )

    # Project gaps back: for each group, insert '-' wherever the
    # consensus alignment has a gap
    result = []
    for group, consensus_aligned in [(aligned1, a1), (aligned2, a2)]:
        for seq in group:
            result.append(_project_gaps(seq, consensus_aligned))

    return result


def _consensus(aligned_seqs):
    """Compute a consensus sequence from a list of aligned strings.

    At each position, the most frequent non-gap character is chosen.
    If all characters are gaps, '-' is used.
    """
    if not aligned_seqs:
        return ''
    length = len(aligned_seqs[0])
    cons = []
    for pos in range(length):
        chars = [s[pos] for s in aligned_seqs if pos < len(s)]
        # Count non-gap characters
        counts = {}
        for c in chars:
            if c != '-':
                counts[c] = counts.get(c, 0) + 1
        if counts:
            cons.append(max(counts, key=counts.get))
        else:
            cons.append('-')
    return ''.join(cons)


def _project_gaps(original_seq, consensus_aligned):
    """Insert gaps into an original sequence to match a consensus alignment.

    The consensus_aligned string was produced by aligning two consensus
    sequences.  Wherever it has a '-', the original sequence needs a '-'
    inserted at that position (since the gap was introduced by the
    consensus alignment, not by the original sequence).
    """
    result = []
    orig_idx = 0
    for c in consensus_aligned:
        if c == '-':
            result.append('-')
        else:
            if orig_idx < len(original_seq):
                result.append(original_seq[orig_idx])
                orig_idx += 1
            else:
                result.append('-')
    # Append any remaining characters (shouldn't happen if lengths match)
    while orig_idx < len(original_seq):
        result.append(original_seq[orig_idx])
        orig_idx += 1
    return ''.join(result)

