"""Score only the blocker's candidate pairs into a sparse ScoreMatrix (decision D1).

This is the seam where block → compare → match meet: the blocker's lazy candidate stream
is scored pairwise into a sparse matrix (the compare→match SSOT), with the cells the
blocker skipped left structurally absent (a non-candidate, which the matcher treats as
worst-case — see :func:`equate.base.to_cost`).
"""

from itertools import islice

import numpy as np
from scipy.sparse import csr_matrix, issparse

from equate._vector import l2_normalize
from equate.base import ScoreMatrix
from equate.compare import resolve_comparator
from equate.featurize import resolve_featurizer

__all__ = ["score_candidates"]


_CHUNK_SIZE = 1_000  # candidate pairs whose vectors are held in memory at once


def _distinct_pairs(candidate_pairs, n_a, n_b):
    """The candidate pairs, each once, checked against the shape of the score matrix."""
    seen = set()
    for i, j in candidate_pairs:
        if not (0 <= i < n_a and 0 <= j < n_b):
            raise IndexError(
                f"candidate pair ({i}, {j}) out of range for a {n_a}x{n_b} score matrix"
            )
        if (i, j) not in seen:
            seen.add((i, j))
            yield i, j


def score_candidates(A, B, candidate_pairs, comparator="ratio", *, sense="maximize"):
    """Score each candidate ``(i, j)`` pair with ``comparator`` -> a sparse ScoreMatrix.

    ``comparator`` is a pairwise comparator (a registered name or a callable). Duplicate
    candidate pairs are collapsed (scored once) so a sparse matrix never sums them.
    """
    A, B = list(A), list(B)
    n_a, n_b = len(A), len(B)
    comp = resolve_comparator(comparator)
    rows, cols, data = [], [], []
    for i, j in _distinct_pairs(candidate_pairs, n_a, n_b):
        rows.append(i)
        cols.append(j)
        data.append(float(comp(A[i], B[j])))
    matrix = csr_matrix((data, (rows, cols)), shape=(len(A), len(B)), dtype=float)
    return ScoreMatrix(matrix, sense=sense, row_labels=A, col_labels=B)


def _score_candidate_vectors(A, B, candidate_pairs, featurizer):
    """Cosine of the featurized items of each candidate pair -> a sparse ScoreMatrix.

    The scores of :func:`equate.compare.featurized`, for the candidates only.
    """
    A, B = list(A), list(B)
    if not A or not B:  # nothing to featurize
        empty = csr_matrix((len(A), len(B)), dtype=float)
        return ScoreMatrix(empty, sense="maximize", row_labels=A, col_labels=B)
    featurize = resolve_featurizer(featurizer, corpus=A + B)
    X, Y = l2_normalize(featurize(A)), l2_normalize(featurize(B))
    if issparse(X):
        X = X.tocsr()
    if issparse(Y):
        Y = Y.tocsr()
    pairs = _distinct_pairs(candidate_pairs, len(A), len(B))
    rows, cols, data = [], [], []
    while chunk := list(islice(pairs, _CHUNK_SIZE)):
        i, j = map(list, zip(*chunk))
        x, y = X[i], Y[j]
        if issparse(y):
            x, y = y, x
        products = x.multiply(y) if issparse(x) else x * y
        rows += i
        cols += j
        data += np.asarray(products.sum(axis=1), dtype=float).ravel().tolist()
    matrix = csr_matrix((data, (rows, cols)), shape=(len(A), len(B)), dtype=float)
    return ScoreMatrix(matrix, sense="maximize", row_labels=A, col_labels=B)
