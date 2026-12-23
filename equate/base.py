"""Foundational contracts and data structures for equate.

This module is the stable spine of the matching framework. It defines:

- the four **stage protocols** (``Featurizer``, ``Comparator``, ``Blocker``,
  ``Matcher``) that every strategy satisfies — each is just a callable with a
  documented contract, so a plain lambda qualifies;
- the ``ScoreMatrix`` that flows from the compare stage to the match stage (the
  single source of truth carrying the scores, their ``sense``, and row/col labels);
- the structured result types (``Candidate``, ``Matching``, ``Explanation``,
  ``Partition``) returned at every public boundary — never printouts — so the same
  core dispatches cleanly to a CLI, an HTTP service, and a declarative UI;
- ``to_cost`` — the single similarity->cost conversion that every cost-minimizing
  matcher routes through, so they can never disagree.

The three-stage decomposition (featurize -> compare -> match/resolve) and the design
decisions realized here are documented in ``docs/research/`` — start with
``00-taxonomy-and-terminology.md`` and the decision register
``11-design-decisions-and-open-questions.md``.
"""

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Optional

import numpy as np
from scipy.sparse import issparse

__all__ = [
    "Sense",
    "Featurizer",
    "FeaturizerMeta",
    "Comparator",
    "ComparatorMeta",
    "Blocker",
    "Matcher",
    "QuadraticMatcher",
    "scorematrix_matcher",
    "to_cost",
    "ScoreMatrix",
    "Alignment",
    "Explanation",
    "Candidate",
    "Matching",
    "Partition",
]

# --- Stage protocols (structural: a plain callable/lambda satisfies each) ---------
# These are documented type aliases, not ABCs — favouring functions over classes.

#: Whether higher scores are better (``'maximize'``, a similarity) or lower scores
#: are better (``'minimize'``, a distance/cost).
Sense = Literal["maximize", "minimize"]

#: ① Featurize — map each object to a comparable representation (batched). ``id`` and
#: any ``key=`` function (``str.lower``, ``operator.attrgetter('name')``) are valid.
Featurizer = Callable[[Iterable[Any]], Sequence[Any]]

#: ② Compare — score how alike two representations are (higher = more alike by the
#: canonical ``'maximize'`` sense).
Comparator = Callable[[Any, Any], float]

#: ② Block — candidate generation: yield ``(i, j)`` index pairs lazily, never a
#: materialized n×m matrix. A default ``all_pairs`` blocker (roadmap #5) will be the
#: correctness baseline.
Blocker = Callable[..., Iterable[tuple]]

#: ③ Match — turn a score structure into matched ``(i, j)`` pairs. The **native**
#: contract is ``Matcher(ScoreMatrix) -> pairs``: the matcher reads ``sense`` off the
#: :class:`ScoreMatrix` and densifies **only** through its sanctioned views
#: (``dense_cost`` / ``dense_similarity`` / ``candidate_mask`` / ``stored_entries``), so
#: the sparse hole-worst-casing can never be bypassed (decision register D11). The
#: legacy ``(scores, *, sense) -> pairs`` raw-array contract is still accepted — see
#: :func:`scorematrix_matcher` and ``equate.matching.resolve_matcher``.
Matcher = Callable[..., Iterable[tuple]]

#: ③ Match, the *second arity* (decision register D8): align the nodes of **two
#: structured objects** (graphs) — ``QuadraticMatcher(G1, G2, *, node_affinity=None,
#: seeds=None) -> Matching``. Unlike a flat :data:`Matcher` it cannot start from a
#: precomputed score matrix: it produces the node scores *and* the correspondence
#: jointly (the cost of ``u <-> v`` depends on how their neighbors match — a quadratic
#: assignment problem), reusing a flat matcher as its inner extraction step. See
#: ``equate.matching.quadratic``.
QuadraticMatcher = Callable[..., Any]


def _passes(score, threshold, sense: Sense) -> bool:
    """Whether a score is good enough: a missing one (``None``) never is, one that misses
    the threshold by a rounding error is."""
    if score is None:
        return False
    # an absolute tolerance beside zero only: a tiny threshold asks for "more than none"
    if math.isclose(score, threshold, rel_tol=1e-12, abs_tol=0 if threshold else 1e-12):
        return True
    return score >= threshold if sense == "maximize" else score <= threshold


def scorematrix_matcher(fn):
    """Mark ``fn`` as a **ScoreMatrix-native** matcher (``Matcher(ScoreMatrix) -> pairs``).

    ``equate.matching.resolve_matcher`` hands a marked matcher the :class:`ScoreMatrix`
    itself (so it can worst-case holes via the sanctioned views); an unmarked callable
    that declares a ``sense`` parameter is treated as a *legacy* raw-array matcher and is
    handed a pre-worst-cased dense array instead (:meth:`ScoreMatrix.legacy_view`). This
    is the seam that lets the deep contract change stay back-compatible.
    """
    fn._scorematrix_native = True
    return fn


@dataclass(frozen=True)
class ComparatorMeta:
    """Declared properties of a comparator, so the framework adapts instead of the
    caller hard-coding conversions (decision register D2/D3/D6).

    - ``polarity``: ``'similarity'`` (higher = more alike) or ``'distance'`` (lower =
      more alike);
    - ``bounded``: whether scores lie in a known bounded range (e.g. ``[0, 1]``);
    - ``is_metric``: obeys identity / symmetry / triangle-inequality (cosine does NOT —
      so a triangle-inequality index like a VP/ball tree must not be used on it);
    - ``is_symmetric``: ``g(a, b) == g(b, a)`` (Monge-Elkan, containment do NOT — such
      comparators stay directional and are only symmetrized at the matcher boundary).

    A comparator can carry this on a ``.meta`` attribute; the ``compare`` stage
    (roadmap #4) attaches it when registering strategies.
    """

    polarity: Literal["similarity", "distance"] = "similarity"
    bounded: bool = False
    is_metric: bool = False
    is_symmetric: bool = True


@dataclass(frozen=True)
class FeaturizerMeta:
    """Declared properties of a featurizer (decision register D9), so the framework
    can pick a legal index/metric, auto-apply a required query/passage prefix, refuse a
    non-commercial model in a commercial context, and offer Matryoshka truncation.

    - ``output_kinds``: what the representation is — ``'vector'`` / ``'set'`` /
      ``'bitstring'`` / ``'scalar'`` / ``'structured'`` (a multi-functional embedder may
      emit several, e.g. dense + sparse);
    - ``normalize``: whether output vectors are already L2-normalized;
    - ``dim`` / ``max_seq_len``: dimensionality and max input length, when fixed;
    - ``license``: SPDX/label, so a commercial context can refuse non-commercial models;
    - ``query_prefix`` / ``passage_prefix``: instruction prefixes some embedders require
      (e.g. E5's ``"query: "`` / ``"passage: "``) — a silent-omission footgun;
    - ``truncatable_to``: Matryoshka dims the embedding can be safely truncated to.
    """

    output_kinds: tuple = ("vector",)
    normalize: bool = False
    dim: Optional[int] = None
    license: Optional[str] = None
    max_seq_len: Optional[int] = None
    query_prefix: Optional[str] = None
    passage_prefix: Optional[str] = None
    truncatable_to: tuple = ()


def to_cost(scores, *, sense: Sense = "maximize"):
    """Convert a score array to a **cost** array for minimization-based matchers.

    The single source of truth for the similarity->cost conversion, so every matcher
    agrees. Historically the matchers each converted differently (``hungarian`` used
    ``S.max() - S``, ``kuhn_munkres`` used ``-S``, ``stable`` used ``1 - S``) — wrong
    for unbounded or non-``[0, 1]`` scores. Route every cost-minimizing matcher through
    this instead.

    - ``sense='maximize'`` (a *similarity*, higher = better): return the complement to
      the maximum, ``S.max() - S`` — non-negative (safe for min-weight solvers), and
      for a **fixed-cardinality** assignment it yields the same optimum as ``-S``.
    - ``sense='minimize'`` (already a *distance*/cost, lower = better): returned
      unchanged. An edit/DTW/geographic distance is never forced through ``1 - S``.

    A **sparse** input is treated as blocker output: structurally-absent cells are
    *non-candidates* and become a worst-case cost (never preferred over a real pair) —
    *not* a score of 0, which would let unscored holes win when stored similarities are
    negative. This densifies for correctness; the efficient path that never
    materializes the full matrix lands with the blocking / sparse-LAP work (roadmap #6).
    Empty inputs return an empty array (an empty collection yields an empty matching).

    >>> import numpy as np
    >>> S = np.array([[0.9, 0.1], [0.2, 0.8]])
    >>> to_cost(S).round(2).tolist()
    [[0.0, 0.8], [0.7, 0.1]]
    >>> to_cost(S, sense='minimize') is S
    True
    """
    if sense not in ("maximize", "minimize"):
        raise ValueError(f"sense must be 'maximize' or 'minimize', got {sense!r}")
    if issparse(scores):
        return _sparse_to_cost(scores, sense=sense)
    if sense == "minimize":
        return scores
    arr = np.asarray(scores, dtype=float)
    if arr.size == 0:
        return arr
    return arr.max() - arr


def _hole_fill(real, k: int, *, worst_is_high: bool) -> float:
    """Value for a structurally-absent cell: worse than **any all-real assignment**.

    A matcher optimizes a *total* over ``k = min(n, m)`` assigned cells, so making a hole
    worse than the worst single real cell (``max_real + 1``) is **not enough**: the solver
    happily buys one hole to save more than ``1`` elsewhere, the D11 filter then drops that
    pair, and the result is a matching strictly *dominated* by an available all-real one
    (fewer pairs *and* worse score). Only a **big-M** — strictly beyond the largest swing
    any all-real assignment can have — makes the optimum lexicographic, which is the
    semantics blocking actually means: *fewest holes first, best score second*.

    ``worst_is_high`` selects the polarity: costs are worst when high, similarities when low.
    """
    lo, hi = float(np.min(real)), float(np.max(real))
    span = k * (abs(hi) + abs(lo)) + 1.0
    return hi + span if worst_is_high else lo - span


def _sparse_to_cost(scores, *, sense: Sense):
    """``to_cost`` for a sparse (blocked) score matrix — see :func:`to_cost`.

    Densifies (a correctness stopgap until the sparse-LAP path in roadmap #6). The
    structurally-absent (non-candidate) cells get a cost strictly worse than any real
    *assignment* (see :func:`_hole_fill`), so the optimizer never prefers an unscored hole
    over a scored pair — for ``'maximize'`` this is the bug when stored similarities are
    negative; for ``'minimize'`` it stops absent cells (densified to 0) from looking cheapest.
    """
    dense = np.asarray(scores.toarray(), dtype=float)
    if scores.nnz == 0 or dense.size == 0:
        return dense
    stored_mask = _stored_mask(scores)
    if sense == "maximize":
        cost = float(scores.data.max()) - dense
    else:  # 'minimize': the stored values are already costs
        cost = dense.copy()
    cost[~stored_mask] = _hole_fill(
        cost[stored_mask], min(cost.shape), worst_is_high=True
    )
    return cost


def _stored_mask(scores):
    """Boolean dense mask, True where the sparse matrix structurally stores a cell.

    Goes through ``.tocoo()`` so every scipy format works (``lil``/``dok`` have no flat
    ``.data`` array parallel to the stored entries). An explicitly-stored ``0.0`` is a
    **real candidate** (True) — a scored zero is not a hole.
    """
    coo = scores.tocoo()
    mask = np.zeros(coo.shape, dtype=bool)
    mask[coo.row, coo.col] = True
    return mask


@dataclass
class ScoreMatrix:
    """Scored candidate structure flowing compare -> match (the SSOT).

    ``data`` is a dense ``numpy`` array or a ``scipy.sparse`` matrix of pairwise
    scores; ``sense`` records the polarity (see :data:`Sense`); ``row_labels`` /
    ``col_labels`` name the two collections so a downstream matcher never guesses
    orientation or polarity. A sparse ``data`` is exactly what a blocker produces:
    the cells it chose not to score are simply absent.
    """

    data: Any
    sense: Sense = "maximize"
    row_labels: Optional[Sequence] = None
    col_labels: Optional[Sequence] = None

    def __post_init__(self):
        """Normalize ``data`` once, so every view can assume one representation.

        Dense array-likes (a list of rows, an int array) become a float ``ndarray``; any
        sparse format becomes ``csr``. Previously each matcher did its own ``np.asarray``;
        now that ``ScoreMatrix`` owns every densify (D11), it must own the coercion too —
        otherwise ``shape`` / ``score_at`` / ``dense_similarity`` break on the inputs the
        matchers used to accept (a list of rows, a ``coo``/``lil``/``dok`` matrix).
        """
        if issparse(self.data):
            self.data = self.data.tocsr()  # cheap no-op when already csr
        else:
            self.data = np.asarray(self.data, dtype=float)

    @classmethod
    def coerce(cls, scores, *, sense: Optional[Sense] = None):
        """Return a ``ScoreMatrix``, wrapping a raw dense/sparse ``scores`` if needed.

        The single entry point every matcher uses so a raw array *or* a ``ScoreMatrix``
        both work (back-compat) yet the matcher body only ever touches the sanctioned
        views. A ``ScoreMatrix`` passes through unchanged (a conflicting ``sense`` is an
        error, never a silent override); a raw array is wrapped with ``sense`` (default
        ``'maximize'``).
        """
        if isinstance(scores, cls):
            if sense is not None and sense != scores.sense:
                raise ValueError(
                    f"sense={sense!r} conflicts with the ScoreMatrix's own "
                    f"sense={scores.sense!r}"
                )
            return scores
        return cls(scores, sense="maximize" if sense is None else sense)

    @property
    def shape(self):
        return self.data.shape

    @property
    def is_sparse(self) -> bool:
        """Whether the underlying ``data`` is a ``scipy.sparse`` (blocked) matrix."""
        return issparse(self.data)

    def dense_cost(self):
        """Worst-cased dense **cost** for min-solvers — the sanctioned densify.

        Routes through the :func:`to_cost` SSOT, so a sparse (blocked) matrix has its
        structurally-absent cells worst-cased (never cheaper than a real pair). **This
        is why a matcher must never ``.toarray()`` the raw scores and then call**
        ``to_cost`` — that takes the dense branch and silently loses the worst-casing
        (the recurring bug class this method exists to make unreachable; D11).
        """
        return to_cost(self.data, sense=self.sense)

    #: back-compat alias for :meth:`dense_cost`.
    to_cost = dense_cost

    def dense_similarity(self):
        """Worst-cased dense **similarity** (higher = better) for argmax / max-weight.

        The negated :meth:`dense_cost`, so it is ``sense``-correct for both polarities
        and absent cells are strictly the *lowest* value — never argmaxed, never a
        preferred edge. Real cells keep their relative order.
        """
        return -self.dense_cost()

    def candidate_mask(self):
        """Boolean dense mask, ``True`` exactly on stored (candidate) cells.

        A dense matrix has no holes (all ``True``); a sparse one marks only the cells the
        blocker chose to score, so a matcher can drop any assignment that lands on a hole.
        """
        if self.is_sparse:
            return _stored_mask(self.data)
        return np.ones(np.asarray(self.data).shape, dtype=bool)

    def stored_entries(self):
        """Yield ``(i, j, score)`` for each candidate cell (every cell if dense).

        The sanctioned way to iterate a blocked matrix's real candidates without
        densifying — a sparse matrix yields only its stored cells.
        """
        if self.is_sparse:
            coo = self.data.tocoo()
            for i, j, v in zip(coo.row.tolist(), coo.col.tolist(), coo.data.tolist()):
                yield int(i), int(j), float(v)
        else:
            S = np.asarray(self.data, dtype=float)
            n, m = S.shape
            for i in range(n):
                for j in range(m):
                    yield i, j, float(S[i, j])

    def restricted(self, mask):
        """This matrix as a sparse one storing exactly the cells where ``mask`` is True."""
        from scipy.sparse import coo_matrix

        rows, cols = np.nonzero(mask)
        values = np.asarray(self.data[rows, cols]).ravel()
        # coo keeps explicitly-stored zeros, so a real 0.0 score stays a candidate
        data = coo_matrix((values, (rows, cols)), shape=self.shape)
        return ScoreMatrix(
            data,
            sense=self.sense,
            row_labels=self.row_labels,
            col_labels=self.col_labels,
        )

    def drop_holes(self, pairs, *, keep=()):
        """Drop any ``(i, j)`` landing on a non-candidate (absent) cell — the D11 filter.

        The single place the hole-dropping invariant lives, so **every** matcher/resolve
        path routes its output through it instead of re-implementing the mask filter (the
        soft/OT and ``reoptimize`` paths originally forgot to, and leaked holes). A dense
        matrix has no holes (returned unchanged). ``keep`` is an allow-list of pairs to
        retain even if absent — e.g. user-*forced* interactive edges, which are assertions
        that override blocking.
        """
        if not self.is_sparse:
            return list(pairs)
        mask = self.candidate_mask()
        keep = {tuple(p) for p in keep}
        return [(i, j) for i, j in pairs if mask[i, j] or (i, j) in keep]

    def score_at(self, i, j) -> float:
        """The retained (raw) score at ``(i, j)`` — for reporting a matched pair.

        A matched pair is always a stored cell, so reading the raw value is correct;
        this is *not* a densify-then-match path (it never feeds ``to_cost``).
        """
        return float(self.data[i, j])

    def legacy_view(self):
        """Dense array for a *legacy* raw-array matcher: **raw** scores, holes worst-cased.

        A legacy matcher may read *absolute* score values (a threshold, a sign test, a
        ``[0, 1]`` assumption), so the stored values are handed over **unchanged** — a dense
        matrix, having no holes, is returned exactly as a pre-``ScoreMatrix`` matcher used to
        receive it. Only the structurally-absent cells of a sparse matrix are rewritten, to a
        sentinel strictly worse than any real assignment in this matrix's own orientation
        (:func:`_hole_fill`), so the D11 guarantee survives the trip through a matcher that
        never sees the sparse structure.

        Routing this through ``dense_similarity()`` instead — i.e. ``S - S.max()`` — would
        silently rescale a *hole-free* matrix to be all-nonpositive and break every legacy
        matcher that reads absolute scores.
        """
        if not self.is_sparse:
            return self.data  # no holes: nothing to worst-case
        dense = np.asarray(self.data.toarray(), dtype=float)
        mask = self.candidate_mask()
        if not mask.any():
            return dense
        dense[~mask] = _hole_fill(
            dense[mask], min(dense.shape), worst_is_high=(self.sense == "minimize")
        )
        return dense


@dataclass(frozen=True)
class Alignment:
    """A structured comparator's score **plus** the internal correspondence behind it.

    Sequence/structure comparators (DTW, Needleman-Wunsch, Smith-Waterman, ...) match
    the *sub-parts* of two objects before scoring them — matching, one level down. The
    scalar ``score`` is what the collection-level matcher consumes; ``path`` keeps the
    element-level correspondence for explanation, visualization and element-level
    matching (doc ``12`` §2.6, decision register D8):

    - ``path``: a tuple of ``(i, j)`` element-index pairs, in order. A gap is ``None`` on
      the side that skips (``(i, None)`` / ``(None, j)``). ``None`` when the method has no
      single path (soft-DTW averages over all of them) or the backend does not report one.
    - ``sense``: how to read ``score`` — ``'minimize'`` for a dissimilarity (DTW),
      ``'maximize'`` for an alignment score (Needleman-Wunsch / Smith-Waterman).

    ``float(alignment)`` is its score, so an ``Alignment`` drops in where a number is
    expected.
    """

    score: float
    path: Optional[tuple] = None
    sense: Sense = "minimize"

    def __float__(self):
        return float(self.score)


@dataclass
class Explanation:
    """Render-agnostic justification for a decision (rules / attributions / diffs).

    A structured payload, never a printed string, so any UI can render it declaratively.
    """

    summary: str = ""
    details: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class Candidate:
    """One scored correspondence between a ``left`` item and a ``right`` item.

    Iterating a ``Candidate`` yields ``(left, right)``, so a list of candidates is
    ``dict``-able into a mapping — keeping the "richer iterates as simpler" contract
    consistent across the result types.
    """

    left: Any
    right: Any
    score: float
    explanation: Optional[Explanation] = None

    def __iter__(self):
        yield self.left
        yield self.right


@dataclass
class Matching:
    """Default (hard) matcher output: matched index pairs, with retained scores.

    Iterating a ``Matching`` yields ``(i, j)`` index tuples, so ``dict(matching)`` and
    ``list(matching)`` work. Richer tiers are *optional attributes* rather than
    separate return types: ``plan`` holds a soft transport plan, ``probability`` holds
    per-pair calibrated match probabilities. ``Partition`` (clustering) and, later,
    ``PartitionPosterior`` (Bayesian) also iterate as their point-estimate pairs, so a
    caller can always ``dict(...)`` a result regardless of the ``how=`` strategy.
    """

    pairs: Sequence[tuple]
    scores: Optional[Sequence[float]] = None
    plan: Optional[Any] = None
    probability: Optional[Sequence[float]] = None
    row_labels: Optional[Sequence] = None
    col_labels: Optional[Sequence] = None

    def __iter__(self):
        return iter(self.pairs)

    def __len__(self):
        return len(self.pairs)

    def labeled_pairs(self):
        """Yield ``(row_label, col_label)``, using labels when present, else indices."""
        for i, j in self.pairs:
            r = self.row_labels[i] if self.row_labels is not None else i
            c = self.col_labels[j] if self.col_labels is not None else j
            yield r, c


@dataclass
class Partition:
    """Clustering / collective output: a map from item index to entity (cluster) id.

    Iterating yields the induced within-cluster ``(i, j)`` pairs (the point estimate),
    so a ``Partition`` is drop-in where matched pairs are expected. This is the
    canonical *clustering* output — it subsumes pairwise links, 1:1 assignment and
    dedup, and generalizes ``match(A, B)`` to ``resolve(*collections)``.
    """

    labels: Sequence[int]

    def groups(self) -> Mapping[int, list]:
        """Return ``{cluster_id: [item_index, ...]}``."""
        out: dict = {}
        for item, cluster in enumerate(self.labels):
            out.setdefault(cluster, []).append(item)
        return out

    def __iter__(self):
        for members in self.groups().values():
            for a in range(len(members)):
                for b in range(a + 1, len(members)):
                    yield members[a], members[b]
