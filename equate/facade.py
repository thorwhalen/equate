"""The equate facade: the one-line ``match(A, B)`` entry point.

Wires the pipeline — featurize → compare (over the blocker's candidates) → match — with
sensible defaults, and returns a structured :class:`equate.base.Matching`. Every stage is
swappable by one keyword (decision register D4): ``featurize=``, ``compare=``, ``block=``,
``how=``. This is the canonical case (doc 10 §1): two collections -> optimally-matched
(and scored) pairs, zero config.
"""

from collections.abc import Mapping

from equate.base import Matching, ScoreMatrix, _passes
from equate.compare import resolve_comparator, direct, featurized, polarity_sense
from equate.block import resolve_blocker, score_candidates, all_pairs
from equate.block.score import _score_candidate_vectors
from equate.featurize import record_text
from equate.matching import resolve_matcher, soft_match, harden
from equate.cluster import resolve_clusterer

__all__ = ["match", "score_matrix", "dedupe", "resolve"]

#: the named strategies that read text, and so get a record's text
_TEXT_STRATEGIES = {
    *("tfidf", "sbert", "openai"),
    *("ratio", "levenshtein", "levenshtein_distance", "jaro_winkler"),
    *("monge_elkan", "phonetic", "needleman_wunsch", "smith_waterman"),
}


def _as_scorable(items, strategy):
    """What ``strategy`` sees of ``items``: a record is its text for a named text strategy.

    A callable gets the records themselves, and so does a strategy that is not about
    text (``'jaccard'`` compares a mapping's keys, ``'wl'`` reads it as a graph).
    """
    if not isinstance(strategy, str) or strategy not in _TEXT_STRATEGIES:
        return items
    return [record_text(x) if isinstance(x, Mapping) else x for x in items]


def _candidates(block, *items, scorable):
    """The blocker's pairs: a named blocker reads what is scored, a callable the items."""
    return resolve_blocker(block)(*(items if callable(block) else scorable))


def score_matrix(A, B, *, featurize=None, compare=None, block=None, sense=None):
    """Score ``A`` against ``B`` into a :class:`~equate.base.ScoreMatrix` — stages ① and ②.

    The scoring half of :func:`match`, exposed on its own for callers that keep the scores
    and match later or repeatedly (the interactive loop re-solves from them on every edit;
    see :mod:`equate.service`). The keywords mean exactly what they mean in :func:`match`:
    the default is the TF-IDF + cosine vector route; ``compare=`` takes the direct pairwise
    route; ``block=`` scores only the blocker's candidates into a sparse matrix (by
    ``featurize`` when given, else by ``compare``, ``'ratio'`` by default); ``sense``
    defaults to the comparator's declared polarity.

    Records (mappings) are scored by the text of their values with a named strategy that
    reads text, and a named blocker reads that text too. The set comparators
    (``'jaccard'``, ``'overlap'``, ``'containment'``) compare the field *names* of two
    records. A callable (``compare``, ``featurize`` or ``block``) gets the records themselves.

    >>> sm = score_matrix(['apple', 'kiwi'], ['kiwis', 'apples'], compare='ratio')
    >>> sm.shape, sm.sense
    ((2, 2), 'maximize')
    """
    if compare is not None and featurize is not None:
        raise ValueError(
            "featurize (the vector route) and compare (the direct pairwise route) are "
            "mutually exclusive — pass one, not both."
        )
    A = list(A)
    B = list(B)
    if compare is None and featurize is None:
        compare, featurize = ("ratio", None) if block is not None else (None, "tfidf")
    comparator = None if compare is None else resolve_comparator(compare)
    if sense is None:
        sense = "maximize" if comparator is None else polarity_sense(comparator)

    strategy = featurize if comparator is None else compare
    A_, B_ = _as_scorable(A, strategy), _as_scorable(B, strategy)
    if block is not None:
        candidates = _candidates(block, A, B, scorable=(A_, B_))
        if comparator is None:
            scores = _score_candidate_vectors(A_, B_, candidates, featurize).data
        else:
            scores = score_candidates(A_, B_, candidates, comparator).data
    elif comparator is not None:
        scores = direct(comparator)(A_, B_)
    else:
        scores = featurized(featurize)(A_, B_)
    return ScoreMatrix(scores, sense=sense, row_labels=A, col_labels=B)


def match(
    A,
    B=None,
    *,
    featurize=None,
    compare=None,
    block=None,
    how="assign",
    threshold=None,
    cluster="connected_components",
    sense=None,
):
    """Match two collections into a :class:`~equate.base.Matching` of scored ``(i, j)`` pairs.

    Pipeline (each stage swappable by one keyword):

    - **featurize / compare** — with ``compare=None`` (default), the *vector route*:
      featurize both sides with ``featurize`` (TF-IDF by default) and score by cosine.
      With a ``compare`` comparator (a registered name or a callable), the *direct
      pairwise route* on the raw items.
    - **block** — ``None`` (default) scores all pairs (dense); a blocker (name/callable)
      scores only the candidate pairs into a sparse matrix, and the matcher stays sparse-aware.
      They are scored by ``featurize`` when it is given, else by ``compare`` (``'ratio'``).
    - **sense** — ``None`` (default) reads it off the comparator's declared polarity: a
      *distance* comparator (``'dtw'``, ``'levenshtein_distance'``) is minimized, anything
      else maximized. Pass ``'maximize'`` / ``'minimize'`` to override.
    - **how** — the matcher objective: ``'assign'`` (optimal 1:1, the default),
      ``'greedy'``, ``'stable'``, or ``'soft'`` (an optimal-transport plan; ``.plan`` is set).
      With ``'cluster'``, a :class:`~equate.base.Partition` of the pooled ``A + B``.
    - **threshold** — the lowest score (the highest, when minimizing) a pair may have. The
      matcher solves first; weaker pairs are then dropped. ``None`` (default) keeps every
      pair, except with ``'cluster'``, where it means ``0.5``.

    Returns a ``Matching``: iterate it for ``(i, j)`` pairs, ``dict(...)`` it for a mapping,
    ``.labeled_pairs()`` for ``(A[i], B[j])``; ``.scores`` holds each matched pair's score.

    >>> keys = ['apple pie', 'banana split', 'cherry tart']
    >>> values = ['cherry tarte', 'aple pie', 'banana split']
    >>> m = match(keys, values, compare='ratio')
    >>> dict(m.labeled_pairs())
    {'apple pie': 'aple pie', 'banana split': 'banana split', 'cherry tart': 'cherry tarte'}
    """
    if B is None:
        raise ValueError(
            "match() matches two collections; to deduplicate a single collection use "
            "equate.dedupe(A)."
        )
    A = list(A)
    B = list(B)
    # the ScoreMatrix SSOT carries sense + labels and owns every densify (holes
    # worst-cased); a matched pair's retained score is read via sm.score_at(i, j)
    sm = score_matrix(
        A, B, featurize=featurize, compare=compare, block=block, sense=sense
    )

    if how == "cluster":
        # cluster the pooled A+B index space (B offset by len(A)) using the A-B match
        # edges above `threshold` — cross-collection entity resolution -> a Partition
        thr = 0.5 if threshold is None else threshold
        n_a = len(A)
        edges = [(int(i), n_a + int(j), v) for i, j, v in sm.stored_entries()]
        return resolve_clusterer(cluster)(
            edges, n_a + len(B), threshold=thr, sense=sm.sense
        )

    plan = None
    if how == "soft":
        plan = soft_match(sm)
        # harden() solves over the DENSE transport plan and knows nothing of blocking, so a
        # forced-partial plan can put mass on a hole; drop those (D11) as every other path does
        pairs = sm.drop_holes(harden(plan))
    else:
        pairs = list(resolve_matcher(how)(sm))
    if threshold is not None:
        pairs = [p for p in pairs if _passes(sm.score_at(*p), threshold, sm.sense)]
    return Matching(
        pairs=pairs,
        scores=[sm.score_at(i, j) for i, j in pairs],
        plan=plan,
        row_labels=A,
        col_labels=B,
    )


def dedupe(
    A,
    *,
    compare="ratio",
    block=None,
    threshold=0.7,
    cluster="connected_components",
    sense=None,
):
    """Deduplicate a single collection into entity groups.

    Self-compares ``A``'s candidate pairs, keeps those passing ``threshold``, and clusters
    them -> a :class:`~equate.base.Partition` over ``A`` (iterate it for the duplicate
    ``(i, j)`` pairs; ``.groups()`` for the clusters). ``block`` (a blocker) restricts the
    candidate pairs (self-join); the default compares all ``i < j`` pairs. ``cluster`` is
    ``'connected_components'`` (transitive closure) or ``'correlation'``. ``sense`` defaults
    to the comparator's declared polarity — a *distance* comparator (e.g.
    ``levenshtein_distance``) uses ``'minimize'`` so *lower* scores link, a similarity uses
    ``'maximize'``. Records (mappings) are compared by the text of their values with a named
    comparator that reads text (not the set comparators, such as ``'jaccard'``: they see the
    field names); a callable ``compare`` or ``block`` gets the records themselves.

    >>> from equate import dedupe
    >>> dedupe(['Jon Smith', 'Jon Smyth', 'Kate Doe'], threshold=0.8).groups()
    {0: [0, 1], 1: [2]}
    """
    A = list(A)
    comp = resolve_comparator(compare)
    if sense is None:
        sense = polarity_sense(comp)
    A_ = _as_scorable(A, compare)
    candidates = (
        all_pairs(A) if block is None else _candidates(block, A, scorable=(A_,))
    )
    scored = [(i, j, float(comp(A_[i], A_[j]))) for i, j in candidates]
    return resolve_clusterer(cluster)(scored, len(A), threshold=threshold, sense=sense)


def resolve(*collections, **kwargs):
    """Resolve entities across multiple collections: pool them (in order) and
    :func:`dedupe` -> a Partition over the pooled items. Generalizes cross-collection
    matching to n-way linkage. Accepts the same keywords as :func:`dedupe`.
    """
    pooled = [x for collection in collections for x in collection]
    return dedupe(pooled, **kwargs)
