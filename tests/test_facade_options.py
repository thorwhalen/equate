"""The facade's options do what they say: ``threshold``, ``featurize`` with ``block``, records."""

import sys

import numpy as np
import pytest

from equate import dedupe, match, score_matrix
from equate.base import _passes
from equate.compare.string import levenshtein_distance

facade = sys.modules["equate.facade"]

A = ["apple pie", "banana split", "zzzz"]
B = ["aple pie", "banana split", "qqqq"]


@pytest.mark.parametrize("how", ["assign", "greedy", "stable"])
def test_threshold_drops_weak_pairs(how):
    every = match(A, B, compare="ratio", how=how)
    assert len(every) == 3
    kept = match(A, B, compare="ratio", how=how, threshold=0.8)
    assert sorted(kept) == [(0, 0), (1, 1)]
    assert len(kept.scores) == 2 and min(kept.scores) >= 0.8


def test_threshold_drops_weak_pairs_of_a_soft_match():
    pytest.importorskip("ot")
    m = match(A, B, compare="ratio", how="soft", threshold=0.8)
    assert sorted(m) == [(0, 0), (1, 1)] and len(m.scores) == 2
    assert m.plan.shape == (3, 3)


def test_threshold_is_the_largest_distance_when_minimizing():
    kept = match(A, B, compare=levenshtein_distance, threshold=1)
    assert sorted(kept) == [(0, 0), (1, 1)]


def test_a_score_at_the_threshold_is_kept_and_zero_is_a_threshold():
    score = lambda a, b: float(a == b) - 0.5  # noqa: E731
    assert len(match(["x"], ["x"], compare=score, threshold=0.5)) == 1
    assert len(match(["x"], ["y"], compare=score)) == 1
    assert len(match(["x"], ["y"], compare=score, threshold=0)) == 0


def test_identical_texts_reach_a_threshold_of_one():
    texts = ["blue sky", "red apple tree", "a quick brown fox", "green tea leaf cup"]
    for block in (None, lambda A, B: np.ndindex(4, 4)):
        kept = match(texts, texts, featurize="tfidf", block=block, threshold=1.0)
        assert dict(kept) == {i: i for i in range(4)}
    assert not _passes(0.999999, 1.0, "maximize") and not _passes(1e-9, 0, "minimize")
    assert not _passes(None, 0.5, "maximize")
    assert _passes(-1e-17, 0, "maximize") and _passes(1e-17, 0, "minimize")
    assert not _passes(0.0, 1e-12, "maximize")


@pytest.mark.parametrize("how", ["assign", "greedy", "cluster"])
def test_a_tiny_threshold_asks_for_some_likeness(how):
    left, right = ["aaa bbb", "ccc ddd"], ["xxx yyy", "zzz www"]
    found = match(left, right, featurize="tfidf", threshold=1e-12, how=how)
    assert all(len(group) == 1 for group in found) if how == "cluster" else not list(found)


@pytest.mark.parametrize("how", ["assign", "greedy", "cluster"])
def test_identical_texts_are_paired_by_every_how(how):
    texts = ["blue sky", "red apple tree", "a quick brown fox", "green tea leaf cup"]
    found = match(texts, texts, featurize="tfidf", threshold=1.0, how=how)
    if how == "cluster":  # the texts of the left side, then those of the right one
        assert sorted(map(sorted, found)) == [[i, i + 4] for i in range(4)]
    else:
        assert dict(found) == {i: i for i in range(4)}


def test_a_featurizer_may_return_dense_and_sparse_vectors():
    from scipy.sparse import csc_matrix

    def featurize(texts):
        rows = [[float(t.count(c)) for c in "aelnpst"] for t in texts]
        return np.array(rows) if texts[0] == A[0] else csc_matrix(rows)

    every = score_matrix(A, B, featurize=lambda ts: np.asarray(_dense(featurize(ts))))
    for left, right in ((A, B), (B, A)):
        pairs = [(i % 3, i // 3) for i in range(9)]
        sm = score_matrix(left, right, featurize=featurize, block=lambda *_: pairs)
        expected = every.data if left is A else every.data.T
        np.testing.assert_allclose(sm.data.toarray(), expected, atol=1e-12)


def _dense(x):
    return x.toarray() if hasattr(x, "toarray") else x


@pytest.mark.parametrize("sides", [([], B), (A, []), ([], [])])
def test_an_empty_side_has_no_pairs(sides):
    featurize = lambda ts: np.array([[1.0, len(t)] for t in ts])  # noqa: E731
    m = match(*sides, featurize=featurize, block=lambda A, B: [])
    assert list(m) == []


def _candidates(A, B=None):
    return [(0, 0), (0, 1), (1, 1), (2, 2), (0, 0)]


@pytest.mark.parametrize("featurize", ["tfidf", "dense", "sparse"])
def test_a_blockers_candidates_are_scored_with_the_featurizer(featurize):
    if featurize != "tfidf":
        from scipy.sparse import csr_matrix

        def by_letter(texts, as_matrix=csr_matrix if featurize == "sparse" else np.array):
            return as_matrix([[float(t.count(c)) for c in "aelnpst"] for t in texts])

        featurize = by_letter
    every = score_matrix(A, B, featurize=featurize)
    blocked = score_matrix(A, B, featurize=featurize, block=_candidates)
    entries = {(int(i), int(j)): v for i, j, v in blocked.stored_entries()}
    assert set(entries) == set(_candidates(A))
    for (i, j), v in entries.items():
        assert v == pytest.approx(every.score_at(i, j), abs=1e-12)
    assert blocked.sense == "maximize"


def test_many_candidates_are_scored_like_all_pairs():
    rng = np.random.default_rng(0)
    vectors = {i: rng.normal(size=4) for i in range(150)}
    featurize = lambda ids: np.array([vectors[i] for i in ids])  # noqa: E731
    ids = list(vectors)
    every = score_matrix(ids, ids[::-1], featurize=featurize)
    blocked = score_matrix(
        ids, ids[::-1], featurize=featurize, block=lambda A, B: np.ndindex(150, 150)
    )
    np.testing.assert_allclose(blocked.data.toarray(), every.data, atol=1e-12)


def test_featurized_blocking_with_no_candidates_or_a_bad_one():
    none = match(A, B, featurize="tfidf", block=lambda A, B: [])
    assert list(none) == []
    with pytest.raises(IndexError, match="out of range"):
        match(A, B, featurize="tfidf", block=lambda A, B: [(0, 9)])


def test_match_with_a_featurizer_and_a_blocker_by_name():
    m = match(A, B, featurize="tfidf", block="sorted_neighborhood")
    assert dict(m)[0] == 0 and dict(m)[1] == 1


PEOPLE = [
    {"name": "Jon Smith", "city": "Paris"},
    {"name": "Kate Doe", "city": "Rome"},
    {"name": "Jon Smyth", "city": "Paris", "zip": None},
]


@pytest.mark.parametrize(
    "compare",
    [
        *("ratio", "levenshtein", "levenshtein_distance", "jaro_winkler"),
        "phonetic",
        *("monge_elkan", "needleman_wunsch", "smith_waterman"),
    ],
)
def test_records_are_compared_by_their_text(compare):
    needs = {"jaro_winkler": "rapidfuzz", "phonetic": "jellyfish"}
    if compare in needs:
        pytest.importorskip(needs[compare])
    left, right = PEOPLE[:2], PEOPLE[1:]
    sm = score_matrix(left, right, compare=compare)
    text = [" ".join(v for v in r.values() if v) for r in PEOPLE]
    as_text = score_matrix(text[:2], text[1:], compare=compare)
    np.testing.assert_allclose(sm.data, as_text.data)
    assert sm.row_labels == left and sm.col_labels == right
    assert dict(match(left, right, compare=compare)) == {0: 1, 1: 0}


def test_records_are_featurized_by_their_text():
    assert dict(match(PEOPLE[:2], PEOPLE[1:], featurize="tfidf")) == {0: 1, 1: 0}


def test_a_named_blocker_reads_the_text_of_records(monkeypatch):
    seen = []
    named = lambda A, B: seen.extend([*A, *B]) or [(0, 1), (1, 0)]  # noqa: E731
    monkeypatch.setattr(facade, "resolve_blocker", lambda block: named)
    match(PEOPLE[:2], PEOPLE[1:], block="by_name")
    assert seen[0] == "Jon Smith Paris" and len(seen) == 4


def test_records_with_a_blocker():
    left, right = PEOPLE[:2], PEOPLE[1:]
    assert dict(match(left, right, block="sorted_neighborhood")) == {0: 1, 1: 0}
    by_city = lambda A, B: [  # noqa: E731  (a blocker of ours sees the records)
        (i, j) for i, a in enumerate(A) for j, b in enumerate(B) if a["city"] == b["city"]
    ]
    assert dict(match(left, right, block=by_city)) == {0: 1, 1: 0}


def test_dedupe_records():
    assert dedupe(PEOPLE, threshold=0.8).groups() == {0: [0, 2], 1: [1]}
    assert dedupe(PEOPLE, threshold=0.8, block="sorted_neighborhood").groups() == {
        0: [0, 2],
        1: [1],
    }


def test_a_callable_comparator_still_gets_the_records():
    same_city = lambda a, b: float(a["city"] == b["city"])  # noqa: E731
    assert dedupe(PEOPLE, compare=same_city).groups() == {0: [0, 2], 1: [1]}
    assert score_matrix(PEOPLE, PEOPLE, compare=same_city).data[0].tolist() == [1, 0, 1]


def test_mappings_stay_mappings_for_strategies_that_do_not_read_text():
    a, b = {"x": 1, "y": 2}, {"y": 3, "z": 4}  # compared as sets of keys
    assert score_matrix([a], [b], compare="jaccard").data[0, 0] == pytest.approx(1 / 3)
