# Changelog

All notable changes to `equate` are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions match the
releases CI publishes to PyPI.

## Unreleased

**Options of the facade that had no effect.**

- **Changed results:** `match(..., threshold=)` now drops the pairs that do not reach it (that exceed it, when minimizing) for every `how`. It was read only by `how='cluster'`, so a call that passes it may return fewer pairs. The service's `match` already did this.
- **Changed results:** `match` and `score_matrix` with both `featurize=` and `block=` score the blocker's candidates with the featurizer. They were scored with `'ratio'`. `MatchService.match` and `open_session` change with them.
- `match`, `score_matrix`, `dedupe` and `resolve` take records (mappings) with the named text comparators, and the first two with the embedders too: a record is compared by the text of its values. `'ratio'`, the default of `dedupe`, raised a `KeyError`, and the Levenshtein and alignment comparators looked at the field names only. With these strategies a blocker given by name reads that text as well. A callable comparator, featurizer or blocker still gets the records themselves, and the set comparators (`'jaccard'`, `'overlap'`, `'containment'`) still compare field names.
- A score that misses `threshold` by a rounding error reaches it: the cosine of two identical texts can be 0.9999999999999998.

**Optional Rust backend for the sequence comparators** (#35, the pilot port).

- `backend='rust'` for `dtw`, `subsequence_dtw`, `needleman_wunsch` and `smith_waterman` (and their `*_alignment` twins), from the separate `equate-rust` package (built from `rust/`, imported only on use; equate's own wheel stays pure Python). It is a drop-in for the numpy backend: same validation and errors (under `np.seterr(all='raise')` it runs the numpy kernels, so overflow raises the same `FloatingPointError`; the one difference is that numpy's overflow `RuntimeWarning` is not emitted), the same paths with ties broken identically, scores equal to the last bit in tests (the contract is 1e-12 relative). End to end on 1000 x 1000: DTW 53x (unconstrained) and 22x (10% band), Needleman-Wunsch 422x, Smith-Waterman 354x faster than numpy. The `equate-rust` wheels (Linux, macOS, Windows) are on PyPI: install them with the `rust` extra (`equate[rust]`), or build from `rust/` with `maturin`. The release workflow publishes only from an `equate-rust-v*` tag.
- Tests: the sequence tests now run against every installed backend; Hypothesis differential tests (`tests/test_differential.py`) compare each backend with numpy, and tie-breaking is pinned.
- No behaviour change for `backend='numpy'` (the default) or the other backends. Two pure refactors inside the numpy backend: `_subsequence_accumulate` and `_substitution_scores`.

## [0.1.8] - 2026-12-23

- threshold=, featurize= with block=, and records work in the facade ([#45](https://github.com/thorwhalen/equate/pull/45))

## 0.1.0 — 2026-10-30

**Structured matchers, round 2** (#18; doc 12 §4, D8). All are new entries at existing seams.

- New quadratic matchers for `equate.align(G1, G2, how=...)`:
  - `'final'`: FINAL-N (Zhang & Tong, KDD 2016), IsoRank's propagation gated by node-attribute agreement (`label=` or `attribute_similarity=`). Core.
  - `'regal'`: REGAL/xNetMF (Heimann et al., CIKM 2018). The nodes of both graphs are embedded jointly from k-hop degree histograms plus labels (Nyström), and nodes are matched by embedding similarity. Core.
  - `'cone'`: CONE-Align (Chen et al., CIKM 2020). Each graph gets its own NetMF embedding; the two spaces are aligned by alternating orthogonal Procrustes with an entropic-OT correspondence, starting from REGAL. Core; `equate.matching.embedding_align.sinkhorn_plan` is the in-house Sinkhorn: log-domain, stopping on the relative marginal violation, and warning if it runs out of iterations. CONE warm-starts its solves.
  - `'gw'`: Gromov-Wasserstein optimal transport on shortest-path distances, fused with `node_affinity` and seeds when given (`equate[ot]`). `.plan` is the transport plan.

  On a relabeled 40-node random graph each recovers at least 95 % of the correspondence (tested), and seeds are kept; REGAL is unsupervised and does not otherwise use them. Node labels may be any hashable, tuples included, and REGAL's memory is n1 × n2.
- `soft_dtw_alignment(a, b, gamma=)` (also `soft_dtw.plan`) is soft-DTW's expected alignment matrix: an element-level soft plan, the gradient of soft-DTW with respect to the step costs. It is checked against finite differences, and it tends to the DTW path as `gamma` goes to 0.
- `subsequence_dtw(..., backend='dtaidistance')` runs `dtaidistance.subsequence`, with the step penalty off and the argmin end point (`best_match()`'s `minlength=2` refuses one-element matches), so it returns the same score and path as the numpy core.
- PLANETALIGN is not wrapped: it is not on PyPI, and the in-house aligners cover its core methods.

**Service hardening** (#23).

- The review queue's margin is computed over each item's *open* candidates: those not rejected for it and not confirmed for another item. The queue and `next_query` now follow the edits instead of asking about one item until every candidate is rejected.
- `MatchService(precedence=('human', 'llm'))` ranks edit sources. A less authoritative edit never overrides a more authoritative decision: an LLM label cannot release a human's confirm. It stays in the log, unapplied. The default is still "latest wins".
- A session is stored as two keys: its immutable `SessionData` (both collections and the score matrix, written once) and its small mutable state (saved on every edit). An edit no longer re-writes the n × m scores. Sessions saved by earlier versions still load and migrate on their next save.
- `Session.version` is checked on save. A save that finds a newer version (another process saved first) raises `SessionConflict`, an HTTP 409, instead of losing that change.
- HTTP handlers are async and run the service in a worker thread, so one long scoring call no longer blocks other requests.
- `LabelResult.applied` says whether a label took effect: `false` when a more authoritative source's decision stands.
- A session's immutable data is cached per process, so a read does not unpickle the scores again. Ids ending in `.data` are reserved. The default in-memory store is per process, so use a shared store with `uvicorn --workers N`.
- Errors map narrowly: an unknown strategy name (the new `equate.registry.UnknownStrategyError`, still a `KeyError`) or a bad value or type is a 422; any other exception is a genuine 500.

**Confidence intervals and GMD** (#25; doc 14 §7.4).

- `benchmark_matcher(..., ci='auto', n_boot=1000)` adds a bootstrap confidence interval to a single-run score. A canonical split runs once, so it has no seed spread, and a 500-pair test set leaves a few points of F1 within noise: WDC Products 80/100 reads `0.628 [0.588, 0.670]`. The bootstrap resamples test *entities*, not pairs, so one entity's pairs succeed or fail together. It is seeded (`ci_seed`), so a report is reproducible. A resample with no predicted or no gold pair is left out of that metric's interval rather than scored as perfect. Resamples are drawn in chunks, so memory stays bounded, and arguments are checked before the matcher runs. `'auto'` gives 95 % for a single run; a level gives every row an interval; `None` turns it off. Intervals are in `BenchmarkRow.ci` and printed by `to_markdown`. `bootstrap_ci(pred, gold, left_entities)` is public.
- `gmd(pred_labels, true_labels, *, merge_cost=unit_cost, split_cost=unit_cost)` is the generalized merge distance of Menestrina, Whang & Garcia-Molina (VLDB 2010): the cost of the splits and merges that turn one clustering into the other, in linear time. Unit costs count operations; `pair_cost` for both equals the pairwise error count (tested on random clusterings); `linear_cost(k1, k2)` is the order-independent family GMD is defined for. Different costs say whether a wrong merge hurts more than a missed one.

**The review UI, served and tested** (#22). `mk_app(service, ui_dir="ui/dist")` (or `python -m equate.service serve ui=ui/dist`) serves the built review UI at `/` with the API under `/api`, from one process and one origin, with no dev server. The API alone is unchanged. The wheel does not ship a prebuilt bundle (build it from a checkout). The UI's tests and build now run in hosted CI on every `ui/**` change, through the wads npm workflow (`.github/workflows/ui-ci.yml`, node 20 and 22, publishing off). `npm run ci-local` runs the same checks locally.

**Tables: `equate.completion` as a facade over the stages** (#13; doc 07 §8, doc 10 §8.7).

- `find_join_keys(left, right)` finds the columns to join on, with no header names needed. Each column becomes its normalized value set (the new `featurize='value_set'`). Columns are compared with the new set comparators `'containment'` (directional), `'jaccard'` and `'overlap'`, and the best are kept with the top-k `CandidateStore`. Results are `ColumnMatch(left, right, score, explanation)`.
- `find_near_duplicate_columns(table)` finds redundant columns in one table.
- `complete_table(target, source)` discovers the key (or takes `on=`) and fills only the target's missing cells. Key election breaks ties toward the column sharing more distinct values. Rows are aligned by an **exact join on normalized keys** (case, spacing, `1.0` = `1`; linear time) first. Only the leftover keys are matched fuzzily (`row_compare='ratio'`, kept at `min_row_score=0.9` or better), and a key tied between two source keys fills nothing. `how='best'` (a lookup, many-to-one) is the default; a matcher name aligns rows one-to-one. Duplicate source keys contribute their first non-missing value. It returns a `Completion` with `.table`, `.as_rows()`, `.key`, `.rows`, `.filled` and `.columns`.
- A table is a column dict, a list of row dicts, or anything DataFrame-like; pandas is not needed. Column names are kept as they are, and pandas `NA`/`NaT` and numpy NaNs count as missing.
- The three are exported at the top level. The pre-redesign `completion` helpers stay importable, `import *` included.
- The README is rewritten front to back, simple examples first: matching, the stages, dedupe and resolve, tables, sequences, graphs, the service, evaluation, the extras table, then the original API (still importable; its similarity scores changed when the default featurizer moved off `grub` in #4) and the worked example. CLAUDE.md and the architecture skill now describe the shipped code.

**Session score floor** (#21). `MatchService.open_session(..., floor=)` (also `POST /sessions`) sets the lowest acceptable score; for a `'minimize'` sense it is the highest acceptable distance. Pairs past it are not candidates: they are never proposed or offered for review, and a reject never pushes an item onto one; the item is left unmatched. It uses the same non-candidate mechanism as rejects and blocking, so the opening assignment is lexicographic: as many acceptable pairs as possible, then the best score. A floor can therefore change the assignment, not just trim it, unlike `match(threshold=)`, which solves first and filters afterwards. The floor also counts as a virtual runner-up in an item's margin, so a lone candidate just past the floor is reviewed first, not last. `SessionView.floor` reports it. The review UI's setup form has a "Minimum score" field. Its numeric fields keep what was typed, read numbers the way Python's `float()` does, and show an inline error instead of snapping an emptied field back to its default.

**Benchmark loaders for the standard suites** (#15; doc 14 §6, §8.3, §8.5).

- `load_benchmark('abt_buy' | 'amazon_google' | 'dblp_acm' | 'wdc_products')` downloads on first use into a store, never the package. The default is a `FileStore` under `$EQUATE_DATA_DIR`, else `$XDG_DATA_HOME/equate/benchmarks`, else `~/.local/share/equate/benchmarks`; any `MutableMapping` (`store=`) works. Every read is checked against a pinned SHA-256, from cache or network, so a corrupted cached copy is fetched again. `download=False` stays offline, `get=` swaps the downloader, and `verify=False` is for a trusted mirror. `FileStore` writes atomically, even with concurrent writers. The stdlib is enough, so the new `equate[benchmarks]` extra is empty for now.
- `abt_buy`, `amazon_google` and `dblp_acm` load the Leipzig originals by default. Those have the complete gold mapping and are CC BY 4.0. `source='deepmatcher'` (named `<suite>_deepmatcher`, so a report never averages the two) loads DeepMatcher's preprocessed tables with its canonical labelled pairs in the new `Benchmark.pairs`; its gold is the labelled positives only (1167 of Amazon-Google's 1300 matches), and `meta['gold']` says so.
- `wdc_products(corner_cases=80|50|20, unseen=0|50|100, dev_size=...)` defaults to 80 % corner cases with every test product unseen. It carries WDC's train/valid/test sets in the new `Benchmark.splits`, with rows shuffled within each part (`seed=`), so the gold is never the diagonal. Publisher record ids are in the new `Benchmark.ids`. In WDC's own 50 %-unseen files, about 375 test offers are byte-identical copies of training or validation offers. `meta['leakage']` counts them, and the loader warns.
- `meta` holds `source`, `license`, `gold`, a `difficulty` sentence (literature context plus the measured value) and a `difficulty_profile`. The profile's `linearity` is the best F1 of a single TF-IDF cosine threshold over all pairs (after Papadakis et al. 2023), cached in the store under a versioned key. It refuses inputs over `max_pairs` (default 10M). Measured: DBLP-ACM 0.92 (easy), Abt-Buy 0.61, Amazon-Google 0.37, WDC 80/100 0.31.
- `benchmark_matcher(..., split='auto' | 'entity' | 'canonical')`. `auto` uses a benchmark's own split when it has one: a single run on the published test set, shown without a `±`. Two benchmarks with the same name are refused, not averaged.
- `match()` and the TF-IDF featurizer now accept records (mappings) and read them through their joined values (`equate.featurize.record_text`, moved from `equate.service`, which still re-exports it). Before, a dict raised `AttributeError`. Any other non-string now raises a clear `TypeError`. It is never stringified, because `str(None)` would make missing values match each other.
- `equate.evaluate.subset_pairs` is public. A network test (`EQUATE_NETWORK_TESTS=1`) checks the real files against the pinned hashes.

**Surfaces: an HTTP service and a review UI** (#12; doc 10 §5, decision D10).

- `equate.service.MatchService` exposes the matching core as JSON-in/JSON-out operations. `match` is stateless and cached by content. A review session (`open_session`) scores the two collections once and keeps each item's top-k candidates. Then `candidates` reads or refreshes an item's top-k, `edit` applies `confirm` / `reject` / `reassign` / `clear` edits and returns the re-optimized assignment plus the items it changed, and `label` records an oracle's verdict and returns the next most uncertain pair (`next_query`). Edits re-solve from the cached scores; they never re-score. A rejected pair becomes a non-candidate, so rejecting every candidate of an item leaves it unmatched rather than making the problem infeasible.
- Every response carries an `Accounting` of calls, seconds and items per tier (`score`, `match`, `candidates`, `reoptimize`); `MatchService(on_cost=...)` is the hook for an external budget. Candidates come with an `Explanation` whose `details['fields']` is a per-field diff (`explain_pair`). Records (dicts) work on every named featurizer and comparator through their joined values (`record_text`).
- Sessions live in any `MutableMapping` (`sessions=`); a session pickles, so a `dol` store persists it. Edits to one session are serialized (a per-session lock), and an edit or a label is atomic: a failed one changes nothing. Each `Edit` records its `source` (`'human'`, `'llm'`, ...).
- `equate.service.mk_app()` mounts the service as an HTTP API with qh. It is the new extra `equate[service]` (qh, uvicorn) and is imported only when used. Run it with `python -m equate.service serve`. A missing session is a 404, and bad input or an unknown strategy is a 422.
- `equate.score_matrix(A, B, ...)` is the scoring half of `match`, now public. `match` itself is unchanged.
- `ui/` is a review UI built with React, zodal and shadcn: a review queue ordered by uncertainty, side-by-side field diffs, optimistic confirm/reject/reassign, and a labelling widget. Its Zod schemas are checked against the Python dataclasses on both sides.

**Graph families** (part of #10; doc 12 §3-4, decision D8): matching for *graphs*, at both arities.

- `equate.align(G1, G2, *, how='isorank', node_affinity=None, seeds=None)` adds the second matcher arity, a **quadratic matcher**. It aligns the *nodes* of two graphs and returns a `Matching` whose `.labeled_pairs()` gives `(G1 node, G2 node)` and whose `.plan` holds the node-pair scores. `'isorank'` is IsoRank in-house: numpy, an optional non-negative prior, and seeds that are kept and propagate. `'rrwm'` is pygmtools' reweighted random walk on the full quadratic affinity (new extra `equate[graph-matching]`; it uses the numpy backend and leaves the global backend alone). Both extract the final 1:1 correspondence with a **flat** matcher (`extract='optimal'` by default, any `resolve_matcher` spec). They live in a new `quadratic_matchers` registry, and the protocol is `equate.base.QuadraticMatcher`.
- `featurize='wl'` is the Weisfeiler-Lehman subtree feature map (`WLFeaturizer`, core). It is a graph kernel used as a featurizer, so `match(graphs_a, graphs_b, featurize='wl')` takes the ordinary indexable cosine route. `featurize='grakel'` exposes any GraKeL kernel as an empirical kernel map (new extra `equate[graph-kernels]`).
- Graphs can be networkx graphs (duck-typed; networkx is not required), `{node: neighbors}` mappings, or adjacency matrices (`equate._graph.as_graph`). Node labels come from `label=`, either an attribute name or a callable.
- Not included: a PLANETALIGN backend (it is not on PyPI), FINAL/REGAL/CONE-Align, and Gromov-Wasserstein in `soft_match`. These are tracked as a follow-up.

**Sequence-alignment comparators** (`equate.compare.sequence`, part of #10; doc 12, decision D8). Matching one level down: each one aligns the *elements* of two sequences, then scores the alignment. They are `direct(h)` comparators, and the collection-level matchers are unchanged.

- `dtw`: exact DTW inside a Sakoe-Chiba band by default (`window=0.1` of the longer series, at least one cell; an int is an inclusive half-width in cells, so `0` means no warping; `None` means unconstrained). It is not FastDTW. Steps can be scalars or vectors, and `local_cost=` accepts any objects. `subsequence_dtw` finds the best sub-span (directional). `soft_dtw` is Cuturi & Blondel's soft-minimum; it is not a distance.
- `needleman_wunsch` (global) and `smith_waterman` (local) align strings or token lists, with `match`/`mismatch`/`gap` scores or a `substitution(x, y)` callable.
- Each comparator returns a float. Its `*_alignment` twin (none for `soft_dtw`, which averages over all paths) (also `dtw.align` and so on) returns the new `Alignment(score, path, sense)` dataclass, which carries the element-level path, with `None` marking a gap.
- The core is pure numpy. `backend='dtaidistance'`/`'tslearn'` (new extra `equate[timeseries]`) and `backend='biopython'` (new extra `equate[bio]`) are drop-in engines, imported only on use.
- **Behaviour change:** `match(..., sense=None)` is the new default and reads the sense from the comparator's declared polarity. Every *distance* comparator passed as `compare=` is now minimized: `'dtw'`, `'levenshtein_distance'`, `'angular'`, `'haversine'`, and a `functools.partial` of any of them. Before, `match(A, B, compare='levenshtein_distance')` silently maximized the distance. The default vector route (no `compare=`) and similarity comparators are unaffected, and an explicit `sense=` still wins. `dedupe` uses the same `polarity_sense` helper.
- A comparator configured through the registry (`resolve_comparator('dtw', window=None)`) keeps its `.meta`.

**`equate.evaluate`**, an evaluation and benchmark harness (#11). It is dependency-light: numpy and scipy, with scikit-learn optional via `equate[eval]`.

- `Scores` is a frozen dataclass: precision, recall, F1 derived from them, and support. Every metric returns it, so F1 never travels alone.
- Pairwise: `pairwise_prf`. Cluster: `bcubed` (the default), `ceaf` (entity or mention; the alignment goes through the `matchers` registry), and `cluster_metrics` (adds ARI, V-measure, homogeneity and completeness, from sklearn when installed and numpy otherwise; the two agree on every non-empty input, and an empty one is vacuously 1.0).
- Granularity is explicit: `pairs_to_labels` (union-find closure), `labels_to_pairs`, and `cross_pairs_to_labels` for two tables.
- Threshold-free and ranking: `pr_auc` (tie-aware average precision), `ranking_metrics` (recall@k, MRR, MAP), and `select_threshold`, kept separate from scoring so it is chosen on validation data.
- Leakage: `entity_split` splits by entity, so test entities are unseen. `assert_no_leakage` is the post-hoc guard.
- Benchmarks: a `benchmarks` registry with a generated `toy_names`, plus `benchmark_matcher`. It scores the test part only, pairwise, and skips with a warning any seed whose test part has no gold pair. It fits a trainable matcher on train and validation only (after asserting no leakage), and reports a wall-clock cost column, the test base rate and the difficulty, with mean ± std over seeds. Loaders for Abt-Buy, Amazon-Google, DBLP-ACM and WDC Products are deferred to #15.
- `blocking_metrics` is re-exported from `equate.block`, the single implementation.

## 0.0.14 — 2026-07-17

Hardening of **blocked (sparse) matching**: a blocker produces a sparse score
matrix whose absent cells are *non-candidates* (holes), not scores of `0`. This
release makes it structurally impossible for a matcher to treat a hole as a real
pair, and fixes a subtler defect where a hole could still be *preferred* over a
real one. See decision register **D11** (`docs/research/11-…`).

### Fixed

- **A blocked cell is never selected.** Every matcher now consumes the score
  matrix through sanctioned worst-casing views and drops any assignment that lands
  on a hole, so a structurally-absent cell can be neither preferred nor assigned —
  even when a full-cardinality solver (LAP / max-weight) is forced onto one. This
  closes a bug class where densifying a sparse matrix before cost conversion
  silently turned holes into real `0` scores.
- **The "optimal" matcher no longer loses to an available all-real matching.** The
  hole penalty was one unit worse than the worst real *cell*, but a matcher
  optimizes a *total*, so the solver would buy a hole to save more elsewhere and
  return a matching with fewer pairs and a worse score than one that was there for
  the taking (the default `how='assign'` matcher could be beaten by `greedy`). The
  penalty is now a big-M. This only affected **unbounded** score comparators
  (e.g. `dot`, which ships with `bounded=False`); `[0, 1]` comparators were safe.
- **`equate.util.maximal_matching` handles sparse input and orientation correctly.**
  It built its graph cell-by-cell (reading a hole as a real `0.0` edge) and unpacked
  networkx's *unordered* edges without orienting them (transposed pairs on
  asymmetric / rectangular input). It now builds edges from candidate cells only and
  orients each `(row, col)` pair.
- **The score matrix accepts every dense array-like and sparse format.** A list of
  rows, or a `coo` / `lil` / `dok` matrix, is normalized once at construction, so
  matchers no longer crash on inputs they used to accept.
- `equate.completion`'s matcher functions are now thin re-exports of the canonical
  `equate.util` ones, instead of drifting verbatim copies that still carried the
  transposed-pair and hole-as-`0` bugs.

### Changed

- **Blocked matching is now lexicographic:** it uses as many real candidate pairs as
  possible, then optimizes the score among those. An absent cell is not a bad option —
  it is *not an option*. Results can differ from earlier releases for blocked inputs
  with unbounded scores.
- **`resolve_matcher(spec)` returns a runner, not `spec` itself.** It previously passed
  a callable through unchanged (`resolve_matcher(f) is f`); it now returns a wrapper
  that enforces the hole-dropping invariant. The wrapper carries the matcher's
  `__name__` / `__doc__`, and the original is recoverable via `__wrapped__`.
- A user-supplied `how=<callable>` matcher receives the raw stored scores again (with
  only holes worst-cased). An interim build rescaled the whole matrix by `-max`, which
  silently changed results for matchers reading absolute score values; that is fixed.

## 0.0.13 and earlier

See the [commit history](https://github.com/thorwhalen/equate/commits/master).
