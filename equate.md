> built 2026-12-23 19:25 UTC from 94dd090 (master) · equate 0.1.7. Details: build_info.json

# index.html.md

# equate

Match things that have no shared identifier: names with typos, product listings from two shops, records from two databases, time series, graphs, the columns of two tables. `equate` decides which items *correspond* and returns those correspondences as scored pairs.

```bash
pip install equate
```

```python
from equate import match

m = match(
    ["apple pie", "banana split", "cherry tart"],
    ["cherry tarte", "aple pie", "banana split"],
)
dict(m.labeled_pairs())
# {'apple pie': 'aple pie', 'banana split': 'banana split', 'cherry tart': 'cherry tarte'}
m.scores  # [0.76, 1.0, 0.84]
```

`match(A, B)` works with no configuration: it featurizes both sides (character n-gram TF-IDF), scores every pair (cosine), and finds the best one-to-one assignment (scipy’s linear assignment). Every step is swappable with one keyword, and nothing heavy is installed unless you ask for it.

## Matching, a stage at a time

Matching factors into three stages: **featurize → compare → match**. Each takes a registered name or any callable.

```python
match(A, B, compare="jaro_winkler")  # score raw pairs with a string comparator instead
match(A, B, featurize="sbert")  # dense embeddings (pip install 'equate[embeddings]')
match(
    A, B, block="sorted_neighborhood"
)  # score only candidate pairs (sparse), for scale
match(A, B, how="greedy")  # or 'assign' (default), 'stable', 'soft'
match(A, B, compare="levenshtein_distance")  # a distance: minimized automatically
```

- **Records work as they are.** A list of dicts is read through its values, so `match(people_a, people_b)` needs no flattening.
- **Results are structured.** A `Matching` iterates as `(i, j)` pairs (`dict(m)` works), and has `.scores`, `.labeled_pairs()` and, for `how='soft'`, the transport `.plan`.
- **Strategies are registries** (`equate.featurizers`, `comparators`, `blockers`, `matchers`, `clusterers`), so a strategy of your own is one `register` call, not a subclass.
- **`equate.score_matrix(A, B, ...)`** gives the scored `ScoreMatrix` without matching, for when you want to match later or several ways.

## Deduplicate one collection, resolve several

Matching two collections is the common case; grouping is the general one. Transitive closure is a choice you make (`cluster='connected_components'` or `'correlation'`), never a side effect.

```python
from equate import dedupe, resolve

dedupe(["Jon Smith", "Jon Smyth", "Kate Doe", "Kate  Doe"], threshold=0.8).groups()
# {0: [0, 1], 1: [2, 3]}
resolve(["Jon Smith", "Kate Doe"], ["John Smith"], ["Kate Do"], threshold=0.8).groups()
# {0: [0, 2], 1: [1, 3]}   (indices into the pooled collections)
```

`equate.cluster.classify` adds a Fellegi-Sunter three-way decision (match / possible / non-match) with unsupervised EM.

## Several sources of the same items: `align_sources` and `fuse`

Several sources often describe the same items, each partially and each with its own errors: a recording’s transcript (good timing, noisy text), the printed list it was read from (exact text, no timing), a scan of that list (exact layout, character errors). `align_sources` decides which records are the same item, and `fuse` merges each item field by field, so each source corrects the others and the places where they disagree are listed for a person to check.

```python
from equate import align_sources, fuse

sheet = [  # the printed list: exact text and translations, no timing; one typo
    {"text": "bonjour", "en": "hello"},
    {"text": "merci beaucoup", "en": "thank you very much"},
    {"text": "au revior", "en": "goodbye"},
    {"text": "s'il vous plait", "en": "please"},
    {"text": "excusez-moi", "en": "excuse me"},
    {"text": "bonne nuit", "en": "good night"},
]
audio = [  # the recording: timed, noisy transcript; two items read swapped, one skipped
    {"text": "bonjour", "start": 0.0},
    {"text": "merci bocou", "start": 1.2},
    {"text": "au revoir", "start": 2.6},
    {"text": "excusez moi", "start": 3.9},
    {"text": "sil vous plait", "start": 5.1},
]
ocr = [  # a scan of the list: character errors
    {"text": "bonjour", "page": 1},
    {"text": "merci beaucoup", "page": 1},
    {"text": "au revoir", "page": 1},
    {"text": "s'il vous p1ait", "page": 1},
    {"text": "excusez-moi", "page": 2},
    {"text": "bonne nuit", "page": 2},
]

aligned = align_sources({"sheet": sheet, "audio": audio, "ocr": ocr})
fused = fuse(aligned, trust={"audio": {"text": 0.3}, "ocr": {"text": 0.8}})

[(item.values["text"], item.values.get("start")) for item in fused]
# [('bonjour', 0.0), ('merci beaucoup', 1.2), ('au revoir', 2.6),
#  ("s'il vous plait", 5.1), ('excusez-moi', 3.9), ('bonne nuit', None)]
[(k, c.field, c.votes[1].value) for k, c in fused.conflicts]
# [(2, 'text', 'au revior'), (3, 'text', "s'il vous p1ait")]
[item.reordered for item in fused], fused[5].missing
# ([False, False, False, True, True, False], ['audio'])
```

The fused list is better than any one source: every text is right (the scan and the recording outvote the sheet’s typo; the sheet outvotes the scan’s `p1ait`), every item read aloud has its time, and the translations and pages come along. The planted errors are what comes out for review: both text disagreements are `conflicts`, the swapped pair is `reordered`, and the skipped item is `missing` its audio.

- **`compare`** says how records are scored: on the string fields they share by default (`ratio`), or `{field: comparator}` with equate’s comparators or your own callables, so domain knowledge (a phonetic reading, a unit normaliser) is injected. A source with fields the others lack is compared on what it shares.
- **`order`**: `'monotone'` (default) is a progressive multiple sequence alignment (Needleman-Wunsch over records), so an item missing from one source is a gap, not a shift, and an item moved up to `window` positions (a local swap) is recovered and flagged; `'free'` is an optimal assignment; or pass your own `gain -> pairs` callable.
- **A group holds at most one record per source**, so segmentation is yours: if one source merges two items into one record, or splits one over two, fix that before aligning.
- **Each group** has its records, pairwise scores and a `margin` (its score minus the best a nearby rival record would get in its place), which is low where the alignment is unsure.
- **`fuse`** takes `trust` per source or per source and field (equal by default), `agree` (when two values count as the same; normalised `==` by default, so give numeric fields such as times a tolerance: `agree={'start': lambda a, b: abs(a - b) < 0.1}`) and `conflict_ratio` (how heavy a losing vote must be to be a conflict). Every value records the source it came from (`item.provenance`).

## Tables: join keys, near-duplicate columns, completion

Columns are objects too. Each is featurized as its set of values and compared by overlap, so no header names are needed.

```python
from equate import find_join_keys, complete_table

orders = {"customer": ["C-001", "C-002", "C-001"], "city": [None, "Lyon", None]}
customers = {"cid": ["C-002", "C-001"], "city": ["Lille", "Paris"]}

find_join_keys(orders, customers)[
    0
]  # ColumnMatch(left='customer', right='cid', score=1.0, ...)
complete_table(orders, customers).table
# {'customer': ['C-001', 'C-002', 'C-001'], 'city': ['Paris', 'Lyon', 'Paris']}
```

`complete_table` discovers the key (directional *containment*: how much of the target column lies in the source’s), aligns rows by fuzzy key matching (so `'c001'` meets `'C-001'`), and fills only the missing cells. `find_near_duplicate_columns(table)` finds redundant columns. Tables are column dicts, lists of row dicts, or anything DataFrame-like.

## Matching sequences: `compare='dtw'` and friends

To match a collection of *sequences* (time series, token lists, DNA), compare each pair by aligning its elements, then match the collections as usual.

```python
from equate import match

A = [[0, 1, 2, 3, 2], [5, 5, 6, 7, 7]]
B = [[5, 6, 6, 7, 7], [0, 1, 1, 2, 3, 2]]
dict(match(A, B, compare="dtw"))  # {0: 1, 1: 0}
```

The comparators are `'dtw'` (exact DTW in a Sakoe-Chiba band), `'subsequence_dtw'`, `'soft_dtw'`, `'needleman_wunsch'` and `'smith_waterman'`. A *distance* comparator such as `'dtw'` is minimized automatically, and `sense=` overrides that. `equate.compare.sequence.dtw.align(a, b)` returns an `Alignment(score, path)` with the element-level correspondence. Faster engines are optional: `pip install 'equate[timeseries]'` / `'equate[bio]'`, then pass `backend=`.

## Matching graphs: `equate.align`

To align the *nodes* of two graphs, use `align`. A node’s match depends on how its neighbours match, so this is a quadratic problem, not a flat one.

```python
from equate import align

G1 = {"a": ["b"], "b": ["a", "c"], "c": ["b"]}
G2 = {"x": ["y"], "y": ["x", "z"], "z": ["y"]}
dict(align(G1, G2).labeled_pairs())  # {'a': 'x', 'b': 'y', 'c': 'z'}
```

The default is IsoRank, built in. Also built in: `how='final'` (IsoRank gated by node attributes, from `label=`), `'regal'` (REGAL/xNetMF structural embeddings) and `'cone'` (CONE-Align: per-graph embeddings aligned by Procrustes and optimal transport). `how='gw'` is Gromov-Wasserstein optimal transport (`equate[ot]`), and `'rrwm'` uses pygmtools (`equate[graph-matching]`). Graphs can be networkx graphs, `{node: neighbours}` mappings, or adjacency matrices. To match collections *of* graphs, use `featurize='wl'` (Weisfeiler-Lehman).

## Reviewing matches: the HTTP service and the review UI

`equate.service.MatchService` exposes matching as JSON-in/JSON-out operations: a stateless `match`, and review *sessions* that score two collections once, then take confirm / reject / reassign edits and active-learning labels, re-solving the assignment from the cached scores after each one.

```python
from equate.service import MatchService

svc = MatchService()
view = svc.open_session(["Jon Smith", "Kate Doe"], ["Kate Do", "John Smith"])
svc.edit(view.session_id, [{"action": "reject", "item": 0, "candidate": 1}])
svc.next_query(view.session_id)  # the pair whose label would help most
```

`pip install 'equate[service]'` adds the HTTP API (built with [qh](https://github.com/i2mint/qh)): `python -m equate.service serve`, then `POST /match`, `POST /sessions`, `GET|POST /sessions/{id}/candidates/{item}`, `POST /sessions/{id}/edits`, `POST /sessions/{id}/label`. `equate.service.mk_app(service)` returns the FastAPI app to mount elsewhere. `python -m equate.service serve ui=ui/dist` also serves the built review UI from the same process. Sessions live in any `MutableMapping` (`MatchService(sessions=...)`), so a `dol` store persists them. Use one when running several server processes (`uvicorn --workers N`): the default in-memory store is per process. `open_session(..., floor=0.5)` sets a score floor: a pair below it is never proposed, so rejecting an item’s only good candidate leaves the item unmatched instead of handing it a poor one.

The review UI (React, [zodal](https://github.com/i2mint/zodal) + shadcn) is in [`ui/`](): a review queue ordered by uncertainty, side-by-side field diffs, confirm / reject / reassign with optimistic updates, and a labelling widget.

## Measuring a matcher: `equate.evaluate`

Dependency-light metrics that return precision **and** recall (a `Scores`), never F1 alone, plus a harness that scores a matcher (pairwise) on unseen-entity splits and reports the cost and base rate next to every number. The standard suites (Abt-Buy, Amazon-Google, DBLP-ACM, WDC Products) are a `load_benchmark` away, below.

```python
from equate.evaluate import pairwise_prf, bcubed, pairs_to_labels, benchmark_matcher

pairwise_prf(predicted_pairs, gold_pairs)  # Scores(precision, recall, f1, support)
bcubed(
    pairs_to_labels(predicted_pairs, n=n),  # B³, the default cluster metric
    pairs_to_labels(gold_pairs, n=n),
)
print(
    benchmark_matcher(on=["toy_names"]).to_markdown()
)  # equate.match, 3 seeds, entity splits
```

A single run (a benchmark’s canonical split) reports a bootstrap confidence interval instead of a seed spread: `F1 0.628 [0.588, 0.670]` on WDC Products, from resampling the test *entities* (`ci='auto'`; pass a level to get it on every row). Also there: `gmd` (generalized merge distance: the cost of the splits and merges between two clusterings, with pluggable costs), `ceaf`, `cluster_metrics` (ARI and V-measure use scikit-learn when installed, numpy otherwise; `pip install 'equate[eval]'`), `blocking_metrics`, `pr_auc`, `ranking_metrics`, `select_threshold` (pass validation data), `entity_split` and `assert_no_leakage`. Benchmarks are a registry (`equate.evaluate.benchmarks`), so a new dataset is a registered loader.

The standard suites download on first use, into `~/.local/share/equate/benchmarks` (or `$EQUATE_DATA_DIR`), never into the package:

```python
from equate.evaluate import benchmark_matcher, load_benchmark

ds = load_benchmark("amazon_google")  # Leipzig original: complete gold, CC BY 4.0
ds.meta["difficulty"]  # literature context + measured linearity
benchmark_matcher(on=["dblp_acm", "wdc_products"]).to_markdown()
```

`abt_buy`, `amazon_google` and `dblp_acm` take `source='leipzig'` (default; the complete gold mapping) or `source='deepmatcher'` (DeepMatcher’s preprocessed tables, with its canonical labelled pairs in `ds.pairs`). `wdc_products` takes `corner_cases=80|50|20`, `unseen=0|50|100` and `dev_size='small'|'medium'|'large'`, defaulting to the hardest generalization variant, and carries WDC’s own train/valid/test split, which `benchmark_matcher` uses (`split='auto'`). Every download is checked against a pinned SHA-256. `meta['difficulty_profile']['linearity']` is the best F1 a single TF-IDF cosine threshold reaches over all pairs: near 1, the benchmark cannot tell matchers apart.

## Optional extras

The core needs only numpy and scipy. Everything heavier is an extra, imported only when used, with an install hint if it is missing:

| Extra                             | Brings                                   | For                                                                   |
|-----------------------------------|------------------------------------------|-----------------------------------------------------------------------|
| `fuzzy`, `phonetic`               | rapidfuzz, jellyfish                     | fast string comparators                                               |
| `embeddings`, `api`               | sentence-transformers; openai, cohere    | dense text featurizers                                                |
| `ann`, `lsh`                      | hnswlib, datasketch                      | blocking at scale                                                     |
| `graph`, `ot`                     | networkx, POT                            | max-weight / Kuhn-Munkres matchers; soft (optimal transport) matching |
| `graph-kernels`, `graph-matching` | grakel, pygmtools                        | graph featurizers and quadratic matchers                              |
| `timeseries`, `bio`               | dtaidistance, tslearn; biopython         | faster sequence-alignment engines                                     |
| `eval`                            | scikit-learn                             | ARI / V-measure (numpy fallback otherwise)                            |
| `active`, `llm`                   | scikit-activeml; openai                  | active learning; LLM re-ranking                                       |
| `service`                         | qh, fastapi, pydantic, uvicorn           | the HTTP service                                                      |
| `benchmarks`                      | (nothing yet)                            | the standard benchmark loaders                                        |
| `grub`, `sklearn`                 | grub; scikit-learn                       | the legacy featurizers of the original API                            |
| `examples`, `dev`                 | pandas, py2store, requests; pytest, ruff | the example scripts; development                                      |

## Design

`equate` owns the orchestration and wraps mature libraries at each stage. The reasoning, and a cited survey of the field behind every decision, is in [`docs/research/`](). Start with [`00-taxonomy-and-terminology.md`]() and the decision register [`11-design-decisions-and-open-questions.md`]().

## The original API

The first versions of `equate` exposed the functions below, and they are all still importable, with the same signatures. One thing changed underneath: the default featurizer is now `equate`’s own character n-gram TF-IDF instead of `grub`’s word TF-IDF (#4), so similarity *scores* differ from older releases, while the matchings in these examples are the same. The redesigned stages are built from the same pieces: `similarity_matrix` is `score_matrix` with the TF-IDF default, and the `equate.util` matchers are now in the `matchers` registry. New code should prefer `match` / `score_matrix`. The old `grub`-based `equate.completion.similarity_matrix` still needs `pip install 'equate[grub]'`.

### Greedy matching with a score function: `match_greedily`

Say you have two sets of strings, and all you do is want to is match each element of the “keys” set to an element of the “values” set (never reusing the same value for a different key), and say you know that a matching value string will differ from its key only by a few characters. In that case just do this:

```python
from equate import match_greedily

keys = ["apple", "banana", "carrot"]
values = ["car", "app", "carob", "cabana"]
dict(match_greedily(keys, values))
# == {'apple': 'app', 'banana': 'cabana', 'carrot': 'carob'}
```

Note that by default, `match_greedily` uses the edit-distance as its `score_func`, and you can specify your own custom `score_func`. But the matching is done “greedily”. This means that at every step, the highest-score value will be taken as the match. Some times this is not ideal (typically, your matches validity will decline along with the number of keys matched).

### A similarity matrix and a matcher: `match_keys_to_values`, `similarity_matrix`

Here’s a more involved entry point:

```python
from equate import match_keys_to_values

keys = ["apple pie", "apple crumble", "banana split"]
values = ["american pie", "big apple", "american girl", "banana republic"]
dict(match_keys_to_values(keys, values))
# == {'apple pie': 'american pie',
# 'apple crumble': 'big apple',
# 'banana split': 'banana republic'}
```

The algorithm that gets you these matches is a bit more involved, and parametrizable. This is how it works.

First, it computes a similarity matrix, and then applies a “matcher” that will search through this similarity matrix for an optimal matching, using any optimal search function you want (and of course, we provide a few standard ones).

The similarity matrix, if full, contains scores for every possible combination of keys and values. You can specify how to compute this similarity matrix, which means that if you don’t want to compute the similarity for every combination, you don’t need to. Usually, your similarity matrix will be a “sparse matrix”, that is, only specify a few non-zero entries.

The default similarity matrix function uses a `obj_to_vect` function along with a vector similarity function `similarty_func` to compute what the `score_func` did in our first `match_greedily` function. By default here, though, `similarity_matrix` will use methods that are more powerful than just an edit-distance. It will learn and use a “TfIdf” vectorization (a.k.a. embedding) and a cosine similarity function. As a result, you should get finer matchings.

```python
from equate import similarity_matrix

keys = ["apple pie", "apple crumble", "banana split"]
values = ["american pie", "big apple", "american girl", "banana republic"]
m = similarity_matrix(keys, values)
m.round(2).tolist()
# == [[0.32, 0.42, 0.01, 0.0], [0.04, 0.35, 0.01, 0.02], [0.03, 0.04, 0.02, 0.44]]
```

The `equate.util` module has a few optimal matching function you can use from there to extract the matching pairs from the matrix. At the time of writing this, we’ve implemented: `greedy_matching`, `hungarian_matching`, `maximal_matching`, `stable_marriage_matching`, and `kuhn_munkres_matching`.

At the time of writing this, the default `matcher` used by `match_keys_to_values` is [hungarian_matching](https://en.wikipedia.org/wiki/Hungarian_algorithm).

## Worked example: in search of an import-to-package name matcher

Here, we’ll go through an actual practical example of when you might want to match things: “Guessing” the pip install name from a pip package name, and other related analyses.

### The problem

Ever got an import error and wondered what the pip install package name was.

Say…

```default
ImportError: No module named skimage
```

But it ain’t `pip install skimage` is it (well, it USED to not to, but you get the point…). What you actually need to do to install (with `pip`) is:

```default
pip install scikit-image
```

I would have guessed that!

So no, it’s annoying. It shouldn’t be allowed. And since it is, there should be an index out there to help out, right?

```default
pip install --just-find-it-for-me skimage
```

Instead of just complaining, I thought I’d throw some code at it. (I’ll still complain though.)

Here’s a solution: Ask the world (of semantic clouds – otherwise known as “Google”) about it…

### A (fun) solution

```python
import requests
import re
from collections import Counter

search_re = re.compile("(?<=pip install\W)[-\w]+")


def pkg_name_options(query):
    r = requests.get(
        "https://www.google.com/search", params={"q": f'python "pip install" {query}'}
    )
    if r.status_code == 200:
        return Counter(
            filter(lambda x: x != query, p.findall(r.content.decode("latin-1")))
        ).most_common()


def best_guess(query):
    t = pkg_name_options(query)
    if t:
        return t[0][0]
```

```python
>>> pkg_name_options('skimage')
[('scikit-image', 5),
 ('-e', 2),
 ('virtualenv', 1),
 ('scikit', 1),
 ('scikit-', 1),
 ('pillow', 1)]
```

```python
>>> best_guess('skimage')
'scikit-image'
```

Yay, it works! With a sample of one! Let’s try two…

```python
>>> pkg_name_options('sklearn')
[('numpy', 3), ('scikit-learn', 2), ('-U', 2), ('scikit-', 1), ('scipy', 1)]
```

Okay, so it already fails.

Sure, I could parse more carefully. I could dig into the webpages and get more scope.

That’d be fun.

But that’s not very nice too Google (and probably is illegal, if anyone cares).

What you’ll find next is an attempt to look at the man in the mirror instead. Looking locally, where the packages actually are: In the site-packages folders…

### Extract, analyze and compare site-packages info names

```python
import pandas as pd
import numpy as np

from equate.examples.site_names import (
    DFLT_SITE_PKG_DIR,
    site_packages_info_df,
    print_n_null_elements_in_each_column_containing_at_least_one,
    Lidx,
)
```

```python
>>> DFLT_SITE_PKG_DIR
'~/.virtualenvs/382/lib/python3.8/site-packages'
```

```python
>>> data = site_packages_info_df()
>>> print(f"{data.shape}")
(303, 8)
>>> data
```

```none
.dataframe tbody tr th {
    vertical-align: top;
}

.dataframe thead th {
    text-align: right;
}
```

```python
>>> print_n_null_elements_in_each_column_containing_at_least_one(data)
most_frequent_record_dirname:	1 null values
first_line_of_top_level_txt:	6 null values
installer:	32 null values
metadata_name:	1 null values
pypi_url_name:	255 null values
```

```python
>>> lidx = Lidx(data)
>>> df = data[lidx.no_nans]
>>> print(f"no nan df: {len(df)=}")
no_nans: 302
equal: 187
dash_underscore_eq: 220
('equal', 'dash_underscore_eq'): 186
```

```python
>>> lidx = Lidx(df)
>>> lidx.print_diagnosis()
no_nans: 302
equal: 187
dash_underscore_eq: 220
('equal', 'dash_underscore_eq'): 186
```

```python
>>> lidx = Lidx(df, 'first_line_of_top_level_txt')
>>> lidx.print_diagnosis()
no_nans: 297
equal: 182
dash_underscore_eq: 214
('equal', 'dash_underscore_eq'): 181
```

```python
>>> t = Lidx(df, 'most_frequent_record_dirname')
>>> tt = Lidx(df, 'first_line_of_top_level_txt')
>>> sum(t.equal | tt.equal)
199
```

```python
>> sum(t.dash_underscore_eq | tt.dash_underscore_eq)
233
```


# api.html.md

# API reference

| [`equate`](_autosummary/equate.html.md#module-equate)   | Tools for matching things: featurize, compare, and match collections of objects.   |
|-------------------------------------------------------------------------|------------------------------------------------------------------------------------|


# _autosummary/equate.html.md

# equate

Tools for matching things: featurize, compare, and match collections of objects.

Matching is fuzzy correspondence, not exact equality (`==` is the degenerate case).
The public surface is being redesigned around the `featurize -> compare -> match`
decomposition; see `docs/research/` and the `equate-dev-architecture` skill. The
foundation contracts live in [`equate.base`](_autosummary/equate.base.html.md#module-equate.base).

### Modules

| [`base`](_autosummary/equate.base.html.md#module-equate.base)               | Foundational contracts and data structures for equate.                                      |
|----------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------|
| [`block`](_autosummary/equate.block.html.md#module-equate.block)             | The block stage (② scalability): candidate generation.                                      |
| [`cluster`](_autosummary/equate.cluster.html.md#module-equate.cluster)         | The resolve/cluster stage (③ grouping): turn pairwise matches into entity groups.           |
| [`compare`](_autosummary/equate.compare.html.md#module-equate.compare)         | The compare stage (②): score how alike two (featurized) items are.                          |
| [`completion`](_autosummary/equate.completion.html.md#module-equate.completion)   | Tabular completion: find join keys, near-duplicate columns, and fill a table from another.  |
| [`evaluate`](_autosummary/equate.evaluate.html.md#module-equate.evaluate)       | Evaluate matchers honestly: metrics, leakage-aware splits, and a benchmark harness.         |
| [`facade`](_autosummary/equate.facade.html.md#module-equate.facade)           | The equate facade: the one-line `match(A, B)` entry point.                                  |
| [`featurize`](_autosummary/equate.featurize.html.md#module-equate.featurize)     | The featurize stage (①): map objects to comparable representations.                         |
| [`fusion`](_autosummary/equate.fusion.html.md#module-equate.fusion)           | Fuse aligned records field by field, weighting sources by trust, and report conflicts.      |
| [`interactive`](_autosummary/equate.interactive.html.md#module-equate.interactive) | The interactive stage: human-in-the-loop review and re-optimization.                        |
| [`matching`](_autosummary/equate.matching.html.md#module-equate.matching)       | The match stage (③): turn a score matrix into a correspondence.                             |
| [`registry`](_autosummary/equate.registry.html.md#module-equate.registry)       | A tiny name-keyed strategy registry with lazy factories (open-closed dispatch).             |
| [`service`](_autosummary/equate.service.html.md#module-equate.service)         | The service layer: equate's matching core as JSON-in/JSON-out operations.                   |
| [`sources`](_autosummary/equate.sources.html.md#module-equate.sources)         | Align several sources of the same items: one group per item, at most one record per source. |
| [`util`](_autosummary/equate.util.html.md#module-equate.util)               | Utils for equate.                                                                           |


# _autosummary/equate.base.html.md

# equate.base

Foundational contracts and data structures for equate.

This module is the stable spine of the matching framework. It defines:

- the four **stage protocols** (`Featurizer`, `Comparator`, `Blocker`,
  `Matcher`) that every strategy satisfies — each is just a callable with a
  documented contract, so a plain lambda qualifies;
- the `ScoreMatrix` that flows from the compare stage to the match stage (the
  single source of truth carrying the scores, their `sense`, and row/col labels);
- the structured result types (`Candidate`, `Matching`, `Explanation`,
  `Partition`) returned at every public boundary — never printouts — so the same
  core dispatches cleanly to a CLI, an HTTP service, and a declarative UI;
- `to_cost` — the single similarity->cost conversion that every cost-minimizing
  matcher routes through, so they can never disagree.

The three-stage decomposition (featurize -> compare -> match/resolve) and the design
decisions realized here are documented in `docs/research/` — start with
`00-taxonomy-and-terminology.md` and the decision register
`11-design-decisions-and-open-questions.md`.

### Module Attributes

| [`Sense`](_autosummary/equate.base.html.md#equate.base.Sense)            | Whether higher scores are better (`'maximize'`, a similarity) or lower scores are better (`'minimize'`, a distance/cost).           |
|-------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------|
| [`Featurizer`](_autosummary/equate.base.html.md#equate.base.Featurizer)       | ① Featurize — map each object to a comparable representation (batched).                                                             |
| [`Comparator`](_autosummary/equate.base.html.md#equate.base.Comparator)       | ② Compare — score how alike two representations are (higher = more alike by the canonical `'maximize'` sense).                      |
| [`Blocker`](_autosummary/equate.base.html.md#equate.base.Blocker)          | yield `(i, j)` index pairs lazily, never a materialized n×m matrix.                                                                 |
| [`Matcher`](_autosummary/equate.base.html.md#equate.base.Matcher)          | ③ Match — turn a score structure into matched `(i, j)` pairs.                                                                       |
| [`QuadraticMatcher`](_autosummary/equate.base.html.md#equate.base.QuadraticMatcher) | align the nodes of **two structured objects** (graphs) — `QuadraticMatcher(G1, G2, *, node_affinity=None, seeds=None) -> Matching`. |

### Functions

| [`scorematrix_matcher`](_autosummary/equate.base.html.md#equate.base.scorematrix_matcher)(fn)      | Mark `fn` as a **ScoreMatrix-native** matcher (`Matcher(ScoreMatrix) -> pairs`).   |
|-------------------------------------------------------------------------------|------------------------------------------------------------------------------------|
| [`to_cost`](_autosummary/equate.base.html.md#equate.base.to_cost)(scores, \*[, sense]) | Convert a score array to a **cost** array for minimization-based matchers.         |

### Classes

| [`FeaturizerMeta`](_autosummary/equate.base.html.md#equate.base.FeaturizerMeta)([output_kinds, normalize, ...])    | Declared properties of a featurizer (decision register D9), so the framework can pick a legal index/metric, auto-apply a required query/passage prefix, refuse a non-commercial model in a commercial context, and offer Matryoshka truncation.   |
|----------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`ComparatorMeta`](_autosummary/equate.base.html.md#equate.base.ComparatorMeta)([polarity, bounded, ...])          | Declared properties of a comparator, so the framework adapts instead of the caller hard-coding conversions (decision register D2/D3/D6).                                                                                                          |
| [`ScoreMatrix`](_autosummary/equate.base.html.md#equate.base.ScoreMatrix)(data[, sense, row_labels, ...])       | Scored candidate structure flowing compare -> match (the SSOT).                                                                                                                                                                                   |
| [`Alignment`](_autosummary/equate.base.html.md#equate.base.Alignment)(score[, path, sense])                   | A structured comparator's score **plus** the internal correspondence behind it.                                                                                                                                                                   |
| [`Explanation`](_autosummary/equate.base.html.md#equate.base.Explanation)([summary, details])                   | Render-agnostic justification for a decision (rules / attributions / diffs).                                                                                                                                                                      |
| [`Candidate`](_autosummary/equate.base.html.md#equate.base.Candidate)(left, right, score[, explanation])      | One scored correspondence between a `left` item and a `right` item.                                                                                                                                                                               |
| [`Matching`](_autosummary/equate.base.html.md#equate.base.Matching)(pairs[, scores, plan, probability, ...]) | Default (hard) matcher output: matched index pairs, with retained scores.                                                                                                                                                                         |
| [`Partition`](_autosummary/equate.base.html.md#equate.base.Partition)(labels)                                 | Clustering / collective output: a map from item index to entity (cluster) id.                                                                                                                                                                     |

### *class* equate.base.Alignment(score, path=None, sense='minimize')

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

A structured comparator’s score **plus** the internal correspondence behind it.

Sequence/structure comparators (DTW, Needleman-Wunsch, Smith-Waterman, …) match
the *sub-parts* of two objects before scoring them — matching, one level down. The
scalar `score` is what the collection-level matcher consumes; `path` keeps the
element-level correspondence for explanation, visualization and element-level
matching (doc `12` §2.6, decision register D8):

- `path`: a tuple of `(i, j)` element-index pairs, in order. A gap is `None` on
  the side that skips (`(i, None)` / `(None, j)`). `None` when the method has no
  single path (soft-DTW averages over all of them) or the backend does not report one.
- `sense`: how to read `score` — `'minimize'` for a dissimilarity (DTW),
  `'maximize'` for an alignment score (Needleman-Wunsch / Smith-Waterman).

`float(alignment)` is its score, so an `Alignment` drops in where a number is
expected.

### equate.base.Blocker

yield `(i, j)` index pairs lazily, never a
materialized n×m matrix. A default `all_pairs` blocker (roadmap #5) will be the
correctness baseline.

* **Type:**
  ② Block — candidate generation

alias of [`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[…], [`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)[[`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)]]

### *class* equate.base.Candidate(left, right, score, explanation=None)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

One scored correspondence between a `left` item and a `right` item.

Iterating a `Candidate` yields `(left, right)`, so a list of candidates is
`dict`-able into a mapping — keeping the “richer iterates as simpler” contract
consistent across the result types.

### equate.base.Comparator

② Compare — score how alike two representations are (higher = more alike by the
canonical `'maximize'` sense).

alias of [`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`Any`](https://docs.python.org/3/library/typing.html#typing.Any), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)], [`float`](https://docs.python.org/3/builtins/functions.html#float)]

### *class* equate.base.ComparatorMeta(polarity='similarity', bounded=False, is_metric=False, is_symmetric=True)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Declared properties of a comparator, so the framework adapts instead of the
caller hard-coding conversions (decision register D2/D3/D6).

- `polarity`: `'similarity'` (higher = more alike) or `'distance'` (lower =
  more alike);
- `bounded`: whether scores lie in a known bounded range (e.g. `[0, 1]`);
- `is_metric`: obeys identity / symmetry / triangle-inequality (cosine does NOT —
  so a triangle-inequality index like a VP/ball tree must not be used on it);
- `is_symmetric`: `g(a, b) == g(b, a)` (Monge-Elkan, containment do NOT — such
  comparators stay directional and are only symmetrized at the matcher boundary).

A comparator can carry this on a `.meta` attribute; the `compare` stage
(roadmap #4) attaches it when registering strategies.

### *class* equate.base.Explanation(summary='', details=dict())

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Render-agnostic justification for a decision (rules / attributions / diffs).

A structured payload, never a printed string, so any UI can render it declaratively.

### equate.base.Featurizer

① Featurize — map each object to a comparable representation (batched). `id` and
any `key=` function (`str.lower`, `operator.attrgetter('name')`) are valid.

alias of [`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)[[`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]], [`Sequence`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Sequence)[[`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]

### *class* equate.base.FeaturizerMeta(output_kinds=('vector',), normalize=False, dim=None, license=None, max_seq_len=None, query_prefix=None, passage_prefix=None, truncatable_to=())

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Declared properties of a featurizer (decision register D9), so the framework
can pick a legal index/metric, auto-apply a required query/passage prefix, refuse a
non-commercial model in a commercial context, and offer Matryoshka truncation.

- `output_kinds`: what the representation is — `'vector'` / `'set'` /
  `'bitstring'` / `'scalar'` / `'structured'` (a multi-functional embedder may
  emit several, e.g. dense + sparse);
- `normalize`: whether output vectors are already L2-normalized;
- `dim` / `max_seq_len`: dimensionality and max input length, when fixed;
- `license`: SPDX/label, so a commercial context can refuse non-commercial models;
- `query_prefix` / `passage_prefix`: instruction prefixes some embedders require
  (e.g. E5’s `"query: "` / `"passage: "`) — a silent-omission footgun;
- `truncatable_to`: Matryoshka dims the embedding can be safely truncated to.

### equate.base.Matcher

③ Match — turn a score structure into matched `(i, j)` pairs. The **native**
contract is `Matcher(ScoreMatrix) -> pairs`: the matcher reads `sense` off the
[`ScoreMatrix`](_autosummary/equate.base.html.md#equate.base.ScoreMatrix) and densifies **only** through its sanctioned views
(`dense_cost` / `dense_similarity` / `candidate_mask` / `stored_entries`), so
the sparse hole-worst-casing can never be bypassed (decision register D11). The
legacy `(scores, *, sense) -> pairs` raw-array contract is still accepted — see
[`scorematrix_matcher()`](_autosummary/equate.base.html.md#equate.base.scorematrix_matcher) and `equate.matching.resolve_matcher`.

alias of [`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[…], [`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)[[`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)]]

### *class* equate.base.Matching(pairs, scores=None, plan=None, probability=None, row_labels=None, col_labels=None)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Default (hard) matcher output: matched index pairs, with retained scores.

Iterating a `Matching` yields `(i, j)` index tuples, so `dict(matching)` and
`list(matching)` work. Richer tiers are *optional attributes* rather than
separate return types: `plan` holds a soft transport plan, `probability` holds
per-pair calibrated match probabilities. `Partition` (clustering) and, later,
`PartitionPosterior` (Bayesian) also iterate as their point-estimate pairs, so a
caller can always `dict(...)` a result regardless of the `how=` strategy.

#### labeled_pairs()

Yield `(row_label, col_label)`, using labels when present, else indices.

### *class* equate.base.Partition(labels)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Clustering / collective output: a map from item index to entity (cluster) id.

Iterating yields the induced within-cluster `(i, j)` pairs (the point estimate),
so a `Partition` is drop-in where matched pairs are expected. This is the
canonical *clustering* output — it subsumes pairwise links, 1:1 assignment and
dedup, and generalizes `match(A, B)` to `resolve(*collections)`.

#### groups()

Return `{cluster_id: [item_index, ...]}`.

* **Return type:**
  [`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)[[`int`](https://docs.python.org/3/builtins/functions.html#int), [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)]

### equate.base.QuadraticMatcher

align the nodes of **two
structured objects** (graphs) — `QuadraticMatcher(G1, G2, *, node_affinity=None,
seeds=None) -> Matching`. Unlike a flat [`Matcher`](_autosummary/equate.base.html.md#equate.base.Matcher) it cannot start from a
precomputed score matrix: it produces the node scores *and* the correspondence
jointly (the cost of `u <-> v` depends on how their neighbors match — a quadratic
assignment problem), reusing a flat matcher as its inner extraction step. See
`equate.matching.quadratic`.

* **Type:**
  ③ Match, the *second arity* (decision register D8)

alias of [`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[…], [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]

### *class* equate.base.ScoreMatrix(data, sense='maximize', row_labels=None, col_labels=None)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Scored candidate structure flowing compare -> match (the SSOT).

`data` is a dense `numpy` array or a `scipy.sparse` matrix of pairwise
scores; `sense` records the polarity (see [`Sense`](_autosummary/equate.base.html.md#equate.base.Sense)); `row_labels` /
`col_labels` name the two collections so a downstream matcher never guesses
orientation or polarity. A sparse `data` is exactly what a blocker produces:
the cells it chose not to score are simply absent.

#### candidate_mask()

Boolean dense mask, `True` exactly on stored (candidate) cells.

A dense matrix has no holes (all `True`); a sparse one marks only the cells the
blocker chose to score, so a matcher can drop any assignment that lands on a hole.

#### *classmethod* coerce(scores, `*`, sense=None)

Return a `ScoreMatrix`, wrapping a raw dense/sparse `scores` if needed.

The single entry point every matcher uses so a raw array *or* a `ScoreMatrix`
both work (back-compat) yet the matcher body only ever touches the sanctioned
views. A `ScoreMatrix` passes through unchanged (a conflicting `sense` is an
error, never a silent override); a raw array is wrapped with `sense` (default
`'maximize'`).

#### dense_cost()

Worst-cased dense **cost** for min-solvers — the sanctioned densify.

Routes through the [`to_cost()`](_autosummary/equate.base.html.md#equate.base.to_cost) SSOT, so a sparse (blocked) matrix has its
structurally-absent cells worst-cased (never cheaper than a real pair). \*\*This
is why a matcher must never `.toarray()` the raw scores and then call\*\*
`to_cost` — that takes the dense branch and silently loses the worst-casing
(the recurring bug class this method exists to make unreachable; D11).

#### dense_similarity()

Worst-cased dense **similarity** (higher = better) for argmax / max-weight.

The negated [`dense_cost()`](_autosummary/equate.base.html.md#equate.base.ScoreMatrix.dense_cost), so it is `sense`-correct for both polarities
and absent cells are strictly the *lowest* value — never argmaxed, never a
preferred edge. Real cells keep their relative order.

#### drop_holes(pairs, `*`, keep=())

Drop any `(i, j)` landing on a non-candidate (absent) cell — the D11 filter.

The single place the hole-dropping invariant lives, so **every** matcher/resolve
path routes its output through it instead of re-implementing the mask filter (the
soft/OT and `reoptimize` paths originally forgot to, and leaked holes). A dense
matrix has no holes (returned unchanged). `keep` is an allow-list of pairs to
retain even if absent — e.g. user-*forced* interactive edges, which are assertions
that override blocking.

#### *property* is_sparse *: [bool](https://docs.python.org/3/builtins/functions.html#bool)*

Whether the underlying `data` is a `scipy.sparse` (blocked) matrix.

#### legacy_view()

Dense array for a *legacy* raw-array matcher: **raw** scores, holes worst-cased.

A legacy matcher may read *absolute* score values (a threshold, a sign test, a
`[0, 1]` assumption), so the stored values are handed over **unchanged** — a dense
matrix, having no holes, is returned exactly as a pre-`ScoreMatrix` matcher used to
receive it. Only the structurally-absent cells of a sparse matrix are rewritten, to a
sentinel strictly worse than any real assignment in this matrix’s own orientation
(`_hole_fill()`), so the D11 guarantee survives the trip through a matcher that
never sees the sparse structure.

Routing this through `dense_similarity()` instead — i.e. `S - S.max()` — would
silently rescale a *hole-free* matrix to be all-nonpositive and break every legacy
matcher that reads absolute scores.

#### restricted(mask)

This matrix as a sparse one storing exactly the cells where `mask` is True.

#### score_at(i, j)

The retained (raw) score at `(i, j)` — for reporting a matched pair.

A matched pair is always a stored cell, so reading the raw value is correct;
this is *not* a densify-then-match path (it never feeds `to_cost`).

* **Return type:**
  [`float`](https://docs.python.org/3/builtins/functions.html#float)

#### stored_entries()

Yield `(i, j, score)` for each candidate cell (every cell if dense).

The sanctioned way to iterate a blocked matrix’s real candidates without
densifying — a sparse matrix yields only its stored cells.

#### to_cost()

back-compat alias for [`dense_cost()`](_autosummary/equate.base.html.md#equate.base.ScoreMatrix.dense_cost).

### equate.base.Sense

Whether higher scores are better (`'maximize'`, a similarity) or lower scores
are better (`'minimize'`, a distance/cost).

alias of [`Literal`](https://docs.python.org/3/library/typing.html#typing.Literal)[‘maximize’, ‘minimize’]

### equate.base.scorematrix_matcher(fn)

Mark `fn` as a **ScoreMatrix-native** matcher (`Matcher(ScoreMatrix) -> pairs`).

`equate.matching.resolve_matcher` hands a marked matcher the [`ScoreMatrix`](_autosummary/equate.base.html.md#equate.base.ScoreMatrix)
itself (so it can worst-case holes via the sanctioned views); an unmarked callable
that declares a `sense` parameter is treated as a *legacy* raw-array matcher and is
handed a pre-worst-cased dense array instead ([`ScoreMatrix.legacy_view()`](_autosummary/equate.base.html.md#equate.base.ScoreMatrix.legacy_view)). This
is the seam that lets the deep contract change stay back-compatible.

### equate.base.to_cost(scores, `*`, sense='maximize')

Convert a score array to a **cost** array for minimization-based matchers.

The single source of truth for the similarity->cost conversion, so every matcher
agrees. Historically the matchers each converted differently (`hungarian` used
`S.max() - S`, `kuhn_munkres` used `-S`, `stable` used `1 - S`) — wrong
for unbounded or non-`[0, 1]` scores. Route every cost-minimizing matcher through
this instead.

- `sense='maximize'` (a *similarity*, higher = better): return the complement to
  the maximum, `S.max() - S` — non-negative (safe for min-weight solvers), and
  for a **fixed-cardinality** assignment it yields the same optimum as `-S`.
- `sense='minimize'` (already a *distance*/cost, lower = better): returned
  unchanged. An edit/DTW/geographic distance is never forced through `1 - S`.

A **sparse** input is treated as blocker output: structurally-absent cells are
*non-candidates* and become a worst-case cost (never preferred over a real pair) —
*not* a score of 0, which would let unscored holes win when stored similarities are
negative. This densifies for correctness; the efficient path that never
materializes the full matrix lands with the blocking / sparse-LAP work (roadmap #6).
Empty inputs return an empty array (an empty collection yields an empty matching).

```pycon
>>> import numpy as np
>>> S = np.array([[0.9, 0.1], [0.2, 0.8]])
>>> to_cost(S).round(2).tolist()
[[0.0, 0.8], [0.7, 0.1]]
>>> to_cost(S, sense='minimize') is S
True
```


# _autosummary/equate.block.html.md

# equate.block

The block stage (② scalability): candidate generation.

A *blocker* is `Callable[(A[, B]), Iterable[(i, j)]]` yielding candidate index pairs
**lazily** — never a materialized matrix. The default [`all_pairs()`](_autosummary/equate.block.html.md#equate.block.all_pairs) is the
correctness baseline (the dense path is a degenerate blocker). Blocking is precisely the
decision to leave most cells of the score matrix uncomputed (decision register D1);
scoring a candidate stream yields a sparse `ScoreMatrix` ([`score_candidates()`](_autosummary/equate.block.html.md#equate.block.score_candidates)).

Select a blocker by name via the [`blockers`](_autosummary/equate.block.html.md#equate.block.blockers) registry or pass a callable. Blocking
quality is measured with [`blocking_metrics()`](_autosummary/equate.block.html.md#equate.block.blocking_metrics) (PC / RR / PQ).

A blocker requests a **self-join** (dedup within one collection, yielding `i < j`) via
the single-argument form `blocker(A)`. The two-argument `blocker(A, B)` is a
cross-join. Self-join is detected by object *identity*, so `blocker(A, A)` is also a
self-join, but `blocker(A, list(A))` — a value-equal *copy* — is a cross-join; use the
single-argument form to be unambiguous.

### Module Attributes

| [`blockers`](_autosummary/equate.block.html.md#equate.block.blockers)   | the block-stage strategy registry (name -> lazy factory)   |
|-------------------------------------------------------------|------------------------------------------------------------|

### Functions

| [`all_pairs`](_autosummary/equate.block.html.md#equate.block.all_pairs)(A[, B])                                 | The correctness-baseline blocker: every pair (dense).                                                                                          |
|----------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------|
| [`resolve_blocker`](_autosummary/equate.block.html.md#equate.block.resolve_blocker)([spec])                           | Resolve `spec` to a blocker `(A[, B]) -> Iterable[(i, j)]`.                                                                                    |
| [`key_blocking`](_autosummary/equate.block.html.md#equate.block.key_blocking)(key_fn)                              | Return a blocker emitting candidate `(i, j)` for items sharing a blocking key.                                                                 |
| [`sorted_neighborhood`](_autosummary/equate.block.html.md#equate.block.sorted_neighborhood)([sort_key, window])           | Sorted-neighborhood blocker: sort items by `sort_key` and emit pairs within a sliding window of `window` neighbours.                           |
| [`first_chars`](_autosummary/equate.block.html.md#equate.block.first_chars)([n, key, lowercase])                  | Key function: the first `n` characters (standard blocking).                                                                                    |
| [`qgram_keys`](_autosummary/equate.block.html.md#equate.block.qgram_keys)([q, key, lowercase])                   | Key function: the set of character q-grams (q-gram / token blocking).                                                                          |
| [`whole_value`](_autosummary/equate.block.html.md#equate.block.whole_value)(\*[, key, lowercase])                 | Key function: the whole (optionally lowercased) value — exact-key blocking.                                                                    |
| [`phonetic_key`](_autosummary/equate.block.html.md#equate.block.phonetic_key)(\*[, algorithm, key])                | Key function: a phonetic code (`soundex` / `metaphone` / `nysiis`) via `jellyfish` — requires `equate[phonetic]`.                              |
| [`blocking_metrics`](_autosummary/equate.block.html.md#equate.block.blocking_metrics)(candidate_pairs, ...[, n_b])     | Return `{pair_completeness, reduction_ratio, pairs_quality, n_candidates}`.                                                                    |
| [`score_candidates`](_autosummary/equate.block.html.md#equate.block.score_candidates)(A, B, candidate_pairs[, ...])    | Score each candidate `(i, j)` pair with `comparator` -> a sparse ScoreMatrix.                                                                  |
| [`brute_knn_blocking`](_autosummary/equate.block.html.md#equate.block.brute_knn_blocking)([featurizer, k])               | Blocker: featurize both sides and emit each A-item's top-`k` nearest B-items by cosine (pure numpy; exact; fine for small/medium collections). |
| [`ann_blocking`](_autosummary/equate.block.html.md#equate.block.ann_blocking)([featurizer, k, ef_construction, m]) | Blocker using an hnswlib approximate-NN cosine index — requires `equate[ann]`.                                                                 |
| [`minhash_lsh_blocking`](_autosummary/equate.block.html.md#equate.block.minhash_lsh_blocking)([tokenize, threshold, ...])  | Blocker: MinHash-LSH over token sets; emit candidate pairs whose estimated Jaccard similarity is at least `threshold`.                         |

### equate.block.all_pairs(A, B=None)

The correctness-baseline blocker: every pair (dense). A self-join yields `i < j`.

```pycon
>>> list(all_pairs(['a', 'b'], ['x', 'y']))
[(0, 0), (0, 1), (1, 0), (1, 1)]
>>> list(all_pairs(['a', 'b', 'c']))          # self-join: i < j
[(0, 1), (0, 2), (1, 2)]
```

### equate.block.ann_blocking(featurizer='tfidf', `*`, k=5, ef_construction=200, m=16)

Blocker using an hnswlib approximate-NN cosine index — requires `equate[ann]`.

### equate.block.blockers *= <equate.registry.Registry object>*

the block-stage strategy registry (name -> lazy factory)

### equate.block.blocking_metrics(candidate_pairs, true_pairs, `*`, n_a, n_b=None)

Return `{pair_completeness, reduction_ratio, pairs_quality, n_candidates}`.

- **pair_completeness (PC)** = `|candidates ∩ true| / |true|` — blocking *recall*
  (upper-bounds end-to-end recall);
- **reduction_ratio (RR)** = `1 - |candidates| / |all pairs|` — how much blocking pruned;
- **pairs_quality (PQ)** = `|candidates ∩ true| / |candidates|` — blocking *precision*.

`n_b=None` means a self-join (dedup) over `n_a` items, so
`|all pairs| = n_a*(n_a-1)/2`; otherwise `|all pairs| = n_a*n_b`. For a self-join,
pairs are canonicalized to unordered `(min, max)` so orientation doesn’t matter and
`(i, j)` / `(j, i)` count once. Empty `true_pairs` yields `pair_completeness=1.0`
(vacuously perfect recall); `reduction_ratio` is clamped to `[0, 1]`.

```pycon
>>> m = blocking_metrics([(0, 0), (1, 1)], [(0, 0), (1, 1), (2, 2)], n_a=3, n_b=3)
>>> round(m['pair_completeness'], 2), round(m['pairs_quality'], 2)
(0.67, 1.0)
```

### equate.block.brute_knn_blocking(featurizer='tfidf', `*`, k=5)

Blocker: featurize both sides and emit each A-item’s top-`k` nearest B-items by
cosine (pure numpy; exact; fine for small/medium collections). A self-join excludes
the trivial self-match *before* ranking (so ties among duplicates can’t over-produce)
and emits each pair once as `(i, j)` with `i < j`.

### equate.block.first_chars(n=1, \*, key=<class 'str'>, lowercase=True)

Key function: the first `n` characters (standard blocking).

### equate.block.key_blocking(key_fn)

Return a blocker emitting candidate `(i, j)` for items sharing a blocking key.

`key_fn` maps an item to an *iterable of keys* (an item may land in several blocks
— token/q-gram blocking). Cross-collection `blocker(A, B)` yields `(i, j)` with
`i` indexing `A` and `j` indexing `B`; a self-join `blocker(A)` (dedup)
yields each `i < j` pair once. Lazy: candidate pairs are generated, never a matrix.

### equate.block.minhash_lsh_blocking(tokenize=<function \_default_tokenize>, \*, threshold=0.5, num_perm=128)

Blocker: MinHash-LSH over token sets; emit candidate pairs whose estimated Jaccard
similarity is at least `threshold`. Requires `equate[lsh]`.

### equate.block.phonetic_key(\*, algorithm='soundex', key=<class 'str'>)

Key function: a phonetic code (`soundex` / `metaphone` / `nysiis`) via
`jellyfish` — requires `equate[phonetic]`.

### equate.block.qgram_keys(q=2, \*, key=<class 'str'>, lowercase=True)

Key function: the set of character q-grams (q-gram / token blocking).

### equate.block.resolve_blocker(spec=None, \*\*config)

Resolve `spec` to a blocker `(A[, B]) -> Iterable[(i, j)]`.

- `None` -> [`all_pairs()`](_autosummary/equate.block.html.md#equate.block.all_pairs) (the dense baseline);
- a registered name (`str`) -> built via its factory (`**config` forwarded);
- a callable -> returned as-is.

### equate.block.score_candidates(A, B, candidate_pairs, comparator='ratio', `*`, sense='maximize')

Score each candidate `(i, j)` pair with `comparator` -> a sparse ScoreMatrix.

`comparator` is a pairwise comparator (a registered name or a callable). Duplicate
candidate pairs are collapsed (scored once) so a sparse matrix never sums them.

### equate.block.sorted_neighborhood(sort_key=<class 'str'>, \*, window=3)

Sorted-neighborhood blocker: sort items by `sort_key` and emit pairs within a
sliding window of `window` neighbours. Robust to the key-equality brittleness of
standard blocking.

### equate.block.whole_value(\*, key=<class 'str'>, lowercase=True)

Key function: the whole (optionally lowercased) value — exact-key blocking.

### Modules

| [`metablock`](_autosummary/equate.block.metablock.html.md#module-equate.block.metablock)   | Meta-blocking (stage ②): refine a candidate set to raise precision without losing much recall — deduplicate pairs and prune those touching over-connected (uninformative) items.   |
|--------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`ann`](_autosummary/equate.block.ann.html.md#module-equate.block.ann)               | ANN / dense-vector blocking: candidate generation by nearest-neighbour search.                                                                                                     |
| [`keyed`](_autosummary/equate.block.keyed.html.md#module-equate.block.keyed)           | Keyed blocking (stage ② scalability): emit candidate pairs that share a blocking key.                                                                                              |
| [`lsh`](_autosummary/equate.block.lsh.html.md#module-equate.block.lsh)               | MinHash-LSH blocking for set/token (Jaccard) similarity — requires `equate[lsh]` (datasketch).                                                                                     |
| [`metrics`](_autosummary/equate.block.metrics.html.md#module-equate.block.metrics)       | Blocking evaluation metrics (stage ②): quantify the recall/efficiency trade-off of a candidate set.                                                                                |
| [`score`](_autosummary/equate.block.score.html.md#module-equate.block.score)           | Score only the blocker's candidate pairs into a sparse ScoreMatrix (decision D1).                                                                                                  |


# _autosummary/equate.block.metablock.html.md

# equate.block.metablock

Meta-blocking (stage ②): refine a candidate set to raise precision without losing
much recall — deduplicate pairs and prune those touching over-connected (uninformative)
items. A modular `refine(candidates) -> candidates` post-processor keeps recall-first
blocking cheap and precision recovery optional (doc 02-blocking).

### Functions

| [`dedupe_pairs`](_autosummary/equate.block.metablock.html.md#equate.block.metablock.dedupe_pairs)(candidate_pairs)                   | Yield unique candidate pairs, order-preserving.                                                                                                            |
|--------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`prune_frequent`](_autosummary/equate.block.metablock.html.md#equate.block.metablock.prune_frequent)(candidate_pairs, \*, max_degree) | Drop candidate pairs touching an item that appears in more than `max_degree` candidates (block-filtering: over-connected items are usually uninformative). |

### equate.block.metablock.dedupe_pairs(candidate_pairs)

Yield unique candidate pairs, order-preserving.

### equate.block.metablock.prune_frequent(candidate_pairs, `*`, max_degree, self_join=False)

Drop candidate pairs touching an item that appears in more than `max_degree`
candidates (block-filtering: over-connected items are usually uninformative).

Materializes the candidate set (a degree count needs a full pass). For a
`self_join` (`i` and `j` index the same collection), degree is counted per item
so left- and right-slot appearances of the same item are combined.


# _autosummary/equate.block.ann.html.md

# equate.block.ann

ANN / dense-vector blocking: candidate generation by nearest-neighbour search.

A brute-force k-NN (pure numpy, core) is the exact correctness baseline; hnswlib gives a
fast approximate index behind `equate[ann]`. Both featurize the objects and return each
A-item’s nearest B-items. Reusing the *same* embedder for blocking and scoring is the
cheap default; measure PC/RR/PQ to check it isn’t capping recall (decision register D6).

### Functions

| [`brute_knn_blocking`](_autosummary/equate.block.ann.html.md#equate.block.ann.brute_knn_blocking)([featurizer, k])               | Blocker: featurize both sides and emit each A-item's top-`k` nearest B-items by cosine (pure numpy; exact; fine for small/medium collections).   |
|----------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------|
| [`ann_blocking`](_autosummary/equate.block.ann.html.md#equate.block.ann.ann_blocking)([featurizer, k, ef_construction, m]) | Blocker using an hnswlib approximate-NN cosine index — requires `equate[ann]`.                                                                   |

### equate.block.ann.ann_blocking(featurizer='tfidf', `*`, k=5, ef_construction=200, m=16)

Blocker using an hnswlib approximate-NN cosine index — requires `equate[ann]`.

### equate.block.ann.brute_knn_blocking(featurizer='tfidf', `*`, k=5)

Blocker: featurize both sides and emit each A-item’s top-`k` nearest B-items by
cosine (pure numpy; exact; fine for small/medium collections). A self-join excludes
the trivial self-match *before* ranking (so ties among duplicates can’t over-produce)
and emits each pair once as `(i, j)` with `i < j`.


# _autosummary/equate.block.keyed.html.md

# equate.block.keyed

Keyed blocking (stage ② scalability): emit candidate pairs that share a blocking key.

A *blocker* proposes which pairs are worth scoring, avoiding the O(n\*m) all-pairs
blow-up — equivalently, it decides which cells of the score matrix to leave uncomputed
(decision register D1). Keyed blocking groups items by a cheap key (or several keys per
item, e.g. token / q-gram blocking) and emits the within-group pairs. Standard, token,
q-gram, and phonetic blocking are all *one* algorithm parameterized by the key function.

### Functions

| [`key_blocking`](_autosummary/equate.block.keyed.html.md#equate.block.keyed.key_blocking)(key_fn)                    | Return a blocker emitting candidate `(i, j)` for items sharing a blocking key.                                       |
|------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------|
| [`sorted_neighborhood`](_autosummary/equate.block.keyed.html.md#equate.block.keyed.sorted_neighborhood)([sort_key, window]) | Sorted-neighborhood blocker: sort items by `sort_key` and emit pairs within a sliding window of `window` neighbours. |
| [`first_chars`](_autosummary/equate.block.keyed.html.md#equate.block.keyed.first_chars)([n, key, lowercase])        | Key function: the first `n` characters (standard blocking).                                                          |
| [`qgram_keys`](_autosummary/equate.block.keyed.html.md#equate.block.keyed.qgram_keys)([q, key, lowercase])         | Key function: the set of character q-grams (q-gram / token blocking).                                                |
| [`whole_value`](_autosummary/equate.block.keyed.html.md#equate.block.keyed.whole_value)(\*[, key, lowercase])       | Key function: the whole (optionally lowercased) value — exact-key blocking.                                          |
| [`phonetic_key`](_autosummary/equate.block.keyed.html.md#equate.block.keyed.phonetic_key)(\*[, algorithm, key])      | Key function: a phonetic code (`soundex` / `metaphone` / `nysiis`) via `jellyfish` — requires `equate[phonetic]`.    |

### equate.block.keyed.first_chars(n=1, \*, key=<class 'str'>, lowercase=True)

Key function: the first `n` characters (standard blocking).

### equate.block.keyed.key_blocking(key_fn)

Return a blocker emitting candidate `(i, j)` for items sharing a blocking key.

`key_fn` maps an item to an *iterable of keys* (an item may land in several blocks
— token/q-gram blocking). Cross-collection `blocker(A, B)` yields `(i, j)` with
`i` indexing `A` and `j` indexing `B`; a self-join `blocker(A)` (dedup)
yields each `i < j` pair once. Lazy: candidate pairs are generated, never a matrix.

### equate.block.keyed.phonetic_key(\*, algorithm='soundex', key=<class 'str'>)

Key function: a phonetic code (`soundex` / `metaphone` / `nysiis`) via
`jellyfish` — requires `equate[phonetic]`.

### equate.block.keyed.qgram_keys(q=2, \*, key=<class 'str'>, lowercase=True)

Key function: the set of character q-grams (q-gram / token blocking).

### equate.block.keyed.sorted_neighborhood(sort_key=<class 'str'>, \*, window=3)

Sorted-neighborhood blocker: sort items by `sort_key` and emit pairs within a
sliding window of `window` neighbours. Robust to the key-equality brittleness of
standard blocking.

### equate.block.keyed.whole_value(\*, key=<class 'str'>, lowercase=True)

Key function: the whole (optionally lowercased) value — exact-key blocking.


# _autosummary/equate.block.lsh.html.md

# equate.block.lsh

MinHash-LSH blocking for set/token (Jaccard) similarity — requires `equate[lsh]`
(datasketch). Emits pairs whose estimated Jaccard similarity clears a threshold, without
comparing all pairs.

### Functions

| [`minhash_lsh_blocking`](_autosummary/equate.block.lsh.html.md#equate.block.lsh.minhash_lsh_blocking)([tokenize, threshold, ...])   | Blocker: MinHash-LSH over token sets; emit candidate pairs whose estimated Jaccard similarity is at least `threshold`.   |
|-----------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------|

### equate.block.lsh.minhash_lsh_blocking(tokenize=<function \_default_tokenize>, \*, threshold=0.5, num_perm=128)

Blocker: MinHash-LSH over token sets; emit candidate pairs whose estimated Jaccard
similarity is at least `threshold`. Requires `equate[lsh]`.


# _autosummary/equate.block.metrics.html.md

# equate.block.metrics

Blocking evaluation metrics (stage ②): quantify the recall/efficiency trade-off of a
candidate set. Pair completeness (blocking recall) upper-bounds the whole system’s
recall, so it is the metric to protect (doc 02-blocking).

### Functions

| [`blocking_metrics`](_autosummary/equate.block.metrics.html.md#equate.block.metrics.blocking_metrics)(candidate_pairs, ...[, n_b])   | Return `{pair_completeness, reduction_ratio, pairs_quality, n_candidates}`.   |
|--------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------|

### equate.block.metrics.blocking_metrics(candidate_pairs, true_pairs, `*`, n_a, n_b=None)

Return `{pair_completeness, reduction_ratio, pairs_quality, n_candidates}`.

- **pair_completeness (PC)** = `|candidates ∩ true| / |true|` — blocking *recall*
  (upper-bounds end-to-end recall);
- **reduction_ratio (RR)** = `1 - |candidates| / |all pairs|` — how much blocking pruned;
- **pairs_quality (PQ)** = `|candidates ∩ true| / |candidates|` — blocking *precision*.

`n_b=None` means a self-join (dedup) over `n_a` items, so
`|all pairs| = n_a*(n_a-1)/2`; otherwise `|all pairs| = n_a*n_b`. For a self-join,
pairs are canonicalized to unordered `(min, max)` so orientation doesn’t matter and
`(i, j)` / `(j, i)` count once. Empty `true_pairs` yields `pair_completeness=1.0`
(vacuously perfect recall); `reduction_ratio` is clamped to `[0, 1]`.

```pycon
>>> m = blocking_metrics([(0, 0), (1, 1)], [(0, 0), (1, 1), (2, 2)], n_a=3, n_b=3)
>>> round(m['pair_completeness'], 2), round(m['pairs_quality'], 2)
(0.67, 1.0)
```


# _autosummary/equate.block.score.html.md

# equate.block.score

Score only the blocker’s candidate pairs into a sparse ScoreMatrix (decision D1).

This is the seam where block → compare → match meet: the blocker’s lazy candidate stream
is scored pairwise into a sparse matrix (the compare→match SSOT), with the cells the
blocker skipped left structurally absent (a non-candidate, which the matcher treats as
worst-case — see [`equate.base.to_cost()`](_autosummary/equate.base.html.md#equate.base.to_cost)).

### Functions

| [`score_candidates`](_autosummary/equate.block.score.html.md#equate.block.score.score_candidates)(A, B, candidate_pairs[, ...])   | Score each candidate `(i, j)` pair with `comparator` -> a sparse ScoreMatrix.   |
|---------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------|

### equate.block.score.score_candidates(A, B, candidate_pairs, comparator='ratio', `*`, sense='maximize')

Score each candidate `(i, j)` pair with `comparator` -> a sparse ScoreMatrix.

`comparator` is a pairwise comparator (a registered name or a callable). Duplicate
candidate pairs are collapsed (scored once) so a sparse matrix never sums them.


# _autosummary/equate.cluster.html.md

# equate.cluster

The resolve/cluster stage (③ grouping): turn pairwise matches into entity groups.

Grading the comparison breaks transitivity (`a≈b` and `b≈c` need not imply `a≈c`),
so recovering *groups* from pairwise links is an explicit, swappable choice — never
hard-wired into the matcher (decision register D4, and the equivalence-relation framing in
`00-taxonomy`). `connected_components` (transitive closure via union-find) is the cheap
default; `correlation_clustering` is the robust alternative that tolerates a few
disagreements rather than collapsing two entities on one spurious edge. The output is a
[`equate.base.Partition`](_autosummary/equate.base.html.md#equate.base.Partition); [`canonicalize()`](_autosummary/equate.cluster.html.md#equate.cluster.canonicalize) merges each group into a golden record.

### Module Attributes

| [`clusterers`](_autosummary/equate.cluster.html.md#equate.cluster.clusterers)   | the resolve/cluster strategy registry — a clusterer is `(scored_pairs, n, *, threshold) -> Partition`.   |
|---------------------------------------------------------------|----------------------------------------------------------------------------------------------------------|

### Functions

| [`resolve_clusterer`](_autosummary/equate.cluster.html.md#equate.cluster.resolve_clusterer)([spec])                          | Resolve `spec` to a clusterer `(scored_pairs, n, *, threshold, sense) -> Partition`.   |
|-----------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------|
| [`connected_components`](_autosummary/equate.cluster.html.md#equate.cluster.connected_components)(pairs, n, \*[, ...])          | Partition `n` items into connected components of the match graph (union-find).         |
| [`correlation_clustering`](_autosummary/equate.cluster.html.md#equate.cluster.correlation_clustering)(scored_pairs, n, \*[, ...]) | Cluster `n` items to minimize disagreements (the greedy Pivot algorithm).              |
| [`canonicalize`](_autosummary/equate.cluster.html.md#equate.cluster.canonicalize)(partition, records, \*[, policy])     | Merge each cluster of `partition` into one golden record from `records`.               |

### equate.cluster.canonicalize(partition, records, `*`, policy='most_complete')

Merge each cluster of `partition` into one golden record from `records`.

`policy`: `'first'` (keep the first member), `'most_complete'` (fewest missing
fields, the default; ties keep the first member), or `'majority'` (per-field majority
vote for mapping records, or a value vote for scalar records; unhashable values fall
back to the first). Returns `{cluster_id: golden_record}`.

### equate.cluster.clusterers *= <equate.registry.Registry object>*

the resolve/cluster strategy registry — a clusterer is
`(scored_pairs, n, *, threshold) -> Partition`.

### equate.cluster.connected_components(pairs, n, `*`, threshold=None, sense='maximize')

Partition `n` items into connected components of the match graph (union-find).

Accepts either 2-tuple edges `(i, j)` or 3-tuple scored edges `(i, j, score)` — in
the latter case only edges passing `threshold` (sense-aware) are used — so it serves
both as the low-level primitive and as a clusterer via [`resolve_clusterer()`](_autosummary/equate.cluster.html.md#equate.cluster.resolve_clusterer). This
is the *transitive closure* of the links: fragile by design (one spurious edge merges
two entities). Use [`correlation_clustering()`](_autosummary/equate.cluster.html.md#equate.cluster.correlation_clustering) when that matters.

```pycon
>>> connected_components([(0, 2), (1, 3)], 5).groups()
{0: [0, 2], 1: [1, 3], 2: [4]}
```

### equate.cluster.correlation_clustering(scored_pairs, n, `*`, threshold=0.0, sense='maximize')

Cluster `n` items to minimize disagreements (the greedy Pivot algorithm).

`scored_pairs` is an iterable of `(i, j, score)`; an edge is *positive* when its
score passes `threshold` (sense-aware: `>=` for `'maximize'`, `<=` for
`'minimize'`). Pivot processes items in **index order** (deterministic — note the
randomized-Pivot 3-approximation bound holds only in expectation over a random pivot),
clustering each still-unclustered item with its still-unclustered positive neighbours.
Unlike connected-components it does not chain transitively, so a single stray edge
cannot collapse two clusters.

### equate.cluster.resolve_clusterer(spec='connected_components')

Resolve `spec` to a clusterer `(scored_pairs, n, *, threshold, sense) -> Partition`.

### Modules

| [`classify`](_autosummary/equate.cluster.classify.html.md#module-equate.cluster.classify)   | Classification (the optional decide stage): map a comparison score to a decision.   |
|--------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------|


# _autosummary/equate.cluster.classify.html.md

# equate.cluster.classify

Classification (the optional decide stage): map a comparison score to a decision.

The Fellegi-Sunter model turns per-field agreement into a match *weight* (log-odds; the
combiner lives in [`equate.compare.vectorize`](_autosummary/equate.compare.vectorize.html.md#module-equate.compare.vectorize), decision register D5) and then a
*three-way* decision — match / possible-match / non-match — via two thresholds. The
possible-match band is the abstain region that feeds human review (roadmap #9). The m- and
u-probabilities can come from labels or be estimated unsupervised by EM here. The default
matching path stays score-only; classification is opt-in.

### Functions

| [`classify`](_autosummary/equate.cluster.classify.html.md#equate.cluster.classify.classify)(weight, \*, lower, upper)            | Three-way Fellegi-Sunter decision from a match `weight` and two thresholds.       |
|------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------|
| [`estimate_mu_em`](_autosummary/equate.cluster.classify.html.md#equate.cluster.classify.estimate_mu_em)(comparison_vectors, \*[, ...]) | Unsupervised EM estimate of per-field m- and u-probabilities (a 2-class mixture). |

### equate.cluster.classify.classify(weight, `*`, lower, upper)

Three-way Fellegi-Sunter decision from a match `weight` and two thresholds.

`weight >= upper` -> `'match'`; `weight <= lower` -> `'non_match'`; between ->
`'possible_match'` (the clerical-review / abstain band). Requires `lower <= upper`.

```pycon
>>> [classify(w, lower=-1.0, upper=1.0) for w in (2.0, 0.0, -3.0)]
['match', 'possible_match', 'non_match']
```

### equate.cluster.classify.estimate_mu_em(comparison_vectors, `*`, iters=50, agree_threshold=0.5, eps=1e-06)

Unsupervised EM estimate of per-field m- and u-probabilities (a 2-class mixture).

`comparison_vectors` is an iterable of `{field: agreement}` (agreement in [0, 1]);
each is binarized at `agree_threshold`. A field *missing* from a record contributes
no evidence for that record (it is skipped, not treated as a disagreement). Returns
`(m_probs, u_probs)` dicts suitable for [`equate.compare.vectorize.fellegi_sunter()`](_autosummary/equate.compare.vectorize.html.md#equate.compare.vectorize.fellegi_sunter);
m > u for a discriminating field when the data has genuine match/non-match structure.


# _autosummary/equate.compare.html.md

# equate.compare

The compare stage (②): score how alike two (featurized) items are.

There are two routes (decision register / doc 00-taxonomy):

- **featurize-then-compare** ([`featurized()`](_autosummary/equate.compare.html.md#equate.compare.featurized)) — an *indexable* vector metric over
  independent representations (what the legacy `similarity_matrix` does); only this
  route can drive an ANN/LSH index;
- **direct pairwise compare** ([`direct()`](_autosummary/equate.compare.html.md#equate.compare.direct)) — an *opaque* scorer `h(a, b) -> float`
  (edit distance, a cross-encoder/LLM); it can only re-rank a candidate set.

Pairwise comparators are `(a, b) -> float` callables; select one by name via the
[`comparators`](_autosummary/equate.compare.html.md#equate.compare.comparators) registry or pass a callable. Each carries a
[`equate.base.ComparatorMeta`](_autosummary/equate.base.html.md#equate.base.ComparatorMeta) (polarity / bounded / is_metric / is_symmetric) so
the framework adapts — never treating a non-metric as a metric, keeping directional
comparators (Monge-Elkan, containment) directional until the matcher boundary (D3).

### Module Attributes

| [`comparators`](_autosummary/equate.compare.html.md#equate.compare.comparators)   | the compare-stage strategy registry (name -> lazy factory)   |
|----------------------------------------------------------------|--------------------------------------------------------------|

### Functions

| [`resolve_comparator`](_autosummary/equate.compare.html.md#equate.compare.resolve_comparator)(spec, \*\*config)           | Resolve `spec` to a pairwise comparator.                                                                                             |
|-------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------|
| [`direct`](_autosummary/equate.compare.html.md#equate.compare.direct)(h, \*[, meta])                          | Wrap an opaque pairwise scorer `h(a, b) -> float` into a score-matrix builder `build(A, B) -> ndarray`.                              |
| [`polarity_sense`](_autosummary/equate.compare.html.md#equate.compare.polarity_sense)(comparator, \*[, default])      | The score `sense` a comparator's declared polarity implies.                                                                          |
| [`featurized`](_autosummary/equate.compare.html.md#equate.compare.featurized)([featurizer, metric, meta])         | Build a score-matrix builder that featurizes both collections then applies a vector `metric` (default cosine over the two matrices). |
| [`comparison_vector`](_autosummary/equate.compare.html.md#equate.compare.comparison_vector)(a, b, field_comparators, \*) | Return `{field: comparator(a[field], b[field])}` for each field comparator.                                                          |
| [`weighted_sum`](_autosummary/equate.compare.html.md#equate.compare.weighted_sum)([weights])                        | Combiner: weighted sum of a comparison vector (default weight 1.0 per field).                                                        |
| [`mean`](_autosummary/equate.compare.html.md#equate.compare.mean)(cv)                                       | Combiner: arithmetic mean of a comparison vector.                                                                                    |
| [`max_combiner`](_autosummary/equate.compare.html.md#equate.compare.max_combiner)(cv)                               | Combiner: maximum field score in a comparison vector.                                                                                |
| [`fellegi_sunter`](_autosummary/equate.compare.html.md#equate.compare.fellegi_sunter)(m_probs, u_probs, \*[, eps])    | Fellegi-Sunter combiner (decision register D5): sum of per-field match weights.                                                      |
| [`threshold`](_autosummary/equate.compare.html.md#equate.compare.threshold)(t, \*[, hard])                       | Return a calibrator: `hard` -> boolean `score >= t`; else pass the score through.                                                    |
| [`platt`](_autosummary/equate.compare.html.md#equate.compare.platt)(scores, labels)                          | Fit Platt scaling (logistic regression on 1-D scores) -> `P(match)`.                                                                 |
| [`isotonic`](_autosummary/equate.compare.html.md#equate.compare.isotonic)(scores, labels)                       | Fit isotonic regression -> a monotone calibrated probability.                                                                        |

### equate.compare.comparators *= <equate.registry.Registry object>*

the compare-stage strategy registry (name -> lazy factory)

### equate.compare.comparison_vector(a, b, field_comparators, `*`, missing=0.0)

Return `{field: comparator(a[field], b[field])}` for each field comparator.

`field_comparators` maps a field name to a pairwise comparator; records may be
mappings or objects (attribute access). A field whose value is *missing* (`None`)
in either record scores `missing` (default 0.0) rather than being passed to the
comparator — many comparators (edit distance, ratio) raise on `None`. With
`missing=None` such a field is reported as `None`, so a caller can leave it out.

```pycon
>>> from equate.compare.string import levenshtein
>>> cv = comparison_vector({'name': 'jon'}, {'name': 'john'}, {'name': levenshtein})
>>> round(cv['name'], 2)
0.75
```

### equate.compare.direct(h, `*`, meta=None)

Wrap an opaque pairwise scorer `h(a, b) -> float` into a score-matrix builder
`build(A, B) -> ndarray`. Marked **not indexable** — usable only to re-rank a
candidate set, never to drive an ANN/LSH index.

### equate.compare.featurized(featurizer='tfidf', metric=None, `*`, meta=None)

Build a score-matrix builder that featurizes both collections then applies a
vector `metric` (default cosine over the two matrices). Marked **indexable** — the
featurize-then-compare route; this is what the legacy `similarity_matrix` does.

### equate.compare.fellegi_sunter(m_probs, u_probs, `*`, eps=1e-06)

Fellegi-Sunter combiner (decision register D5): sum of per-field match weights.

For each field with agreement `s` in [0, 1], contributes
`s*log(m/u) + (1-s)*log((1-m)/(1-u))` — the log-likelihood-ratio “match weight”.
`m_probs` / `u_probs` are the m- and u-probabilities per field (from labels or
EM; the EM estimation lives in the classify stage, roadmap #8). Returns a log-odds
score (higher = more likely a match). Probabilities are clamped to `[eps, 1-eps]`
so `m`/`u` of exactly 0 or 1 can’t cause `log(0)` / division-by-zero.

### equate.compare.isotonic(scores, labels)

Fit isotonic regression -> a monotone calibrated probability.

Requires `equate[sklearn]`. Returns a calibrator mapping a raw score to a
probability.

### equate.compare.max_combiner(cv)

Combiner: maximum field score in a comparison vector.

### equate.compare.mean(cv)

Combiner: arithmetic mean of a comparison vector.

### equate.compare.platt(scores, labels)

Fit Platt scaling (logistic regression on 1-D scores) -> `P(match)`.

Requires `equate[sklearn]`. Returns a calibrator mapping a raw score to a
probability.

### equate.compare.polarity_sense(comparator, `*`, default='maximize')

The score `sense` a comparator’s declared polarity implies.

A `'distance'` comparator (DTW, edit distance) is minimized, a `'similarity'`
maximized; a comparator with no declared metadata gets `default`.

```pycon
>>> polarity_sense(resolve_comparator('dtw'))
'minimize'
>>> polarity_sense(resolve_comparator('ratio'))
'maximize'
```

### equate.compare.resolve_comparator(spec, \*\*config)

Resolve `spec` to a pairwise comparator.

A callable passes through; a registered name (`str`) is built via its factory
(`**config` forwarded, so an unknown option raises instead of being ignored).

### equate.compare.threshold(t, `*`, hard=True)

Return a calibrator: `hard` -> boolean `score >= t`; else pass the score through.

### equate.compare.weighted_sum(weights=None)

Combiner: weighted sum of a comparison vector (default weight 1.0 per field).

### Modules

| [`calibrate`](_autosummary/equate.compare.calibrate.html.md#module-equate.compare.calibrate)     | Score calibration (stage ②): map raw comparator scores to a decision or a probability.                                                                      |
|------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`numeric_geo`](_autosummary/equate.compare.numeric_geo.html.md#module-equate.compare.numeric_geo) | Numeric, date, and geospatial comparators (stage ②): turn a domain distance into a [0, 1] similarity via a decay function.                                  |
| [`sequence`](_autosummary/equate.compare.sequence.html.md#module-equate.compare.sequence)       | Sequence-alignment comparators (stage ②): score two *sequences* by aligning them.                                                                           |
| [`sets`](_autosummary/equate.compare.sets.html.md#module-equate.compare.sets)               | Set comparators: how much two *value sets* overlap (stage ②, for columns and bags).                                                                         |
| [`string`](_autosummary/equate.compare.string.html.md#module-equate.compare.string)           | String comparators (stage ②): pairwise similarity between two strings.                                                                                      |
| [`vector`](_autosummary/equate.compare.vector.html.md#module-equate.compare.vector)           | Vector comparators (stage ②): pairwise similarity/distance between two vectors.                                                                             |
| [`vectorize`](_autosummary/equate.compare.vectorize.html.md#module-equate.compare.vectorize)     | Multi-field record comparison (stage ②): build a per-pair *comparison vector* from per-field comparators, then reduce it to a single score with a combiner. |


# _autosummary/equate.compare.calibrate.html.md

# equate.compare.calibrate

Score calibration (stage ②): map raw comparator scores to a decision or a
probability. Calibration is *per comparator* and opt-in — never auto-applied across
different comparators (decision register D2), because their score spaces differ.

### Functions

| [`threshold`](_autosummary/equate.compare.calibrate.html.md#equate.compare.calibrate.threshold)(t, \*[, hard])   | Return a calibrator: `hard` -> boolean `score >= t`; else pass the score through.   |
|-----------------------------------------------------------------------------|-------------------------------------------------------------------------------------|
| [`platt`](_autosummary/equate.compare.calibrate.html.md#equate.compare.calibrate.platt)(scores, labels)      | Fit Platt scaling (logistic regression on 1-D scores) -> `P(match)`.                |
| [`isotonic`](_autosummary/equate.compare.calibrate.html.md#equate.compare.calibrate.isotonic)(scores, labels)   | Fit isotonic regression -> a monotone calibrated probability.                       |

### equate.compare.calibrate.isotonic(scores, labels)

Fit isotonic regression -> a monotone calibrated probability.

Requires `equate[sklearn]`. Returns a calibrator mapping a raw score to a
probability.

### equate.compare.calibrate.platt(scores, labels)

Fit Platt scaling (logistic regression on 1-D scores) -> `P(match)`.

Requires `equate[sklearn]`. Returns a calibrator mapping a raw score to a
probability.

### equate.compare.calibrate.threshold(t, `*`, hard=True)

Return a calibrator: `hard` -> boolean `score >= t`; else pass the score through.


# _autosummary/equate.compare.numeric_geo.html.md

# equate.compare.numeric_geo

Numeric, date, and geospatial comparators (stage ②): turn a domain distance into a
[0, 1] similarity via a decay function. Pure standard library.

### Functions

| [`exp_decay`](_autosummary/equate.compare.numeric_geo.html.md#equate.compare.numeric_geo.exp_decay)([scale, distance])           | Comparator mapping (non-negative) distance `d` to `exp(-d / scale)` in `(0, 1]`.   |
|-----------------------------------------------------------------------------------------|------------------------------------------------------------------------------------|
| [`linear_decay`](_autosummary/equate.compare.numeric_geo.html.md#equate.compare.numeric_geo.linear_decay)([max_distance, distance]) | Comparator mapping distance `d` to `1 - d / max_distance`, clamped to [0, 1].      |
| [`gaussian_decay`](_autosummary/equate.compare.numeric_geo.html.md#equate.compare.numeric_geo.gaussian_decay)([scale, distance])      | Comparator mapping distance `d` to `exp(-(d / scale)^2 / 2)` in `(0, 1]`.          |
| [`haversine`](_autosummary/equate.compare.numeric_geo.html.md#equate.compare.numeric_geo.haversine)(a, b)                        | Great-circle distance in km between two `(lat, lon)` points (degrees).             |
| [`geo_similarity`](_autosummary/equate.compare.numeric_geo.html.md#equate.compare.numeric_geo.geo_similarity)([scale_km])             | Geospatial similarity comparator: exponential decay of haversine distance (km).    |

### equate.compare.numeric_geo.exp_decay(scale=1.0, \*, distance=<function \_default_distance>)

Comparator mapping (non-negative) distance `d` to `exp(-d / scale)` in `(0, 1]`.

### equate.compare.numeric_geo.gaussian_decay(scale=1.0, \*, distance=<function \_default_distance>)

Comparator mapping distance `d` to `exp(-(d / scale)^2 / 2)` in `(0, 1]`.

### equate.compare.numeric_geo.geo_similarity(scale_km=10.0)

Geospatial similarity comparator: exponential decay of haversine distance (km).

### equate.compare.numeric_geo.haversine(a, b)

Great-circle distance in km between two `(lat, lon)` points (degrees).

```pycon
>>> round(haversine((0.0, 0.0), (0.0, 1.0)), 1)   # 1 deg lon at the equator
111.2
```

### equate.compare.numeric_geo.linear_decay(max_distance=1.0, \*, distance=<function \_default_distance>)

Comparator mapping distance `d` to `1 - d / max_distance`, clamped to [0, 1].


# _autosummary/equate.compare.sequence.html.md

# equate.compare.sequence

Sequence-alignment comparators (stage ②): score two *sequences* by aligning them.

Matching, one level down: these comparators first find a correspondence between the
*elements* of two sequences, then score it. They are `direct(h)` comparators — opaque,
**not ANN-indexable**, usable to score all pairs or re-rank a blocker’s candidates — and
the collection-level matcher above them is unchanged (doc `12` §2.6, decision D8).

- **DTW** ([`dtw()`](_autosummary/equate.compare.sequence.html.md#equate.compare.sequence.dtw)) — dynamic time warping for real-valued series (scalars or vectors
  per step). The default is an **exact DTW inside a Sakoe-Chiba band**, *not* FastDTW
  (Wu & Keogh: banded exact DTW is faster in realistic settings). A *distance*.
- **Subsequence DTW** ([`subsequence_dtw()`](_autosummary/equate.compare.sequence.html.md#equate.compare.sequence.subsequence_dtw)) — the best-matching *sub-span* of a long
  series for a short query (open begin and end). A directional distance.
- **Soft-DTW** ([`soft_dtw()`](_autosummary/equate.compare.sequence.html.md#equate.compare.sequence.soft_dtw)) — Cuturi & Blondel’s differentiable soft-minimum DTW.
  A smoothed discrepancy, not a distance (it can be negative).
- **Needleman-Wunsch** ([`needleman_wunsch()`](_autosummary/equate.compare.sequence.html.md#equate.compare.sequence.needleman_wunsch)) / **Smith-Waterman**
  ([`smith_waterman()`](_autosummary/equate.compare.sequence.html.md#equate.compare.sequence.smith_waterman)) — global / local alignment of symbolic sequences (strings,
  token lists, DNA). Alignment *scores*: higher = better.

Each comparator returns a `float`; its `*_alignment` twin (also reachable as
`dtw.align` etc.) returns an [`equate.base.Alignment`](_autosummary/equate.base.html.md#equate.base.Alignment) carrying the element-level
`path`. The core implementations are pure numpy; a faster engine is one keyword away
(`backend='dtaidistance'` / `'tslearn'` / `'biopython'`, behind the
`equate[timeseries]` / `equate[bio]` extras, imported only on use).

`backend='rust'` (DTW, subsequence DTW, Needleman-Wunsch, Smith-Waterman) runs the same
dynamic programs in compiled code from the separate `equate-rust` package (`equate[rust]`), imported only
on use. Unlike the third-party engines it is a drop-in for the numpy backend: same
validation, same scores (to the last bit in practice; `1e-12` relative is the contract),
the same `path` (ties broken identically), every input the numpy backend accepts.

```pycon
>>> dtw([0, 1, 2, 3], [0, 0, 1, 2, 3])  # a warped copy is at distance 0
0.0
>>> needleman_wunsch('GATTACA', 'GATACA')  # 6 matches, 1 gap
5.0
>>> smith_waterman('xxGATTACAyy', 'GATTACA')  # the shared fragment
7.0
```

### Module Attributes

| [`DFLT_DTW_WINDOW`](_autosummary/equate.compare.sequence.html.md#equate.compare.sequence.DFLT_DTW_WINDOW)     | Sakoe-Chiba band half-width (inclusive).               |
|----------------------------------------------------------------------|--------------------------------------------------------|
| [`DFLT_SOFT_DTW_GAMMA`](_autosummary/equate.compare.sequence.html.md#equate.compare.sequence.DFLT_SOFT_DTW_GAMMA) | soft-DTW temperature (`gamma -> 0` recovers hard DTW). |
| [`DFLT_MATCH_SCORE`](_autosummary/equate.compare.sequence.html.md#equate.compare.sequence.DFLT_MATCH_SCORE)    | default symbolic-alignment scoring (linear gaps).      |

### Functions

| [`dtw`](_autosummary/equate.compare.sequence.html.md#equate.compare.sequence.dtw)(a, b, \*[, window, local_cost, backend])       | DTW distance (lower = more alike) — the score of [`dtw_alignment()`](_autosummary/equate.compare.sequence.html.md#equate.compare.sequence.dtw_alignment).                |
|-----------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------|
| [`dtw_alignment`](_autosummary/equate.compare.sequence.html.md#equate.compare.sequence.dtw_alignment)(a, b, \*[, window, local_cost, ...]) | Banded exact DTW between `a` and `b` -> [`Alignment`](_autosummary/equate.base.html.md#equate.base.Alignment).         |
| [`subsequence_dtw`](_autosummary/equate.compare.sequence.html.md#equate.compare.sequence.subsequence_dtw)(query, series, \*[, ...])          | Subsequence-DTW distance of `query` within `series` (directional).                                                                |
| [`subsequence_dtw_alignment`](_autosummary/equate.compare.sequence.html.md#equate.compare.sequence.subsequence_dtw_alignment)(query, series, \*)       | Best match of `query` inside any sub-span of `series` -> `Alignment`.                                                             |
| [`soft_dtw`](_autosummary/equate.compare.sequence.html.md#equate.compare.sequence.soft_dtw)(a, b, \*[, gamma, backend])               | Soft-DTW discrepancy (Cuturi & Blondel 2017) with temperature `gamma`.                                                            |
| [`soft_dtw_alignment`](_autosummary/equate.compare.sequence.html.md#equate.compare.sequence.soft_dtw_alignment)(a, b, \*[, gamma])              | The soft-DTW **expected alignment** of `a` and `b`: an `n x m` soft plan.                                                         |
| [`needleman_wunsch`](_autosummary/equate.compare.sequence.html.md#equate.compare.sequence.needleman_wunsch)(a, b, \*\*kwargs)                 | Global alignment score (higher = more alike) — see [`needleman_wunsch_alignment()`](_autosummary/equate.compare.sequence.html.md#equate.compare.sequence.needleman_wunsch_alignment). |
| [`needleman_wunsch_alignment`](_autosummary/equate.compare.sequence.html.md#equate.compare.sequence.needleman_wunsch_alignment)(a, b, \*[, ...])        | Global (Needleman-Wunsch) alignment of two symbolic sequences -> `Alignment`.                                                     |
| [`smith_waterman`](_autosummary/equate.compare.sequence.html.md#equate.compare.sequence.smith_waterman)(a, b, \*\*kwargs)                   | Local alignment score (higher = more alike) — see [`smith_waterman_alignment()`](_autosummary/equate.compare.sequence.html.md#equate.compare.sequence.smith_waterman_alignment).    |
| [`smith_waterman_alignment`](_autosummary/equate.compare.sequence.html.md#equate.compare.sequence.smith_waterman_alignment)(a, b, \*[, ...])          | Local (Smith-Waterman) alignment -> `Alignment` of the best-matching fragments.                                                   |

### equate.compare.sequence.DFLT_DTW_WINDOW *= 0.1*

Sakoe-Chiba band half-width (inclusive). A `float` is a fraction of the longer
series’ length (at least one cell), an `int` a number of cells (`0` = no warping),
`None` unconstrained. The band is always widened by the length difference so two
series of different lengths can still be aligned.

### equate.compare.sequence.DFLT_MATCH_SCORE *= 1.0*

default symbolic-alignment scoring (linear gaps). Swap in a `substitution` callable
for a domain matrix (BLOSUM, keyboard distance, token similarity, …).

### equate.compare.sequence.DFLT_SOFT_DTW_GAMMA *= 1.0*

soft-DTW temperature (`gamma -> 0` recovers hard DTW).

### equate.compare.sequence.dtw(a, b, `*`, window=0.1, local_cost=None, backend='numpy')

DTW distance (lower = more alike) — the score of [`dtw_alignment()`](_autosummary/equate.compare.sequence.html.md#equate.compare.sequence.dtw_alignment).

```pycon
>>> dtw([0, 1, 2], [0, 1, 2])
0.0
>>> dtw([0, 0, 0], [1, 1, 1])  # sqrt(1 + 1 + 1)
1.7320508075688772
```

### equate.compare.sequence.dtw_alignment(a, b, `*`, window=0.1, local_cost=None, backend='numpy')

Banded exact DTW between `a` and `b` -> [`Alignment`](_autosummary/equate.base.html.md#equate.base.Alignment).

`a`/`b` are sequences of numbers or of equal-length vectors (multivariate series).
`window` is the Sakoe-Chiba half-width (see [`DFLT_DTW_WINDOW`](_autosummary/equate.compare.sequence.html.md#equate.compare.sequence.DFLT_DTW_WINDOW); `None` is
unconstrained DTW). `local_cost(x, y)` replaces the default squared-Euclidean step
cost (then the total is not square-rooted). `backend='dtaidistance'` (`equate
[timeseries]`) computes the same quantity in C for the default cost and reports no
path.

```pycon
>>> al = dtw_alignment([1, 2, 3], [1, 2, 2, 3], window=None)
>>> al.score, al.path
(0.0, ((0, 0), (1, 1), (1, 2), (2, 3)))
```

### equate.compare.sequence.needleman_wunsch(a, b, \*\*kwargs)

Global alignment score (higher = more alike) — see [`needleman_wunsch_alignment()`](_autosummary/equate.compare.sequence.html.md#equate.compare.sequence.needleman_wunsch_alignment).

### equate.compare.sequence.needleman_wunsch_alignment(a, b, `*`, substitution=None, match=1.0, mismatch=-1.0, gap=-1.0, backend='numpy')

Global (Needleman-Wunsch) alignment of two symbolic sequences -> `Alignment`.

Aligns the *entireties* of `a` and `b` (strings, token lists, …), maximizing
the summed `substitution(x, y)` (default `match`/`mismatch`) plus a linear
`gap` per skipped element. Gaps appear in the path as `None`.

```pycon
>>> needleman_wunsch_alignment('ACT', 'AT').path
((0, 0), (1, None), (2, 1))
```

### equate.compare.sequence.smith_waterman(a, b, \*\*kwargs)

Local alignment score (higher = more alike) — see [`smith_waterman_alignment()`](_autosummary/equate.compare.sequence.html.md#equate.compare.sequence.smith_waterman_alignment).

### equate.compare.sequence.smith_waterman_alignment(a, b, `*`, substitution=None, match=1.0, mismatch=-1.0, gap=-1.0, backend='numpy')

Local (Smith-Waterman) alignment -> `Alignment` of the best-matching fragments.

Like [`needleman_wunsch_alignment()`](_autosummary/equate.compare.sequence.html.md#equate.compare.sequence.needleman_wunsch_alignment) but floored at zero, so only the
highest-scoring aligned *sub-regions* count; the path covers just that fragment pair.

```pycon
>>> al = smith_waterman_alignment('xxABCyy', 'zABCz')
>>> al.score, al.path
(3.0, ((2, 1), (3, 2), (4, 3)))
```

### equate.compare.sequence.soft_dtw(a, b, `*`, gamma=1.0, backend='numpy')

Soft-DTW discrepancy (Cuturi & Blondel 2017) with temperature `gamma`.

Replaces DTW’s hard `min` by a log-sum-exp soft-minimum over all warping paths (on
*squared*-Euclidean step costs, no final root), so it is differentiable — but it is
**not a distance**: it can be negative and `soft_dtw(x, x) != 0`. `gamma -> 0`
recovers (squared) DTW. `backend='tslearn'` (`equate[timeseries]`) uses
`tslearn.metrics.soft_dtw`, which computes the same quantity.

```pycon
>>> round(soft_dtw([0, 1, 2], [0, 1, 2], gamma=1e-3), 6)
0.0
>>> soft_dtw([0, 1, 2], [0, 1, 2]) < 0  # smoothing makes it negative
True
```

### equate.compare.sequence.soft_dtw_alignment(a, b, `*`, gamma=1.0)

The soft-DTW **expected alignment** of `a` and `b`: an `n x m` soft plan.

`E[i, j]` is the probability-weighted share of warping paths through `(i, j)`
under soft-DTW’s Gibbs distribution — the gradient of [`soft_dtw()`](_autosummary/equate.compare.sequence.html.md#equate.compare.sequence.soft_dtw) with respect to
the step costs (Cuturi & Blondel 2017). It is the element-level soft correspondence
soft-DTW has instead of a single path: `gamma -> 0` concentrates it on the DTW path,
larger `gamma` spreads it. `E[0, 0] == E[-1, -1] == 1` (every path starts and ends
there). Same squared-Euclidean steps as [`soft_dtw()`](_autosummary/equate.compare.sequence.html.md#equate.compare.sequence.soft_dtw).

```pycon
>>> E = soft_dtw_alignment([0, 1, 2], [0, 1, 1, 2], gamma=1e-3)
>>> E.round(2).tolist()
[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
```

### equate.compare.sequence.subsequence_dtw(query, series, `*`, local_cost=None, backend='numpy')

Subsequence-DTW distance of `query` within `series` (directional).

### equate.compare.sequence.subsequence_dtw_alignment(query, series, `*`, local_cost=None, backend='numpy')

Best match of `query` inside any sub-span of `series` -> `Alignment`.

Open-begin, open-end DTW: the query must be consumed whole, the series need not be.
The path’s `j` range is the matched span. Directional — `(query, series)` order
matters. A custom `local_cost` must be non-negative (a negative step cost would make
“start later” ill-defined). `backend='dtaidistance'` (`equate[timeseries]`) runs
`dtaidistance.subsequence` (with no step penalty, so it computes the same score and
path) for the default cost.

```pycon
>>> al = subsequence_dtw_alignment([5, 6, 7], [0, 0, 5, 6, 7, 0])
>>> al.score, al.path[0], al.path[-1]
(0.0, (0, 2), (2, 4))
```


# _autosummary/equate.compare.sets.html.md

# equate.compare.sets

Set comparators: how much two *value sets* overlap (stage ②, for columns and bags).

When the objects are sets — a column’s distinct values, a record’s tokens — overlap is
the signal (research doc 07, §4-5). Three standard measures, all in `[0, 1]`:

- [`jaccard()`](_autosummary/equate.compare.sets.html.md#equate.compare.sets.jaccard) `|A ∩ B| / |A ∪ B|` — symmetric; near-duplicate detection;
- [`overlap()`](_autosummary/equate.compare.sets.html.md#equate.compare.sets.overlap) `|A ∩ B| / min(|A|, |B|)` — symmetric; forgives a size mismatch;
- [`containment()`](_autosummary/equate.compare.sets.html.md#equate.compare.sets.containment) `|A ∩ B| / |A|` — **directional** (how much of `A` is in `B`):
  the joinability score of LSH Ensemble / JOSIE, so `containment(fk, pk)` is high when
  a foreign key’s values all appear in the primary key, whatever else the latter holds.

Two empty sets score `0.0` (no evidence of correspondence), never `nan`.

### Functions

| [`jaccard`](_autosummary/equate.compare.sets.html.md#equate.compare.sets.jaccard)(a, b)     | `|A ∩ B| / |A ∪ B|`.                                                   |
|--------------------------------------------------------------------|------------------------------------------------------------------------|
| [`overlap`](_autosummary/equate.compare.sets.html.md#equate.compare.sets.overlap)(a, b)     | `|A ∩ B| / min(|A|, |B|)` (the overlap coefficient).                   |
| [`containment`](_autosummary/equate.compare.sets.html.md#equate.compare.sets.containment)(a, b) | `|A ∩ B| / |A|`: the share of `a`'s values found in `b` (directional). |

### equate.compare.sets.containment(a, b)

`|A ∩ B| / |A|`: the share of `a`’s values found in `b` (directional).

```pycon
>>> containment({1, 2}, {1, 2, 3, 4}), containment({1, 2, 3, 4}, {1, 2})
(1.0, 0.5)
```

* **Return type:**
  [`float`](https://docs.python.org/3/builtins/functions.html#float)

### equate.compare.sets.jaccard(a, b)

`|A ∩ B| / |A ∪ B|`.

```pycon
>>> jaccard({1, 2, 3}, {2, 3, 4})
0.5
```

* **Return type:**
  [`float`](https://docs.python.org/3/builtins/functions.html#float)

### equate.compare.sets.overlap(a, b)

`|A ∩ B| / min(|A|, |B|)` (the overlap coefficient).

```pycon
>>> overlap({1, 2}, {1, 2, 3, 4})
1.0
```

* **Return type:**
  [`float`](https://docs.python.org/3/builtins/functions.html#float)


# _autosummary/equate.compare.string.html.md

# equate.compare.string

String comparators (stage ②): pairwise similarity between two strings.

Core comparators use only the standard library (`difflib` and a pure-python edit
distance); faster/richer ones (rapidfuzz, jellyfish, py_stringmatching) are optional
extras imported lazily via `equate._dependencies.require()`. Each carries a
[`equate.base.ComparatorMeta`](_autosummary/equate.base.html.md#equate.base.ComparatorMeta) declaring its polarity, boundedness, whether it is a
metric, and whether it is symmetric — so the framework can adapt (never treat a
non-metric as a metric, keep directional comparators directional).

### Functions

| [`ratio`](_autosummary/equate.compare.string.html.md#equate.compare.string.ratio)(a, b)                            | `difflib.SequenceMatcher` ratio — a bounded [0, 1] similarity (stdlib, core).   |
|-----------------------------------------------------------------------------------------|---------------------------------------------------------------------------------|
| [`levenshtein_distance`](_autosummary/equate.compare.string.html.md#equate.compare.string.levenshtein_distance)(a, b)             | Levenshtein edit distance (pure python, core) — a true metric, unbounded.       |
| [`levenshtein`](_autosummary/equate.compare.string.html.md#equate.compare.string.levenshtein)(a, b)                      | Length-normalized Levenshtein *similarity* in [0, 1] (core).                    |
| [`monge_elkan`](_autosummary/equate.compare.string.html.md#equate.compare.string.monge_elkan)(a, b, \*[, sim, tokenize]) | Monge-Elkan hybrid token similarity — **directional** (`ME(a,b) != ME(b,a)`).   |
| [`jaro_winkler`](_autosummary/equate.compare.string.html.md#equate.compare.string.jaro_winkler)(a, b)                     | Jaro-Winkler similarity via `rapidfuzz` — requires `equate[fuzzy]`.             |
| [`phonetic_match`](_autosummary/equate.compare.string.html.md#equate.compare.string.phonetic_match)(a, b, \*[, algorithm])  | Boolean phonetic-code agreement via `jellyfish` — requires `equate[phonetic]`.  |

### equate.compare.string.jaro_winkler(a, b)

Jaro-Winkler similarity via `rapidfuzz` — requires `equate[fuzzy]`.

### equate.compare.string.levenshtein(a, b)

Length-normalized Levenshtein *similarity* in [0, 1] (core).

### equate.compare.string.levenshtein_distance(a, b)

Levenshtein edit distance (pure python, core) — a true metric, unbounded.

### equate.compare.string.monge_elkan(a, b, \*, sim=<function ratio>, tokenize=<method 'split' of 'str' objects>)

Monge-Elkan hybrid token similarity — **directional** (`ME(a,b) != ME(b,a)`).

Each token of `a` is scored by its best match among the tokens of `b` (via the
inner `sim`), then averaged over `a`’s tokens. Kept directional on purpose (see
decision register D3); symmetrize only at the matcher boundary if a scalar is needed.

### equate.compare.string.phonetic_match(a, b, `*`, algorithm='metaphone')

Boolean phonetic-code agreement via `jellyfish` — requires `equate[phonetic]`.

Returns 1.0 when the two strings share a phonetic code (`metaphone` by default,
or `soundex` / `nysiis`), else 0.0.

### equate.compare.string.ratio(a, b)

`difflib.SequenceMatcher` ratio — a bounded [0, 1] similarity (stdlib, core).


# _autosummary/equate.compare.vector.html.md

# equate.compare.vector

Vector comparators (stage ②): pairwise similarity/distance between two vectors.

### Functions

| [`cosine`](_autosummary/equate.compare.vector.html.md#equate.compare.vector.cosine)(u, v)           | Cosine similarity between two vectors (0 if either is a zero vector).      |
|-------------------------------------------------------------------------|----------------------------------------------------------------------------|
| [`dot`](_autosummary/equate.compare.vector.html.md#equate.compare.vector.dot)(u, v)              | Dot product of two vectors (an unbounded similarity).                      |
| [`angular_distance`](_autosummary/equate.compare.vector.html.md#equate.compare.vector.angular_distance)(u, v) | Angular distance in [0, 1] — a true metric derived from cosine similarity. |

### equate.compare.vector.angular_distance(u, v)

Angular distance in [0, 1] — a true metric derived from cosine similarity.

### equate.compare.vector.cosine(u, v)

Cosine similarity between two vectors (0 if either is a zero vector).

#### NOTE
cosine is a *similarity*, not a metric — do not use it with a
triangle-inequality index (use [`angular_distance()`](_autosummary/equate.compare.vector.html.md#equate.compare.vector.angular_distance) when a metric is needed).

### equate.compare.vector.dot(u, v)

Dot product of two vectors (an unbounded similarity).


# _autosummary/equate.compare.vectorize.html.md

# equate.compare.vectorize

Multi-field record comparison (stage ②): build a per-pair *comparison vector* from
per-field comparators, then reduce it to a single score with a combiner.

This is the record-matching bridge: the same field comparators can feed a raw score, a
probabilistic Fellegi-Sunter weight, or (later) a learned classifier interchangeably —
the “key” architectural move of decision register D5.

### Functions

| [`record_value`](_autosummary/equate.compare.vectorize.html.md#equate.compare.vectorize.record_value)(record, field)                    | A record's `field`: a mapping's item or an object's attribute (`None` if absent).                                            |
|-------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------|
| [`record_fields`](_autosummary/equate.compare.vectorize.html.md#equate.compare.vectorize.record_fields)(record)                          | A record's field names: a mapping's keys, a namedtuple's fields, or an object's attributes (`vars`); `[]` for anything else. |
| [`comparison_vector`](_autosummary/equate.compare.vectorize.html.md#equate.compare.vectorize.comparison_vector)(a, b, field_comparators, \*) | Return `{field: comparator(a[field], b[field])}` for each field comparator.                                                  |
| [`weighted_sum`](_autosummary/equate.compare.vectorize.html.md#equate.compare.vectorize.weighted_sum)([weights])                        | Combiner: weighted sum of a comparison vector (default weight 1.0 per field).                                                |
| [`mean`](_autosummary/equate.compare.vectorize.html.md#equate.compare.vectorize.mean)(cv)                                       | Combiner: arithmetic mean of a comparison vector.                                                                            |
| [`max_combiner`](_autosummary/equate.compare.vectorize.html.md#equate.compare.vectorize.max_combiner)(cv)                               | Combiner: maximum field score in a comparison vector.                                                                        |
| [`fellegi_sunter`](_autosummary/equate.compare.vectorize.html.md#equate.compare.vectorize.fellegi_sunter)(m_probs, u_probs, \*[, eps])    | Fellegi-Sunter combiner (decision register D5): sum of per-field match weights.                                              |

### equate.compare.vectorize.comparison_vector(a, b, field_comparators, `*`, missing=0.0)

Return `{field: comparator(a[field], b[field])}` for each field comparator.

`field_comparators` maps a field name to a pairwise comparator; records may be
mappings or objects (attribute access). A field whose value is *missing* (`None`)
in either record scores `missing` (default 0.0) rather than being passed to the
comparator — many comparators (edit distance, ratio) raise on `None`. With
`missing=None` such a field is reported as `None`, so a caller can leave it out.

```pycon
>>> from equate.compare.string import levenshtein
>>> cv = comparison_vector({'name': 'jon'}, {'name': 'john'}, {'name': levenshtein})
>>> round(cv['name'], 2)
0.75
```

### equate.compare.vectorize.fellegi_sunter(m_probs, u_probs, `*`, eps=1e-06)

Fellegi-Sunter combiner (decision register D5): sum of per-field match weights.

For each field with agreement `s` in [0, 1], contributes
`s*log(m/u) + (1-s)*log((1-m)/(1-u))` — the log-likelihood-ratio “match weight”.
`m_probs` / `u_probs` are the m- and u-probabilities per field (from labels or
EM; the EM estimation lives in the classify stage, roadmap #8). Returns a log-odds
score (higher = more likely a match). Probabilities are clamped to `[eps, 1-eps]`
so `m`/`u` of exactly 0 or 1 can’t cause `log(0)` / division-by-zero.

### equate.compare.vectorize.max_combiner(cv)

Combiner: maximum field score in a comparison vector.

### equate.compare.vectorize.mean(cv)

Combiner: arithmetic mean of a comparison vector.

### equate.compare.vectorize.record_fields(record)

A record’s field names: a mapping’s keys, a namedtuple’s fields, or an object’s
attributes (`vars`); `[]` for anything else.

```pycon
>>> record_fields({'a': 1, 'b': 2})
['a', 'b']
```

### equate.compare.vectorize.record_value(record, field)

A record’s `field`: a mapping’s item or an object’s attribute (`None` if absent).

### equate.compare.vectorize.weighted_sum(weights=None)

Combiner: weighted sum of a comparison vector (default weight 1.0 per field).


# _autosummary/equate.completion.html.md

# equate.completion

Tabular completion: find join keys, near-duplicate columns, and fill a table from another.

Merging tables on a known key is a small part of what is needed. Without leaving tables:

- **find the columns to join on** ([`find_join_keys()`](_autosummary/equate.completion.html.md#equate.completion.find_join_keys)) by how much one column’s
  values are *contained* in another’s — no header names needed;
- **find near-duplicate columns** ([`find_near_duplicate_columns()`](_autosummary/equate.completion.html.md#equate.completion.find_near_duplicate_columns)) in one table;
- **complete a table** ([`complete_table()`](_autosummary/equate.completion.html.md#equate.completion.complete_table)): discover the join key, align rows by
  fuzzy matching of the key values, and fill the target’s missing cells from the source.

These are facades over the same seams as everything else (research doc 07 §8, doc 10
§8.7) — not a parallel implementation: a column is an object featurized as its value set
(`featurize='value_set'`), compared with a set comparator (`'containment'`,
`'jaccard'`, `'overlap'`), and selected with the top-k `
CandidateStore`; rows are aligned with `equate.match()` / `equate.score_matrix()`.

A *table* is any of: a mapping of column name to values (`{'name': [...], ...}`), a list
of row mappings, or anything DataFrame-like (`.columns` and `table[column]`). Results
are structured dataclasses; [`Completion`](_autosummary/equate.completion.html.md#equate.completion.Completion) gives back columns (`.table`) or rows
(`.rows()`).

```pycon
>>> left = {'cust': ['c1', 'c2', 'c3'], 'city': [None, 'Lyon', None]}
>>> right = {'id': ['c3', 'c1', 'c2', 'c9'], 'city': ['Nice', 'Paris', 'Lyon', 'Lille']}
>>> [(m.left, m.right, m.score) for m in find_join_keys(left, right)][0]
('cust', 'id', 1.0)
>>> complete_table(left, right).table['city']
['Paris', 'Lyon', 'Nice']
```

The functions further down (`similarity_matrix`, `mk_text_to_vect`, …) are the
pre-redesign API, kept for back-compat; new code should use `equate.score_matrix()`.

### Functions

| [`as_columns`](_autosummary/equate.completion.html.md#equate.completion.as_columns)(table)                                  | `{column name: list of values}` from a column mapping, a list of row mappings, or a DataFrame-like object (`.columns` + `table[column]`).             |
|-----------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`find_join_keys`](_autosummary/equate.completion.html.md#equate.completion.find_join_keys)(left, right, \*[, compare, k, ...]) | Columns of `right` that `left`'s columns could be joined on, best first.                                                                              |
| [`find_near_duplicate_columns`](_autosummary/equate.completion.html.md#equate.completion.find_near_duplicate_columns)(table, \*[, ...])      | Pairs of columns of one table whose value sets are near-identical.                                                                                    |
| [`complete_table`](_autosummary/equate.completion.html.md#equate.completion.complete_table)(target, source, \*[, on, ...])      | Fill `target`'s missing cells from `source`.                                                                                                          |
| [`similarity_matrix`](_autosummary/equate.completion.html.md#equate.completion.similarity_matrix)(keys, values, \*[, ...])         | Return a matrix of the similarity of the keys to the values.                                                                                          |
| `mk_text_to_vect`(\*learn_texts)                                                                    |                                                                                                                                                       |
| `transform_text`(text, transformer)                                                                 |                                                                                                                                                       |
| [`greedy_matching`](_autosummary/equate.completion.html.md#equate.completion.greedy_matching)(similarity_matrix)                 | Greedy Algorithm: Iteratively picks the highest similarity pair and removes the matched items from the pool.                                          |
| [`hungarian_matching`](_autosummary/equate.completion.html.md#equate.completion.hungarian_matching)(similarity_matrix, \*[, ...])   | Hungarian Algorithm (Optimal Matching): Finds the optimal 1:1 assignment, minimizing the total cost (equivalently, maximizing the total similarity).  |
| [`maximal_matching`](_autosummary/equate.completion.html.md#equate.completion.maximal_matching)(similarity_matrix)                | Maximal Matching in Bipartite Graph: Finds a maximal matching in a bipartite graph.                                                                   |
| [`stable_marriage_matching`](_autosummary/equate.completion.html.md#equate.completion.stable_marriage_matching)(similarity_matrix, \*)    | Stable Marriage Problem (Gale-Shapley Algorithm): Solves the stable marriage problem, ensuring a stable matching.                                     |
| [`kuhn_munkres_matching`](_autosummary/equate.completion.html.md#equate.completion.kuhn_munkres_matching)(similarity_matrix, \*)       | Kuhn-Munkres Algorithm: Another implementation of the Hungarian algorithm using the `networkx` package (requires the optional `equate[graph]` extra). |

### Classes

| [`ColumnMatch`](_autosummary/equate.completion.html.md#equate.completion.ColumnMatch)(left, right, score[, explanation])   | A scored correspondence between a `left` and a `right` column.   |
|---------------------------------------------------------------------------------------------------|------------------------------------------------------------------|
| [`Completion`](_autosummary/equate.completion.html.md#equate.completion.Completion)(table, key, rows, filled[, columns])  | The completed table and how it was completed.                    |

### *class* equate.completion.ColumnMatch(left, right, score, explanation=None)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

A scored correspondence between a `left` and a `right` column.

### *class* equate.completion.Completion(table, key, rows, filled, columns=dict())

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

The completed table and how it was completed.

`table` is the target as columns, with missing cells filled; `key` the join key
used; `rows` the aligned `(target_row, source_row, score)` triples (`score` is
`None` for an exact key match, the fuzzy score otherwise); `filled` the number of
cells filled per column; `columns` the `{target: source}` columns used.

#### as_rows()

The completed table as a list of row dicts.

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)

### equate.completion.as_columns(table)

`{column name: list of values}` from a column mapping, a list of row mappings,
or a DataFrame-like object (`.columns` + `table[column]`).

Column names are kept as they are (an `int` stays an `int`). Rows missing a
column get `None` there; column order is first-seen order. A column must be a
sequence of cells, not a string.

```pycon
>>> as_columns([{'a': 1}, {'a': 2, 'b': 'x'}])
{'a': [1, 2], 'b': [None, 'x']}
```

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

### equate.completion.complete_table(target, source, `*`, on=None, columns=None, key_compare='containment', min_key_score=0.5, row_compare='ratio', how='best', min_row_score=0.9)

Fill `target`’s missing cells from `source`.

1. **Key** — `on=(target_column, source_column)`, or discovered with
   [`find_join_keys()`](_autosummary/equate.completion.html.md#equate.completion.find_join_keys) (`key_compare`, `min_key_score`).
2. **Rows** — key values are normalized (case, spacing, `1.0` = `1`) and joined
   **exactly** first. Only target keys with no exact partner are matched
   **fuzzily** with `row_compare` (default the `'ratio'` edit similarity, so a
   stray character still meets its key; `None` turns fuzzy matching off) and kept only
   when they score at least `min_row_score` (default `0.9`; for a *distance*
   comparator it is a maximum) and are not tied between two source keys.
   `how='best'` (default) is a lookup: each target row takes its source key, so
   many target rows may share one. A matcher name (`'optimal'`, `'greedy'`,
   `'stable'`) aligns rows one-to-one instead.
3. **Fill** — for each `{target_column: source_column}` in `columns` (default:
   the columns both tables share, except the key), a missing target cell (`None`,
   blank, NaN, pandas `NA`) takes the value of the first aligned source row that
   has one. A target column that does not exist yet is created. Present values are
   never overwritten.

* **Return type:**
  [`Completion`](_autosummary/equate.completion.html.md#equate.completion.Completion)

### equate.completion.find_join_keys(left, right, `*`, compare='containment', k=1, min_score=0.5)

Columns of `right` that `left`’s columns could be joined on, best first.

Each column is featurized as its value set and compared with `compare` (default
`'containment'`: the share of the left column’s distinct values found in the right
one — a foreign key scores 1.0 against its primary key whatever else that holds).
Each left column keeps its top-`k` right columns scoring at least `min_score`.
Returns [`ColumnMatch`](_autosummary/equate.completion.html.md#equate.completion.ColumnMatch) es sorted by score; ties go to the pair sharing more
distinct values (a real key over a low-cardinality column), then to column order.

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)

### equate.completion.find_near_duplicate_columns(table, `*`, compare='jaccard', threshold=0.9)

Pairs of columns of one table whose value sets are near-identical.

Each column is featurized as its value set and every pair compared with `compare`
(default `'jaccard'`); pairs scoring at least `threshold` are returned as
[`ColumnMatch`](_autosummary/equate.completion.html.md#equate.completion.ColumnMatch) es, best first — earlier column on the left for a symmetric
comparator, both directions for a directional one (`'containment'`).

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)

### equate.completion.greedy_matching(similarity_matrix)

Greedy Algorithm: Iteratively picks the highest similarity pair and removes the
matched items from the pool.

* **Parameters:**
  **similarity_matrix** – A sparse matrix of similarities.
* **Returns:**
  List of tuples (row_index, col_index) for matched pairs.

### equate.completion.hungarian_matching(similarity_matrix, `*`, sense='maximize', cost_matrix=None)

Hungarian Algorithm (Optimal Matching): Finds the optimal 1:1 assignment,
minimizing the total cost (equivalently, maximizing the total similarity).

* **Parameters:**
  * **similarity_matrix** – A matrix of scores. `sense='maximize'` treats them as
    similarities (higher = better, the default); `sense='minimize'` treats them
    as costs/distances. The conversion goes through the `to_cost` SSOT.
  * **cost_matrix** – An explicit cost matrix to use instead (overrides `sense`).
* **Returns:**
  An iterator of (row_index, col_index) tuples for matched pairs.

### equate.completion.kuhn_munkres_matching(similarity_matrix, `*`, sense='maximize')

Kuhn-Munkres Algorithm: Another implementation of the Hungarian algorithm using
the `networkx` package (requires the optional `equate[graph]` extra).

* **Parameters:**
  **similarity_matrix** – A matrix of scores (see `sense`); converted to edge
  costs via the `to_cost` SSOT.
* **Returns:**
  List of tuples (row_index, col_index) for matched pairs.

### equate.completion.maximal_matching(similarity_matrix)

Maximal Matching in Bipartite Graph: Finds a maximal matching in a bipartite graph.
See [https://www.geeksforgeeks.org/maximum-bipartite-matching/](https://www.geeksforgeeks.org/maximum-bipartite-matching/).

Accepts a dense array, a **sparse (blocked)** matrix, or a
[`ScoreMatrix`](_autosummary/equate.base.html.md#equate.base.ScoreMatrix). Only *candidate* cells become graph edges, so a
structurally-absent cell is not an edge at all: it can be neither preferred nor
assigned, and max-cardinality is maximized over real candidates (D11). Reading the
matrix cell-by-cell instead would turn every hole into a real weight-`0.0` edge —
which silently beats any negative similarity.

* **Parameters:**
  **similarity_matrix** – A dense/sparse matrix of similarities, or a `ScoreMatrix`.
* **Returns:**
  Iterator of tuples (row_index, col_index) for matched pairs.

### equate.completion.similarity_matrix(keys, values, \*, text_to_vect=None, similarity_func=<function cosine_similarity>)

Return a matrix of the similarity of the keys to the values.
By default, the `text_to_vect` will be learned from the keys and values,
using the tfidf vectorizer from `grub`.
You can pass in a different `text_to_vect` function to use a different vectorizer:
For example, pre-computed embeddings such as word2vec or fasttext, or openai
embeddings.

```pycon
>>> keys = ['apple pie', 'apple crumble', 'banana split']
>>> values = ['american pie', 'big apple', 'american girl', 'banana republic']
>>> m = similarity_matrix(keys, values)
>>> m.round(2).tolist()
[[0.54, 0.38, 0.0, 0.0], [0.0, 0.33, 0.0, 0.0], [0.0, 0.0, 0.0, 0.41]]
```

### equate.completion.stable_marriage_matching(similarity_matrix, `*`, sense='maximize')

Stable Marriage Problem (Gale-Shapley Algorithm):
Solves the stable marriage problem, ensuring a stable matching. Note this
optimizes *stability* (no blocking pair), not total score, and is
proposer-optimal / receiver-pessimal — so it can differ from the optimal
assignment found by `hungarian_matching`.
See: [https://en.wikipedia.org/wiki/Stable_marriage_problem](https://en.wikipedia.org/wiki/Stable_marriage_problem)

* **Parameters:**
  **similarity_matrix** – A matrix of scores (see `sense`); preferences are
  ranked by the `to_cost` distance, so higher similarity is more preferred.
* **Returns:**
  List of tuples (row_index, col_index) for matched pairs.


# _autosummary/equate.evaluate.html.md

# equate.evaluate

Evaluate matchers honestly: metrics, leakage-aware splits, and a benchmark harness.

Dependency-light (numpy/scipy only; sklearn is used for ARI / V-measure when present).
Precision and recall always travel together ([`Scores`](_autosummary/equate.evaluate.html.md#equate.evaluate.Scores)), the pairwise and cluster
granularities are explicit ([`pairs_to_labels()`](_autosummary/equate.evaluate.html.md#equate.evaluate.pairs_to_labels) converts on purpose), B³ is the
default cluster metric, thresholds are selected on validation data by a separate call,
and [`benchmark_matcher()`](_autosummary/equate.evaluate.html.md#equate.evaluate.benchmark_matcher) splits by entity so test entities are unseen. The standard
suites (`abt_buy`, `amazon_google`, `dblp_acm`, `wdc_products`) download on first
use into a store outside the package ([`equate.evaluate.store`](_autosummary/equate.evaluate.store.html.md#module-equate.evaluate.store)).
See `docs/research/14-evaluation-benchmarks-and-methodology.md`.

```pycon
>>> from equate.evaluate import pairwise_prf, bcubed
>>> pairwise_prf([(0, 0), (1, 1)], [(0, 0), (1, 2)]).f1
0.5
```

### Functions

| [`pairwise_prf`](_autosummary/equate.evaluate.html.md#equate.evaluate.pairwise_prf)(pred_pairs, true_pairs, \*[, ...])    | Pairwise precision / recall / F1 of predicted pairs against gold pairs.                                                                                            |
|-----------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`bcubed`](_autosummary/equate.evaluate.html.md#equate.evaluate.bcubed)(pred_labels, true_labels)                   | B³ precision / recall / F1 — the default cluster metric.                                                                                                           |
| [`ceaf`](_autosummary/equate.evaluate.html.md#equate.evaluate.ceaf)(pred_labels, true_labels, \*[, variant, ...]) | CEAF: score the best one-to-one alignment of predicted to true clusters.                                                                                           |
| [`cluster_metrics`](_autosummary/equate.evaluate.html.md#equate.evaluate.cluster_metrics)(pred_labels, true_labels, \*)      | B³ (the headline), CEAF-e, ARI, V-measure, homogeneity and completeness.                                                                                           |
| [`gmd`](_autosummary/equate.evaluate.html.md#equate.evaluate.gmd)(pred_labels, true_labels, \*[, ...])           | Generalized merge distance: the cost of the splits and merges that turn the predicted clustering into the true one (Menestrina, Whang & Garcia-Molina, VLDB 2010). |
| [`unit_cost`](_autosummary/equate.evaluate.html.md#equate.evaluate.unit_cost)(x, y)                                    | Cost 1 per split or merge, whatever the sizes (GMD counts operations).                                                                                             |
| [`pair_cost`](_autosummary/equate.evaluate.html.md#equate.evaluate.pair_cost)(x, y)                                    | Cost `x * y`: the record pairs a split separates or a merge joins — with it, GMD equals the number of pairwise errors (false positives + false negatives).         |
| [`linear_cost`](_autosummary/equate.evaluate.html.md#equate.evaluate.linear_cost)([k1, k2])                              | A cost `k1 + k2 * x * y` — the order-independent family GMD is defined for.                                                                                        |
| [`bootstrap_ci`](_autosummary/equate.evaluate.html.md#equate.evaluate.bootstrap_ci)(pred, gold, left_entities, \*[, ...]) | Percentile bootstrap interval of pairwise precision, recall and F1.                                                                                                |
| [`blocking_metrics`](_autosummary/equate.evaluate.html.md#equate.evaluate.blocking_metrics)(candidate_pairs, ...[, n_b])      | Return `{pair_completeness, reduction_ratio, pairs_quality, n_candidates}`.                                                                                        |
| [`pr_auc`](_autosummary/equate.evaluate.html.md#equate.evaluate.pr_auc)(scores, y_true)                             | Average precision: the area under the precision-recall step curve.                                                                                                 |
| [`select_threshold`](_autosummary/equate.evaluate.html.md#equate.evaluate.select_threshold)(scores, y_true, \*[, optimize])   | The score threshold (`score >= t` predicts a match) that maximises `optimize`.                                                                                     |
| [`ranking_metrics`](_autosummary/equate.evaluate.html.md#equate.evaluate.ranking_metrics)(ranked, gold, \*[, ks])            | Recall@k, MRR and MAP for ranked candidate lists.                                                                                                                  |
| [`pairs_to_labels`](_autosummary/equate.evaluate.html.md#equate.evaluate.pairs_to_labels)(pairs, \*, n)                      | Cluster label per record `0..n-1` from the transitive closure of `pairs`.                                                                                          |
| [`labels_to_pairs`](_autosummary/equate.evaluate.html.md#equate.evaluate.labels_to_pairs)(labels)                            | Every within-cluster pair `(i, j)` with `i < j`.                                                                                                                   |
| [`cross_pairs_to_labels`](_autosummary/equate.evaluate.html.md#equate.evaluate.cross_pairs_to_labels)(pairs, \*, n_a, n_b)         | Labels over `A + B` (B's records offset by `n_a`) from two-table `(i, j)` pairs.                                                                                   |
| [`entity_split`](_autosummary/equate.evaluate.html.md#equate.evaluate.entity_split)(entity_ids, \*[, ratios, seed])       | Split records into train / val / test by entity, never by record or pair.                                                                                          |
| [`assert_no_leakage`](_autosummary/equate.evaluate.html.md#equate.evaluate.assert_no_leakage)(entity_ids, \*parts)             | Raise `AssertionError` if any entity has records in more than one of `parts`.                                                                                      |
| [`list_benchmarks`](_autosummary/equate.evaluate.html.md#equate.evaluate.list_benchmarks)()                                  | Names of the registered benchmarks.                                                                                                                                |
| [`load_benchmark`](_autosummary/equate.evaluate.html.md#equate.evaluate.load_benchmark)(name, \*\*config)                   | Build a registered benchmark (`config` goes to its loader).                                                                                                        |
| [`benchmark_matcher`](_autosummary/equate.evaluate.html.md#equate.evaluate.benchmark_matcher)([matcher, on, n_seeds, ...])     | Score `matcher` on unseen-entity test splits of each benchmark in `on`.                                                                                            |
| [`subset_pairs`](_autosummary/equate.evaluate.html.md#equate.evaluate.subset_pairs)(gold, rows_a, rows_b)                 | Gold pairs with both ends in the subset, re-indexed into the subset.                                                                                               |
| [`linearity`](_autosummary/equate.evaluate.html.md#equate.evaluate.linearity)(a, b, gold, \*[, max_pairs])             | Best pairwise F1 of a single threshold on TF-IDF cosine similarity over `a × b`.                                                                                   |
| [`difficulty_profile`](_autosummary/equate.evaluate.html.md#equate.evaluate.difficulty_profile)(a, b, gold)                     | `{'linearity', 'level', 'base_rate', 'n_a', 'n_b', 'n_gold'}` for a matching task.                                                                                 |
| [`data_dir`](_autosummary/equate.evaluate.html.md#equate.evaluate.data_dir)()                                         | The default root of the benchmark cache (not created until something is written).                                                                                  |
| [`default_store`](_autosummary/equate.evaluate.html.md#equate.evaluate.default_store)()                                    | The default benchmark cache: a [`FileStore`](_autosummary/equate.evaluate.html.md#equate.evaluate.FileStore) over [`data_dir()`](_autosummary/equate.evaluate.html.md#equate.evaluate.data_dir).        |
| [`fetch`](_autosummary/equate.evaluate.html.md#equate.evaluate.fetch)(key, source, \*[, store, download, get])     | The bytes of `source`, from `store` if cached, else downloaded and cached.                                                                                         |
| [`abt_buy`](_autosummary/equate.evaluate.html.md#equate.evaluate.abt_buy)(\*\*config)                                | Abt-Buy: 1081 × 1092 product offers, 1097 matches (Leipzig; textual, hard).                                                                                        |
| [`amazon_google`](_autosummary/equate.evaluate.html.md#equate.evaluate.amazon_google)(\*\*config)                          | Amazon-Google: 1363 × 3226 software products, 1300 matches (Leipzig; hard).                                                                                        |
| [`dblp_acm`](_autosummary/equate.evaluate.html.md#equate.evaluate.dblp_acm)(\*\*config)                               | DBLP-ACM: 2616 × 2294 publications, 2224 matches (Leipzig; easy).                                                                                                  |
| [`wdc_products`](_autosummary/equate.evaluate.html.md#equate.evaluate.wdc_products)(\*[, corner_cases, unseen, ...])      | WDC Products as a two-table benchmark with its canonical train/valid/test split.                                                                                   |

### Classes

| [`Scores`](_autosummary/equate.evaluate.html.md#equate.evaluate.Scores)(precision, recall, f1[, support])         | Precision, recall and their harmonic mean, plus what they were computed over.   |
|---------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------|
| [`Split`](_autosummary/equate.evaluate.html.md#equate.evaluate.Split)(train, val, test)                          | Record indices of each part; the entity ids of a part never occur in another.   |
| [`Benchmark`](_autosummary/equate.evaluate.html.md#equate.evaluate.Benchmark)(name, a, b, gold[, meta, splits, ...]) | Two collections and the gold correspondence between them.                       |
| [`BenchmarkReport`](_autosummary/equate.evaluate.html.md#equate.evaluate.BenchmarkReport)(rows[, meta])                    | All runs, plus a per-benchmark summary of mean ± std over seeds.                |
| [`BenchmarkRow`](_autosummary/equate.evaluate.html.md#equate.evaluate.BenchmarkRow)(benchmark, seed, precision, ...)    | One (benchmark, seed) run: the scores, their context, and what they cost.       |
| [`FileStore`](_autosummary/equate.evaluate.html.md#equate.evaluate.FileStore)(root)                                  | A `MutableMapping[str, bytes]` over the files under `root` (dol-style).         |
| [`Source`](_autosummary/equate.evaluate.html.md#equate.evaluate.Source)(url[, sha256])                            | A remote file: where it is, and the SHA-256 its bytes must have.                |

### *class* equate.evaluate.Benchmark(name, a, b, gold, meta=dict(), splits=None, pairs=None, ids=None)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Two collections and the gold correspondence between them.

`gold` holds `(i, j)` pairs: `a[i]` corresponds to `b[j]`. `meta` carries
what a reader needs next to a score — at least `source` and `difficulty`.

Optional, when the suite defines them:

- `splits` — the suite’s canonical record split, `{'train'|'val'|'test':
  (a_indices, b_indices)}`;
- `pairs` — the suite’s labelled candidate pairs, `{'train'|'val'|'test':
  ((i, j, label), ...)}` (the DeepMatcher pair-classification task);
- `ids` — the publisher’s record ids, `{'a': [...], 'b': [...]}` (kept out of
  `meta`, which every report copies).

#### *property* base_rate *: [float](https://docs.python.org/3/builtins/functions.html#float)*

Share of all `a × b` pairs that are true matches.

### *class* equate.evaluate.BenchmarkReport(rows, meta=dict())

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

All runs, plus a per-benchmark summary of mean ± std over seeds.

#### summary()

`{benchmark: {metric: (mean, std), 'base_rate': mean, 'n_seeds': k}}`.

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

#### to_markdown()

One row per benchmark: precision, recall, F1, seconds, base rate, difficulty.

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### *class* equate.evaluate.BenchmarkRow(benchmark, seed, precision, recall, f1, seconds, n_a, n_b, n_gold, base_rate, ci=None)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

One (benchmark, seed) run: the scores, their context, and what they cost.

### *class* equate.evaluate.FileStore(root)

Bases: [`MutableMapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.MutableMapping)

A `MutableMapping[str, bytes]` over the files under `root` (dol-style).

Keys are relative POSIX paths (`'wdc_products/80multi.zip'`) of plain names: no
`..`/`.`/empty segment, backslash, drive or `.part` suffix, so a key cannot escape
`root` on any platform. Writes are atomic even with concurrent writers (a unique
temporary file in the same directory, then a rename), so a reader never sees a
truncated file.

```pycon
>>> import tempfile
>>> s = FileStore(tempfile.mkdtemp())
>>> s['suite/file.csv'] = b'a,b'
>>> list(s), s['suite/file.csv']
(['suite/file.csv'], b'a,b')
```

### *class* equate.evaluate.Scores(precision, recall, f1, support=None)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Precision, recall and their harmonic mean, plus what they were computed over.

```pycon
>>> s = Scores.from_counts(tp=3, n_pred=4, n_true=6)
>>> s.precision, s.recall, round(s.f1, 3)
(0.75, 0.5, 0.6)
>>> s.support
6
```

#### as_dict()

The fields as a plain dict (for tables, JSON, a dataframe row).

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

#### *classmethod* from_counts(`*`, tp, n_pred, n_true)

Build from true-positive, predicted and gold counts.

An empty prediction has precision 1.0 (it asserted nothing false); an empty gold
set has recall 1.0 (there was nothing to find). Both empty is a perfect score.

* **Return type:**
  [`Scores`](_autosummary/equate.evaluate.scores.html.md#equate.evaluate.scores.Scores)

#### *classmethod* from_pr(precision, recall, `*`, support=None)

Build from precision and recall; F1 is derived, so it can never disagree.

* **Return type:**
  [`Scores`](_autosummary/equate.evaluate.scores.html.md#equate.evaluate.scores.Scores)

#### support *: [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)[[int](https://docs.python.org/3/builtins/functions.html#int)]* *= None*

the size of the gold side (true pairs, or records for a cluster metric)

### *class* equate.evaluate.Source(url, sha256=None)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

A remote file: where it is, and the SHA-256 its bytes must have.

`sha256=None` skips the integrity check (for a file whose publisher re-issues it).

### *class* equate.evaluate.Split(train, val, test)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Record indices of each part; the entity ids of a part never occur in another.

### equate.evaluate.abt_buy(\*\*config)

Abt-Buy: 1081 × 1092 product offers, 1097 matches (Leipzig; textual, hard).

* **Return type:**
  [`Benchmark`](_autosummary/equate.evaluate.benchmark.html.md#equate.evaluate.benchmark.Benchmark)

### equate.evaluate.amazon_google(\*\*config)

Amazon-Google: 1363 × 3226 software products, 1300 matches (Leipzig; hard).

* **Return type:**
  [`Benchmark`](_autosummary/equate.evaluate.benchmark.html.md#equate.evaluate.benchmark.Benchmark)

### equate.evaluate.assert_no_leakage(entity_ids, \*parts)

Raise `AssertionError` if any entity has records in more than one of `parts`.

```pycon
>>> assert_no_leakage([0, 0, 1], [0], [1])
Traceback (most recent call last):
    ...
AssertionError: entity 0 appears in parts 0 and 1 — the split leaks it
```

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

### equate.evaluate.bcubed(pred_labels, true_labels)

B³ precision / recall / F1 — the default cluster metric.

Per record: precision is the share of its predicted cluster that truly belongs with
it, recall the share of its true cluster that the prediction kept with it; both are
averaged over records.

```pycon
>>> s = bcubed([0, 0, 1, 1], [0, 0, 0, 1])
>>> round(s.precision, 3), round(s.recall, 3)
(0.75, 0.667)
```

* **Return type:**
  [`Scores`](_autosummary/equate.evaluate.scores.html.md#equate.evaluate.scores.Scores)

### equate.evaluate.benchmark_matcher(matcher=None, `*`, on=('toy_names',), n_seeds=3, ratios=(0.6, 0.2, 0.2), fit=None, split='auto', ci='auto', n_boot=1000, ci_seed=0)

Score `matcher` on unseen-entity test splits of each benchmark in `on`.

`matcher(a, b)` returns `(i, j)` pairs (a [`Matching`](_autosummary/equate.base.html.md#equate.base.Matching)
qualifies); the default is `equate.match()`. `on` is a benchmark name, a
[`Benchmark`](_autosummary/equate.evaluate.html.md#equate.evaluate.Benchmark), or an iterable of either. Scores are pairwise; a seed whose test
part has no gold pair is skipped with a warning, and a benchmark with no scorable
seed is an error. For each of `n_seeds` seeds the records of `a + b`
are split by entity (`ratios` = train/val/test); only the **test** part is
matched and scored, so a test entity was never seen in training.

`fit(train_a, train_b, train_pairs, val_a, val_b, val_pairs) -> matcher` makes the
harness train per seed: it gets the train and validation parts only (the split is
asserted leak-free first), and the matcher it returns is scored on test. Choose a
threshold on the validation part there ([`select_threshold()`](_autosummary/equate.evaluate.html.md#equate.evaluate.select_threshold)),
never on test.

`split` chooses the parts: `'entity'` is the seeded entity split above;
`'canonical'` uses the benchmark’s own `splits` (one run, `n_seeds` and
`ratios` ignored; no entity-leakage assertion, since a suite’s *seen-entity*
variants share entities across parts by design); `'auto'` (default) is canonical
when the benchmark has `splits`, else entity.

`ci` adds a **bootstrap confidence interval** to each row (doc 14 §7.4): the test
*entities* are resampled `n_boot` times (a cluster bootstrap: an entity’s pairs move
together) and the percentile interval of precision, recall and F1 is kept in
`BenchmarkRow.ci`. `'auto'` (default) computes a 95 % interval only for a
single-run benchmark — a canonical split has no seed spread, and a 500-pair test set
leaves a few points of F1 within noise; a level (`0.9`) computes it for every row;
`None` never. The resampling is seeded (`ci_seed`), so a report is reproducible.
A percentile interval cannot show uncertainty at a 0/1 boundary: a perfect run reads
`1.000 [1.000, 1.000]` — that is “no resample found an error”, not certainty.

```pycon
>>> report = benchmark_matcher(n_seeds=2)
>>> s = report.summary()['toy_names']
>>> s['f1'][0] > 0.8, s['n_seeds']
(True, 2)
```

* **Return type:**
  [`BenchmarkReport`](_autosummary/equate.evaluate.benchmark.html.md#equate.evaluate.benchmark.BenchmarkReport)

### equate.evaluate.blocking_metrics(candidate_pairs, true_pairs, `*`, n_a, n_b=None)

Return `{pair_completeness, reduction_ratio, pairs_quality, n_candidates}`.

- **pair_completeness (PC)** = `|candidates ∩ true| / |true|` — blocking *recall*
  (upper-bounds end-to-end recall);
- **reduction_ratio (RR)** = `1 - |candidates| / |all pairs|` — how much blocking pruned;
- **pairs_quality (PQ)** = `|candidates ∩ true| / |candidates|` — blocking *precision*.

`n_b=None` means a self-join (dedup) over `n_a` items, so
`|all pairs| = n_a*(n_a-1)/2`; otherwise `|all pairs| = n_a*n_b`. For a self-join,
pairs are canonicalized to unordered `(min, max)` so orientation doesn’t matter and
`(i, j)` / `(j, i)` count once. Empty `true_pairs` yields `pair_completeness=1.0`
(vacuously perfect recall); `reduction_ratio` is clamped to `[0, 1]`.

```pycon
>>> m = blocking_metrics([(0, 0), (1, 1)], [(0, 0), (1, 1), (2, 2)], n_a=3, n_b=3)
>>> round(m['pair_completeness'], 2), round(m['pairs_quality'], 2)
(0.67, 1.0)
```

### equate.evaluate.bootstrap_ci(pred, gold, left_entities, `*`, level=0.95, n_boot=1000, seed=0)

Percentile bootstrap interval of pairwise precision, recall and F1.

`pred` / `gold` are `(i, j)` pairs; `left_entities[i]` is the entity of left
record `i`. Entities (not pairs) are resampled with replacement and each pair is
weighted by how often its **left** record’s entity was drawn, so the pairs of one
entity succeed or fail together (a false positive counts against the entity of its
left record; entities with no left record in the test part are not resampled).

A resample with no predicted pair has no precision, and one with no gold pair no
recall: those resamples are left out of that metric’s interval (scoring them 1.0, as
[`Scores`](_autosummary/equate.evaluate.html.md#equate.evaluate.Scores) does for a whole empty run, would inflate it). An
interval with no valid resample is `(nan, nan)`. Returns `{'precision': (lo,
hi), 'recall': ..., 'f1': ...}`. Memory is bounded: resamples are drawn in chunks.

```pycon
>>> ci = bootstrap_ci({(0, 0), (1, 1)}, {(0, 0), (1, 2)}, ['e0', 'e1'], n_boot=200)
>>> ci['precision'][0] <= 0.5 <= ci['precision'][1]
True
```

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

### equate.evaluate.ceaf(pred_labels, true_labels, `*`, variant='entity', matcher='optimal')

CEAF: score the best one-to-one alignment of predicted to true clusters.

`variant='entity'` (CEAF-e, φ4) weighs each aligned pair by
`2|K∩R| / (|K|+|R|)` and normalises by the number of clusters;
`variant='mention'` (CEAF-m, φ3) weighs by `|K∩R|` and normalises by the
number of records. The alignment is a maximum-weight assignment, resolved through
equate’s [`matchers`](_autosummary/equate.matching.html.md#equate.matching.matchers) registry (`matcher`), never a
private Hungarian.

```pycon
>>> round(ceaf([0, 0, 1, 1], [0, 0, 0, 1]).f1, 3)
0.733
```

* **Return type:**
  [`Scores`](_autosummary/equate.evaluate.scores.html.md#equate.evaluate.scores.Scores)

### equate.evaluate.cluster_metrics(pred_labels, true_labels, `*`, backend='auto')

B³ (the headline), CEAF-e, ARI, V-measure, homogeneity and completeness.

`backend='auto'` uses `sklearn.metrics` for ARI / V-measure when sklearn is
installed and the numpy implementations otherwise; `'numpy'` forces the latter,
`'sklearn'` requires the former. The two agree; the choice only exists so the
core install needs neither.

```pycon
>>> m = cluster_metrics([0, 0, 1, 1], [0, 0, 0, 1], backend='numpy')
>>> sorted(m)
['ari', 'b3_f1', 'b3_precision', 'b3_recall', 'ceaf_e_f1', 'completeness',
 'homogeneity', 'v_measure']
```

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

### equate.evaluate.cross_pairs_to_labels(pairs, `*`, n_a, n_b)

Labels over `A + B` (B’s records offset by `n_a`) from two-table `(i, j)` pairs.

The bridge from a matching between two collections to the entity view a cluster
metric or an entity split needs.

```pycon
>>> cross_pairs_to_labels([(0, 1)], n_a=2, n_b=2)
[0, 1, 2, 0]
```

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`int`](https://docs.python.org/3/builtins/functions.html#int)]

### equate.evaluate.data_dir()

The default root of the benchmark cache (not created until something is written).

* **Return type:**
  [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)

### equate.evaluate.dblp_acm(\*\*config)

DBLP-ACM: 2616 × 2294 publications, 2224 matches (Leipzig; easy).

* **Return type:**
  [`Benchmark`](_autosummary/equate.evaluate.benchmark.html.md#equate.evaluate.benchmark.Benchmark)

### equate.evaluate.default_store()

The default benchmark cache: a [`FileStore`](_autosummary/equate.evaluate.html.md#equate.evaluate.FileStore) over [`data_dir()`](_autosummary/equate.evaluate.html.md#equate.evaluate.data_dir).

* **Return type:**
  [`FileStore`](_autosummary/equate.evaluate.store.html.md#equate.evaluate.store.FileStore)

### equate.evaluate.difficulty_profile(a, b, gold)

`{'linearity', 'level', 'base_rate', 'n_a', 'n_b', 'n_gold'}` for a matching task.

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

### equate.evaluate.entity_split(entity_ids, `*`, ratios=(0.6, 0.2, 0.2), seed=0)

Split records into train / val / test by entity, never by record or pair.

`entity_ids[i]` is record `i`’s true entity (e.g. from
[`cross_pairs_to_labels()`](_autosummary/equate.evaluate.html.md#equate.evaluate.cross_pairs_to_labels) over a two-table gold matching).
Entities, not records, are shuffled (`seed`) and cut by `ratios`, so the parts
are disjoint in entities and roughly — not exactly — proportional in records.

```pycon
>>> s = entity_split([0, 0, 1, 1, 2, 3, 4, 4, 5, 6], seed=1)
>>> assert_no_leakage([0, 0, 1, 1, 2, 3, 4, 4, 5, 6], s.train, s.test)
>>> sorted(s.train + s.val + s.test) == list(range(10))
True
```

* **Return type:**
  [`Split`](_autosummary/equate.evaluate.split.html.md#equate.evaluate.split.Split)

### equate.evaluate.fetch(key, source, `*`, store=None, download=True, get=None)

The bytes of `source`, from `store` if cached, else downloaded and cached.

The bytes are checked against `source.sha256` **every time**, cached or not: a
cached copy that no longer matches (corrupted on disk, or a pin updated for a
re-issued file) is downloaded again; a download that does not match raises
`ValueError` and nothing is written. With `download=False` a missing or stale
key raises `FileNotFoundError` instead of reaching the network. `get(url) ->
bytes` is the downloader (default `http_get()`).

* **Return type:**
  [`bytes`](https://docs.python.org/3/builtins/stdtypes.html#bytes)

### equate.evaluate.gmd(pred_labels, true_labels, \*, merge_cost=<function unit_cost>, split_cost=<function unit_cost>)

Generalized merge distance: the cost of the splits and merges that turn the
predicted clustering into the true one (Menestrina, Whang & Garcia-Molina, VLDB 2010).

`split_cost(x, y)` prices splitting a cluster of `x + y` records into `x` and
`y`; `merge_cost(x, y)` merging an `x`- and a `y`-record cluster. The defaults
([`unit_cost()`](_autosummary/equate.evaluate.html.md#equate.evaluate.unit_cost)) count operations; [`pair_cost()`](_autosummary/equate.evaluate.html.md#equate.evaluate.pair_cost) for both gives the pairwise
error count; [`linear_cost()`](_autosummary/equate.evaluate.html.md#equate.evaluate.linear_cost) `(k1, k2)` is `k1 + k2·x·y`. Unlike F-measures it
is a distance (`0` = identical), and its costs let an application say whether a
wrong merge hurts more than a missed one. Linear time.

As in the paper, this is the cost of the *legal* path — split each predicted cluster
along the true clusters, then merge the pieces of each true cluster — and the costs
must be **operation-order independent** (constant, `k·x·y`, or `k1 + k2·x·y`):
for other costs the result can depend on the labels’ names. With unit costs a path
that merges first can occasionally be cheaper; GMD is defined as the legal path.

```pycon
>>> gmd([0, 0, 1, 1], [0, 0, 0, 1])   # split {2, 3}, merge {2} into {0, 1}
2.0
>>> gmd([0, 0, 1, 1], [0, 0, 0, 1], merge_cost=pair_cost, split_cost=pair_cost)
3.0
```

* **Return type:**
  [`float`](https://docs.python.org/3/builtins/functions.html#float)

### equate.evaluate.labels_to_pairs(labels)

Every within-cluster pair `(i, j)` with `i < j`.

```pycon
>>> sorted(labels_to_pairs([0, 0, 1, 0]))
[(0, 1), (0, 3), (1, 3)]
```

* **Return type:**
  [`set`](https://docs.python.org/3/builtins/stdtypes.html#set)[[`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`int`](https://docs.python.org/3/builtins/functions.html#int), [`int`](https://docs.python.org/3/builtins/functions.html#int)]]

### equate.evaluate.linear_cost(k1=0.0, k2=1.0)

A cost `k1 + k2 * x * y` — the order-independent family GMD is defined for.

```pycon
>>> linear_cost(1, 0)(3, 4), linear_cost(0, 1)(3, 4)
(1.0, 12.0)
```

* **Return type:**
  [`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)

### equate.evaluate.linearity(a, b, gold, `*`, max_pairs=10000000)

Best pairwise F1 of a single threshold on TF-IDF cosine similarity over `a × b`.

Records (mappings) are compared through their joined values. Ties are cut together
(a threshold cannot split equal scores). `0.0` when there is nothing to find.
Every pair is scored densely (peak ~130 bytes per pair), so inputs over `max_pairs`
pairs raise `ValueError` rather than exhaust memory; raise the limit knowingly.

```pycon
>>> round(linearity(['apple pie', 'kiwi'], ['kiwi', 'apple pie'], {(0, 1), (1, 0)}), 2)
1.0
```

* **Return type:**
  [`float`](https://docs.python.org/3/builtins/functions.html#float)

### equate.evaluate.list_benchmarks()

Names of the registered benchmarks.

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

### equate.evaluate.load_benchmark(name, \*\*config)

Build a registered benchmark (`config` goes to its loader).

* **Return type:**
  [`Benchmark`](_autosummary/equate.evaluate.benchmark.html.md#equate.evaluate.benchmark.Benchmark)

### equate.evaluate.pair_cost(x, y)

Cost `x * y`: the record pairs a split separates or a merge joins — with it,
GMD equals the number of pairwise errors (false positives + false negatives).

* **Return type:**
  [`float`](https://docs.python.org/3/builtins/functions.html#float)

### equate.evaluate.pairs_to_labels(pairs, `*`, n)

Cluster label per record `0..n-1` from the transitive closure of `pairs`.

Labels are canonical: numbered in order of each cluster’s smallest record, so two
pair sets that induce the same partition give equal label lists. A record no pair
mentions is a singleton.

```pycon
>>> pairs_to_labels([(0, 1), (1, 2), (4, 5)], n=6)
[0, 0, 0, 1, 2, 2]
```

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`int`](https://docs.python.org/3/builtins/functions.html#int)]

### equate.evaluate.pairwise_prf(pred_pairs, true_pairs, `*`, self_join=False)

Pairwise precision / recall / F1 of predicted pairs against gold pairs.

`self_join=True` (deduplication within one collection) treats `(i, j)` and
`(j, i)` as one pair and drops `(i, i)`; otherwise pairs are `(row of A, row
of B)` and orientation matters.

```pycon
>>> s = pairwise_prf([(0, 0), (1, 2)], [(0, 0), (1, 1)])
>>> s.precision, s.recall, s.support
(0.5, 0.5, 2)
```

* **Return type:**
  [`Scores`](_autosummary/equate.evaluate.scores.html.md#equate.evaluate.scores.Scores)

### equate.evaluate.pr_auc(scores, y_true)

Average precision: the area under the precision-recall step curve.

Records with tied scores enter the ranking together (one threshold step), so the
figure does not depend on the input order of ties. No positives → `nan`.

```pycon
>>> round(pr_auc([0.9, 0.8, 0.7, 0.1], [1, 0, 1, 0]), 3)
0.833
```

* **Return type:**
  [`float`](https://docs.python.org/3/builtins/functions.html#float)

### equate.evaluate.ranking_metrics(ranked, gold, `*`, ks=(1, 5, 10))

Recall@k, MRR and MAP for ranked candidate lists.

`ranked[q]` is query `q`’s candidates, best first; `gold[q]` is its true match
or a collection of them. Queries with no gold are skipped; a query whose gold never
appears contributes 0.

```pycon
>>> m = ranking_metrics({'a': ['x', 'y'], 'b': ['z', 'w']}, {'a': 'y', 'b': 'z'}, ks=(1,))
>>> m['recall_at_1'], m['mrr']
(0.5, 0.75)
```

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

### equate.evaluate.select_threshold(scores, y_true, `*`, optimize='f1')

The score threshold (`score >= t` predicts a match) that maximises `optimize`.

Pass **validation** scores and labels. `optimize` is `'f1'`, `'precision'` or
`'recall'`; ties go to the higher threshold (fewer predicted matches). Returns the
threshold and the [`Scores`](_autosummary/equate.evaluate.html.md#equate.evaluate.Scores) it achieves on the data it was chosen on — which
are therefore optimistic, and are not a test result.

```pycon
>>> t, s = select_threshold([0.9, 0.8, 0.4, 0.3], [1, 1, 0, 1])
>>> t, round(s.f1, 3)
(0.3, 0.857)
```

* **Return type:**
  [`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`float`](https://docs.python.org/3/builtins/functions.html#float), [`Scores`](_autosummary/equate.evaluate.scores.html.md#equate.evaluate.scores.Scores)]

### equate.evaluate.subset_pairs(gold, rows_a, rows_b)

Gold pairs with both ends in the subset, re-indexed into the subset.

```pycon
>>> sorted(subset_pairs({(0, 1), (2, 0)}, [2, 0], [0, 1]))
[(0, 0), (1, 1)]
```

### equate.evaluate.unit_cost(x, y)

Cost 1 per split or merge, whatever the sizes (GMD counts operations).

* **Return type:**
  [`float`](https://docs.python.org/3/builtins/functions.html#float)

### equate.evaluate.wdc_products(`*`, corner_cases=80, unseen=100, dev_size='large', seed=0, store=None, download=True, get=None, verify=True, profile=True)

WDC Products as a two-table benchmark with its canonical train/valid/test split.

The defaults pick the hardest generalization variant — 80 % corner cases, every test
entity unseen in training (research doc 14, §7.6) — with the large development set.
Gold pairs every `a`/`b` offer of the same product, across parts too (a seen test
product matches its training offers); only the test-part gold is scored. Row order
within each part is shuffled with `seed`. `meta['leakage']` counts test offers
that also appear, identically, in train or valid. WDC’s own files have such overlap:
hundreds in the 50 %-unseen variants, a few in valid for 0 %. A warning says so.

* **Return type:**
  [`Benchmark`](_autosummary/equate.evaluate.benchmark.html.md#equate.evaluate.benchmark.Benchmark)

### Modules

| [`suites`](_autosummary/equate.evaluate.suites.html.md#module-equate.evaluate.suites)         | Loaders for the standard matching benchmarks, fetched on first use into a store.        |
|-----------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------|
| [`benchmark`](_autosummary/equate.evaluate.benchmark.html.md#module-equate.evaluate.benchmark)   | Self-benchmarking: a benchmark registry and an honest-by-default harness.               |
| [`difficulty`](_autosummary/equate.evaluate.difficulty.html.md#module-equate.evaluate.difficulty) | How hard is a benchmark? A measured difficulty profile to print next to a score.        |
| [`labels`](_autosummary/equate.evaluate.labels.html.md#module-equate.evaluate.labels)         | Convert between the two granularities: pairs and cluster labels.                        |
| [`metrics`](_autosummary/equate.evaluate.metrics.html.md#module-equate.evaluate.metrics)       | Pairwise and cluster-level match metrics, dependency-light.                             |
| [`ranking`](_autosummary/equate.evaluate.ranking.html.md#module-equate.evaluate.ranking)       | Threshold-free and ranking metrics, and threshold selection as its own step.            |
| [`scores`](_autosummary/equate.evaluate.scores.html.md#module-equate.evaluate.scores)         | The one score type every metric returns: precision and recall, never F1 alone.          |
| [`split`](_autosummary/equate.evaluate.split.html.md#module-equate.evaluate.split)           | Leakage-aware splitting: split over entities, so test entities are unseen.              |
| [`store`](_autosummary/equate.evaluate.store.html.md#module-equate.evaluate.store)           | Where downloaded benchmark data lives: a store (a `MutableMapping`), never the package. |


# _autosummary/equate.evaluate.suites.html.md

# equate.evaluate.suites

Loaders for the standard matching benchmarks, fetched on first use into a store.

Registered in `benchmarks` (research doc 14, §6 and §8.3):

- `abt_buy`, `amazon_google`, `dblp_acm` — the product and bibliographic tables the
  Magellan / DeepMatcher suite made standard. `source='leipzig'` (default) loads the
  original tables of the Leipzig database group with their **complete** gold mapping
  (CC BY 4.0). `source='deepmatcher'` (named `<suite>_deepmatcher`, so a report keeps
  the two apart) loads DeepMatcher’s preprocessed tables with its
  canonical labelled train/valid/test pairs in `Benchmark.pairs`; its gold is the
  labelled positives only, which misses true matches its blocking dropped (`meta`
  says how many), so it is the source for comparing pair classifiers with published
  numbers, not for scoring whole-table matching.
- `wdc_products` — WDC Products (Peeters, Der & Bizer 2024), the difficulty-controlled
  product benchmark: `corner_cases` (80/50/20 %), `unseen` (0/50/100 % of test
  entities absent from training) and `dev_size` (small/medium/large). Built from its
  multi-class files, with its train/valid/test sets as `Benchmark.splits`.

Every loader takes `store=` (any `MutableMapping`; default
[`default_store()`](_autosummary/equate.evaluate.store.html.md#equate.evaluate.store.default_store)), `download=`, `get=` (the downloader)
and `verify=` (check the pinned SHA-256, on every read — default on; off only for a
trusted mirror), puts the publisher’s record ids in `Benchmark.ids`, and fills `meta` with
`source`, `license`, a `difficulty` sentence and a measured `difficulty_profile`
([`difficulty_profile()`](_autosummary/equate.evaluate.difficulty.html.md#equate.evaluate.difficulty.difficulty_profile), cached in the store).

### Module Attributes

| [`MAGELLAN_SOURCES`](_autosummary/equate.evaluate.suites.html.md#equate.evaluate.suites.MAGELLAN_SOURCES)   | the selectable sources of the three Magellan/DeepMatcher tables   |
|---------------------------------------------------------------------|-------------------------------------------------------------------|

### Functions

| [`abt_buy`](_autosummary/equate.evaluate.suites.html.md#equate.evaluate.suites.abt_buy)(\*\*config)                           | Abt-Buy: 1081 × 1092 product offers, 1097 matches (Leipzig; textual, hard).      |
|------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------|
| [`amazon_google`](_autosummary/equate.evaluate.suites.html.md#equate.evaluate.suites.amazon_google)(\*\*config)                     | Amazon-Google: 1363 × 3226 software products, 1300 matches (Leipzig; hard).      |
| [`dblp_acm`](_autosummary/equate.evaluate.suites.html.md#equate.evaluate.suites.dblp_acm)(\*\*config)                          | DBLP-ACM: 2616 × 2294 publications, 2224 matches (Leipzig; easy).                |
| [`wdc_products`](_autosummary/equate.evaluate.suites.html.md#equate.evaluate.suites.wdc_products)(\*[, corner_cases, unseen, ...]) | WDC Products as a two-table benchmark with its canonical train/valid/test split. |

### equate.evaluate.suites.MAGELLAN_SOURCES *= ('leipzig', 'deepmatcher')*

the selectable sources of the three Magellan/DeepMatcher tables

### equate.evaluate.suites.abt_buy(\*\*config)

Abt-Buy: 1081 × 1092 product offers, 1097 matches (Leipzig; textual, hard).

* **Return type:**
  [`Benchmark`](_autosummary/equate.evaluate.benchmark.html.md#equate.evaluate.benchmark.Benchmark)

### equate.evaluate.suites.amazon_google(\*\*config)

Amazon-Google: 1363 × 3226 software products, 1300 matches (Leipzig; hard).

* **Return type:**
  [`Benchmark`](_autosummary/equate.evaluate.benchmark.html.md#equate.evaluate.benchmark.Benchmark)

### equate.evaluate.suites.dblp_acm(\*\*config)

DBLP-ACM: 2616 × 2294 publications, 2224 matches (Leipzig; easy).

* **Return type:**
  [`Benchmark`](_autosummary/equate.evaluate.benchmark.html.md#equate.evaluate.benchmark.Benchmark)

### equate.evaluate.suites.wdc_products(`*`, corner_cases=80, unseen=100, dev_size='large', seed=0, store=None, download=True, get=None, verify=True, profile=True)

WDC Products as a two-table benchmark with its canonical train/valid/test split.

The defaults pick the hardest generalization variant — 80 % corner cases, every test
entity unseen in training (research doc 14, §7.6) — with the large development set.
Gold pairs every `a`/`b` offer of the same product, across parts too (a seen test
product matches its training offers); only the test-part gold is scored. Row order
within each part is shuffled with `seed`. `meta['leakage']` counts test offers
that also appear, identically, in train or valid. WDC’s own files have such overlap:
hundreds in the 50 %-unseen variants, a few in valid for 0 %. A warning says so.

* **Return type:**
  [`Benchmark`](_autosummary/equate.evaluate.benchmark.html.md#equate.evaluate.benchmark.Benchmark)


# _autosummary/equate.evaluate.benchmark.html.md

# equate.evaluate.benchmark

Self-benchmarking: a benchmark registry and an honest-by-default harness.

[`benchmark_matcher()`](_autosummary/equate.evaluate.benchmark.html.md#equate.evaluate.benchmark.benchmark_matcher) is where “measure honestly” becomes the path of least
resistance (research doc 14, §8.4): it splits **by entity** so test entities are unseen,
fits a trainable matcher on train only (and asserts the split did not leak), scores the
test part only, reports the test **base rate** and a **cost column** (wall-clock seconds)
next to every score, and repeats over seeds so a number comes with its spread. A seed
whose test part holds no gold pair is skipped with a warning rather than scored as a
vacuous perfect 1.0.

The scores are **pairwise** (precision, recall, F1). B³ is deliberately not reported for
a two-table matching: every unmatched record is a singleton there, and singletons score
well under B³ whatever the matcher did — an empty prediction would read ~0.75.

Benchmarks are a registry, so adding one is registering a loader, not editing the core.
The built-in `toy_names` is generated (no download, deterministic): enough to exercise a
matcher and this harness in CI. The standard suites — `abt_buy`, `amazon_google`,
`dblp_acm` and `wdc_products` — are registered by [`equate.evaluate.suites`](_autosummary/equate.evaluate.suites.html.md#module-equate.evaluate.suites) and
download on first use into a store ([`equate.evaluate.store`](_autosummary/equate.evaluate.store.html.md#module-equate.evaluate.store)), never the package.

A benchmark that ships its own **canonical split** (WDC Products’ unseen-entity test sets)
carries it in `Benchmark.splits`, and [`benchmark_matcher()`](_autosummary/equate.evaluate.benchmark.html.md#equate.evaluate.benchmark.benchmark_matcher) uses it by default
(`split='auto'`): the suite’s designers chose those test sets to control difficulty, and
published numbers are measured on them.

### Module Attributes

| [`benchmarks`](_autosummary/equate.evaluate.benchmark.html.md#equate.evaluate.benchmark.benchmarks)   | name -> factory(\*\*config) returning a [`Benchmark`](_autosummary/equate.evaluate.benchmark.html.md#equate.evaluate.benchmark.Benchmark)   |
|---------------------------------------------------------------|------------------------------------------------------------------------------------------------------|

### Functions

| [`benchmark_matcher`](_autosummary/equate.evaluate.benchmark.html.md#equate.evaluate.benchmark.benchmark_matcher)([matcher, on, n_seeds, ...])     | Score `matcher` on unseen-entity test splits of each benchmark in `on`.   |
|-----------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------|
| [`bootstrap_ci`](_autosummary/equate.evaluate.benchmark.html.md#equate.evaluate.benchmark.bootstrap_ci)(pred, gold, left_entities, \*[, ...]) | Percentile bootstrap interval of pairwise precision, recall and F1.       |
| [`list_benchmarks`](_autosummary/equate.evaluate.benchmark.html.md#equate.evaluate.benchmark.list_benchmarks)()                                  | Names of the registered benchmarks.                                       |
| [`load_benchmark`](_autosummary/equate.evaluate.benchmark.html.md#equate.evaluate.benchmark.load_benchmark)(name, \*\*config)                   | Build a registered benchmark (`config` goes to its loader).               |
| [`subset_pairs`](_autosummary/equate.evaluate.benchmark.html.md#equate.evaluate.benchmark.subset_pairs)(gold, rows_a, rows_b)                 | Gold pairs with both ends in the subset, re-indexed into the subset.      |

### Classes

| [`Benchmark`](_autosummary/equate.evaluate.benchmark.html.md#equate.evaluate.benchmark.Benchmark)(name, a, b, gold[, meta, splits, ...])   | Two collections and the gold correspondence between them.                 |
|-----------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------|
| [`BenchmarkReport`](_autosummary/equate.evaluate.benchmark.html.md#equate.evaluate.benchmark.BenchmarkReport)(rows[, meta])                      | All runs, plus a per-benchmark summary of mean ± std over seeds.          |
| [`BenchmarkRow`](_autosummary/equate.evaluate.benchmark.html.md#equate.evaluate.benchmark.BenchmarkRow)(benchmark, seed, precision, ...)      | One (benchmark, seed) run: the scores, their context, and what they cost. |

### *class* equate.evaluate.benchmark.Benchmark(name, a, b, gold, meta=dict(), splits=None, pairs=None, ids=None)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Two collections and the gold correspondence between them.

`gold` holds `(i, j)` pairs: `a[i]` corresponds to `b[j]`. `meta` carries
what a reader needs next to a score — at least `source` and `difficulty`.

Optional, when the suite defines them:

- `splits` — the suite’s canonical record split, `{'train'|'val'|'test':
  (a_indices, b_indices)}`;
- `pairs` — the suite’s labelled candidate pairs, `{'train'|'val'|'test':
  ((i, j, label), ...)}` (the DeepMatcher pair-classification task);
- `ids` — the publisher’s record ids, `{'a': [...], 'b': [...]}` (kept out of
  `meta`, which every report copies).

#### *property* base_rate *: [float](https://docs.python.org/3/builtins/functions.html#float)*

Share of all `a × b` pairs that are true matches.

### *class* equate.evaluate.benchmark.BenchmarkReport(rows, meta=dict())

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

All runs, plus a per-benchmark summary of mean ± std over seeds.

#### summary()

`{benchmark: {metric: (mean, std), 'base_rate': mean, 'n_seeds': k}}`.

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

#### to_markdown()

One row per benchmark: precision, recall, F1, seconds, base rate, difficulty.

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### *class* equate.evaluate.benchmark.BenchmarkRow(benchmark, seed, precision, recall, f1, seconds, n_a, n_b, n_gold, base_rate, ci=None)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

One (benchmark, seed) run: the scores, their context, and what they cost.

### equate.evaluate.benchmark.benchmark_matcher(matcher=None, `*`, on=('toy_names',), n_seeds=3, ratios=(0.6, 0.2, 0.2), fit=None, split='auto', ci='auto', n_boot=1000, ci_seed=0)

Score `matcher` on unseen-entity test splits of each benchmark in `on`.

`matcher(a, b)` returns `(i, j)` pairs (a [`Matching`](_autosummary/equate.base.html.md#equate.base.Matching)
qualifies); the default is `equate.match()`. `on` is a benchmark name, a
[`Benchmark`](_autosummary/equate.evaluate.benchmark.html.md#equate.evaluate.benchmark.Benchmark), or an iterable of either. Scores are pairwise; a seed whose test
part has no gold pair is skipped with a warning, and a benchmark with no scorable
seed is an error. For each of `n_seeds` seeds the records of `a + b`
are split by entity (`ratios` = train/val/test); only the **test** part is
matched and scored, so a test entity was never seen in training.

`fit(train_a, train_b, train_pairs, val_a, val_b, val_pairs) -> matcher` makes the
harness train per seed: it gets the train and validation parts only (the split is
asserted leak-free first), and the matcher it returns is scored on test. Choose a
threshold on the validation part there ([`select_threshold()`](_autosummary/equate.evaluate.html.md#equate.evaluate.select_threshold)),
never on test.

`split` chooses the parts: `'entity'` is the seeded entity split above;
`'canonical'` uses the benchmark’s own `splits` (one run, `n_seeds` and
`ratios` ignored; no entity-leakage assertion, since a suite’s *seen-entity*
variants share entities across parts by design); `'auto'` (default) is canonical
when the benchmark has `splits`, else entity.

`ci` adds a **bootstrap confidence interval** to each row (doc 14 §7.4): the test
*entities* are resampled `n_boot` times (a cluster bootstrap: an entity’s pairs move
together) and the percentile interval of precision, recall and F1 is kept in
`BenchmarkRow.ci`. `'auto'` (default) computes a 95 % interval only for a
single-run benchmark — a canonical split has no seed spread, and a 500-pair test set
leaves a few points of F1 within noise; a level (`0.9`) computes it for every row;
`None` never. The resampling is seeded (`ci_seed`), so a report is reproducible.
A percentile interval cannot show uncertainty at a 0/1 boundary: a perfect run reads
`1.000 [1.000, 1.000]` — that is “no resample found an error”, not certainty.

```pycon
>>> report = benchmark_matcher(n_seeds=2)
>>> s = report.summary()['toy_names']
>>> s['f1'][0] > 0.8, s['n_seeds']
(True, 2)
```

* **Return type:**
  [`BenchmarkReport`](_autosummary/equate.evaluate.benchmark.html.md#equate.evaluate.benchmark.BenchmarkReport)

### equate.evaluate.benchmark.benchmarks *= <equate.registry.Registry object>*

name -> factory(\*\*config) returning a [`Benchmark`](_autosummary/equate.evaluate.benchmark.html.md#equate.evaluate.benchmark.Benchmark)

### equate.evaluate.benchmark.bootstrap_ci(pred, gold, left_entities, `*`, level=0.95, n_boot=1000, seed=0)

Percentile bootstrap interval of pairwise precision, recall and F1.

`pred` / `gold` are `(i, j)` pairs; `left_entities[i]` is the entity of left
record `i`. Entities (not pairs) are resampled with replacement and each pair is
weighted by how often its **left** record’s entity was drawn, so the pairs of one
entity succeed or fail together (a false positive counts against the entity of its
left record; entities with no left record in the test part are not resampled).

A resample with no predicted pair has no precision, and one with no gold pair no
recall: those resamples are left out of that metric’s interval (scoring them 1.0, as
[`Scores`](_autosummary/equate.evaluate.html.md#equate.evaluate.Scores) does for a whole empty run, would inflate it). An
interval with no valid resample is `(nan, nan)`. Returns `{'precision': (lo,
hi), 'recall': ..., 'f1': ...}`. Memory is bounded: resamples are drawn in chunks.

```pycon
>>> ci = bootstrap_ci({(0, 0), (1, 1)}, {(0, 0), (1, 2)}, ['e0', 'e1'], n_boot=200)
>>> ci['precision'][0] <= 0.5 <= ci['precision'][1]
True
```

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

### equate.evaluate.benchmark.list_benchmarks()

Names of the registered benchmarks.

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

### equate.evaluate.benchmark.load_benchmark(name, \*\*config)

Build a registered benchmark (`config` goes to its loader).

* **Return type:**
  [`Benchmark`](_autosummary/equate.evaluate.benchmark.html.md#equate.evaluate.benchmark.Benchmark)

### equate.evaluate.benchmark.subset_pairs(gold, rows_a, rows_b)

Gold pairs with both ends in the subset, re-indexed into the subset.

```pycon
>>> sorted(subset_pairs({(0, 1), (2, 0)}, [2, 0], [0, 1]))
[(0, 0), (1, 1)]
```


# _autosummary/equate.evaluate.difficulty.html.md

# equate.evaluate.difficulty

How hard is a benchmark? A measured difficulty profile to print next to a score.

The popular matching benchmarks are mostly *easy*: a single similarity threshold already
separates their matches from their non-matches (Papadakis et al. 2023, “degree of
linearity”; Primpeli & Bizer 2020 — research doc 14, §7.6). So a 98% F1 means little
until you know what a trivial matcher gets. [`linearity()`](_autosummary/equate.evaluate.difficulty.html.md#equate.evaluate.difficulty.linearity) is that trivial matcher’s
best case: the highest pairwise F1 any **one** threshold on TF-IDF cosine similarity
reaches over **all** `a × b` pairs. Near 1 the benchmark cannot tell matchers apart;
well below it, it can.

It is adapted from Papadakis et al., who threshold the *labelled* pairs of a split; over
the full cross product it also charges the threshold for every non-candidate pair, which
is the setting [`benchmark_matcher()`](_autosummary/equate.evaluate.html.md#equate.evaluate.benchmark_matcher) scores.

### Functions

| [`linearity`](_autosummary/equate.evaluate.difficulty.html.md#equate.evaluate.difficulty.linearity)(a, b, gold, \*[, max_pairs])            | Best pairwise F1 of a single threshold on TF-IDF cosine similarity over `a × b`.                              |
|----------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------|
| [`difficulty_profile`](_autosummary/equate.evaluate.difficulty.html.md#equate.evaluate.difficulty.difficulty_profile)(a, b, gold)                    | `{'linearity', 'level', 'base_rate', 'n_a', 'n_b', 'n_gold'}` for a matching task.                            |
| [`difficulty_label`](_autosummary/equate.evaluate.difficulty.html.md#equate.evaluate.difficulty.difficulty_label)(lin, \*[, easy_at, moderate_at]) | `'easy'` / `'moderate'` / `'hard'` from a [`linearity()`](_autosummary/equate.evaluate.difficulty.html.md#equate.evaluate.difficulty.linearity) value. |

### equate.evaluate.difficulty.difficulty_label(lin, `*`, easy_at=0.9, moderate_at=0.7)

`'easy'` / `'moderate'` / `'hard'` from a [`linearity()`](_autosummary/equate.evaluate.difficulty.html.md#equate.evaluate.difficulty.linearity) value.

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### equate.evaluate.difficulty.difficulty_profile(a, b, gold)

`{'linearity', 'level', 'base_rate', 'n_a', 'n_b', 'n_gold'}` for a matching task.

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

### equate.evaluate.difficulty.linearity(a, b, gold, `*`, max_pairs=10000000)

Best pairwise F1 of a single threshold on TF-IDF cosine similarity over `a × b`.

Records (mappings) are compared through their joined values. Ties are cut together
(a threshold cannot split equal scores). `0.0` when there is nothing to find.
Every pair is scored densely (peak ~130 bytes per pair), so inputs over `max_pairs`
pairs raise `ValueError` rather than exhaust memory; raise the limit knowingly.

```pycon
>>> round(linearity(['apple pie', 'kiwi'], ['kiwi', 'apple pie'], {(0, 1), (1, 0)}), 2)
1.0
```

* **Return type:**
  [`float`](https://docs.python.org/3/builtins/functions.html#float)


# _autosummary/equate.evaluate.labels.html.md

# equate.evaluate.labels

Convert between the two granularities: pairs and cluster labels.

Pairwise metrics take pair sets; cluster metrics take a label per record. The
conversion is a deliberate act (research doc 14, §2.2): [`pairs_to_labels()`](_autosummary/equate.evaluate.labels.html.md#equate.evaluate.labels.pairs_to_labels) takes
the **transitive closure** of a pair set (union-find), which can merge records a matcher
never linked directly, so a user who evaluates a 1:1 matcher with a cluster metric sees
exactly what they are asking for.

### Functions

| [`cross_pairs_to_labels`](_autosummary/equate.evaluate.labels.html.md#equate.evaluate.labels.cross_pairs_to_labels)(pairs, \*, n_a, n_b)   | Labels over `A + B` (B's records offset by `n_a`) from two-table `(i, j)` pairs.   |
|-----------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------|
| [`labels_to_pairs`](_autosummary/equate.evaluate.labels.html.md#equate.evaluate.labels.labels_to_pairs)(labels)                      | Every within-cluster pair `(i, j)` with `i < j`.                                   |
| [`pairs_to_labels`](_autosummary/equate.evaluate.labels.html.md#equate.evaluate.labels.pairs_to_labels)(pairs, \*, n)                | Cluster label per record `0..n-1` from the transitive closure of `pairs`.          |

### equate.evaluate.labels.cross_pairs_to_labels(pairs, `*`, n_a, n_b)

Labels over `A + B` (B’s records offset by `n_a`) from two-table `(i, j)` pairs.

The bridge from a matching between two collections to the entity view a cluster
metric or an entity split needs.

```pycon
>>> cross_pairs_to_labels([(0, 1)], n_a=2, n_b=2)
[0, 1, 2, 0]
```

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`int`](https://docs.python.org/3/builtins/functions.html#int)]

### equate.evaluate.labels.labels_to_pairs(labels)

Every within-cluster pair `(i, j)` with `i < j`.

```pycon
>>> sorted(labels_to_pairs([0, 0, 1, 0]))
[(0, 1), (0, 3), (1, 3)]
```

* **Return type:**
  [`set`](https://docs.python.org/3/builtins/stdtypes.html#set)[[`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`int`](https://docs.python.org/3/builtins/functions.html#int), [`int`](https://docs.python.org/3/builtins/functions.html#int)]]

### equate.evaluate.labels.pairs_to_labels(pairs, `*`, n)

Cluster label per record `0..n-1` from the transitive closure of `pairs`.

Labels are canonical: numbered in order of each cluster’s smallest record, so two
pair sets that induce the same partition give equal label lists. A record no pair
mentions is a singleton.

```pycon
>>> pairs_to_labels([(0, 1), (1, 2), (4, 5)], n=6)
[0, 0, 0, 1, 2, 2]
```

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`int`](https://docs.python.org/3/builtins/functions.html#int)]


# _autosummary/equate.evaluate.metrics.html.md

# equate.evaluate.metrics

Pairwise and cluster-level match metrics, dependency-light.

Two granularities, kept explicit (research doc 14, §2): [`pairwise_prf()`](_autosummary/equate.evaluate.metrics.html.md#equate.evaluate.metrics.pairwise_prf) scores pair
sets; [`bcubed()`](_autosummary/equate.evaluate.metrics.html.md#equate.evaluate.metrics.bcubed), [`ceaf()`](_autosummary/equate.evaluate.metrics.html.md#equate.evaluate.metrics.ceaf) and [`cluster_metrics()`](_autosummary/equate.evaluate.metrics.html.md#equate.evaluate.metrics.cluster_metrics) score a label per record.
**B³ is the default cluster metric** — it alone satisfies all of Amigó’s formal
constraints (§2.4) — with CEAF, ARI and V-measure as complements. ARI and V-measure
delegate to `sklearn.metrics` when it is installed and fall back to the numpy
implementations here otherwise; CEAF’s cluster alignment goes through equate’s own
matcher seam rather than a second Hungarian.

### Functions

| [`bcubed`](_autosummary/equate.evaluate.metrics.html.md#equate.evaluate.metrics.bcubed)(pred_labels, true_labels)                   | B³ precision / recall / F1 — the default cluster metric.                                                                                                           |
|-----------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`ceaf`](_autosummary/equate.evaluate.metrics.html.md#equate.evaluate.metrics.ceaf)(pred_labels, true_labels, \*[, variant, ...]) | CEAF: score the best one-to-one alignment of predicted to true clusters.                                                                                           |
| [`cluster_metrics`](_autosummary/equate.evaluate.metrics.html.md#equate.evaluate.metrics.cluster_metrics)(pred_labels, true_labels, \*)      | B³ (the headline), CEAF-e, ARI, V-measure, homogeneity and completeness.                                                                                           |
| [`gmd`](_autosummary/equate.evaluate.metrics.html.md#equate.evaluate.metrics.gmd)(pred_labels, true_labels, \*[, ...])           | Generalized merge distance: the cost of the splits and merges that turn the predicted clustering into the true one (Menestrina, Whang & Garcia-Molina, VLDB 2010). |
| [`linear_cost`](_autosummary/equate.evaluate.metrics.html.md#equate.evaluate.metrics.linear_cost)([k1, k2])                              | A cost `k1 + k2 * x * y` — the order-independent family GMD is defined for.                                                                                        |
| [`pair_cost`](_autosummary/equate.evaluate.metrics.html.md#equate.evaluate.metrics.pair_cost)(x, y)                                    | Cost `x * y`: the record pairs a split separates or a merge joins — with it, GMD equals the number of pairwise errors (false positives + false negatives).         |
| [`pairwise_prf`](_autosummary/equate.evaluate.metrics.html.md#equate.evaluate.metrics.pairwise_prf)(pred_pairs, true_pairs, \*[, ...])    | Pairwise precision / recall / F1 of predicted pairs against gold pairs.                                                                                            |
| [`unit_cost`](_autosummary/equate.evaluate.metrics.html.md#equate.evaluate.metrics.unit_cost)(x, y)                                    | Cost 1 per split or merge, whatever the sizes (GMD counts operations).                                                                                             |

### equate.evaluate.metrics.bcubed(pred_labels, true_labels)

B³ precision / recall / F1 — the default cluster metric.

Per record: precision is the share of its predicted cluster that truly belongs with
it, recall the share of its true cluster that the prediction kept with it; both are
averaged over records.

```pycon
>>> s = bcubed([0, 0, 1, 1], [0, 0, 0, 1])
>>> round(s.precision, 3), round(s.recall, 3)
(0.75, 0.667)
```

* **Return type:**
  [`Scores`](_autosummary/equate.evaluate.scores.html.md#equate.evaluate.scores.Scores)

### equate.evaluate.metrics.ceaf(pred_labels, true_labels, `*`, variant='entity', matcher='optimal')

CEAF: score the best one-to-one alignment of predicted to true clusters.

`variant='entity'` (CEAF-e, φ4) weighs each aligned pair by
`2|K∩R| / (|K|+|R|)` and normalises by the number of clusters;
`variant='mention'` (CEAF-m, φ3) weighs by `|K∩R|` and normalises by the
number of records. The alignment is a maximum-weight assignment, resolved through
equate’s [`matchers`](_autosummary/equate.matching.html.md#equate.matching.matchers) registry (`matcher`), never a
private Hungarian.

```pycon
>>> round(ceaf([0, 0, 1, 1], [0, 0, 0, 1]).f1, 3)
0.733
```

* **Return type:**
  [`Scores`](_autosummary/equate.evaluate.scores.html.md#equate.evaluate.scores.Scores)

### equate.evaluate.metrics.cluster_metrics(pred_labels, true_labels, `*`, backend='auto')

B³ (the headline), CEAF-e, ARI, V-measure, homogeneity and completeness.

`backend='auto'` uses `sklearn.metrics` for ARI / V-measure when sklearn is
installed and the numpy implementations otherwise; `'numpy'` forces the latter,
`'sklearn'` requires the former. The two agree; the choice only exists so the
core install needs neither.

```pycon
>>> m = cluster_metrics([0, 0, 1, 1], [0, 0, 0, 1], backend='numpy')
>>> sorted(m)
['ari', 'b3_f1', 'b3_precision', 'b3_recall', 'ceaf_e_f1', 'completeness',
 'homogeneity', 'v_measure']
```

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

### equate.evaluate.metrics.gmd(pred_labels, true_labels, \*, merge_cost=<function unit_cost>, split_cost=<function unit_cost>)

Generalized merge distance: the cost of the splits and merges that turn the
predicted clustering into the true one (Menestrina, Whang & Garcia-Molina, VLDB 2010).

`split_cost(x, y)` prices splitting a cluster of `x + y` records into `x` and
`y`; `merge_cost(x, y)` merging an `x`- and a `y`-record cluster. The defaults
([`unit_cost()`](_autosummary/equate.evaluate.metrics.html.md#equate.evaluate.metrics.unit_cost)) count operations; [`pair_cost()`](_autosummary/equate.evaluate.metrics.html.md#equate.evaluate.metrics.pair_cost) for both gives the pairwise
error count; [`linear_cost()`](_autosummary/equate.evaluate.metrics.html.md#equate.evaluate.metrics.linear_cost) `(k1, k2)` is `k1 + k2·x·y`. Unlike F-measures it
is a distance (`0` = identical), and its costs let an application say whether a
wrong merge hurts more than a missed one. Linear time.

As in the paper, this is the cost of the *legal* path — split each predicted cluster
along the true clusters, then merge the pieces of each true cluster — and the costs
must be **operation-order independent** (constant, `k·x·y`, or `k1 + k2·x·y`):
for other costs the result can depend on the labels’ names. With unit costs a path
that merges first can occasionally be cheaper; GMD is defined as the legal path.

```pycon
>>> gmd([0, 0, 1, 1], [0, 0, 0, 1])   # split {2, 3}, merge {2} into {0, 1}
2.0
>>> gmd([0, 0, 1, 1], [0, 0, 0, 1], merge_cost=pair_cost, split_cost=pair_cost)
3.0
```

* **Return type:**
  [`float`](https://docs.python.org/3/builtins/functions.html#float)

### equate.evaluate.metrics.linear_cost(k1=0.0, k2=1.0)

A cost `k1 + k2 * x * y` — the order-independent family GMD is defined for.

```pycon
>>> linear_cost(1, 0)(3, 4), linear_cost(0, 1)(3, 4)
(1.0, 12.0)
```

* **Return type:**
  [`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)

### equate.evaluate.metrics.pair_cost(x, y)

Cost `x * y`: the record pairs a split separates or a merge joins — with it,
GMD equals the number of pairwise errors (false positives + false negatives).

* **Return type:**
  [`float`](https://docs.python.org/3/builtins/functions.html#float)

### equate.evaluate.metrics.pairwise_prf(pred_pairs, true_pairs, `*`, self_join=False)

Pairwise precision / recall / F1 of predicted pairs against gold pairs.

`self_join=True` (deduplication within one collection) treats `(i, j)` and
`(j, i)` as one pair and drops `(i, i)`; otherwise pairs are `(row of A, row
of B)` and orientation matters.

```pycon
>>> s = pairwise_prf([(0, 0), (1, 2)], [(0, 0), (1, 1)])
>>> s.precision, s.recall, s.support
(0.5, 0.5, 2)
```

* **Return type:**
  [`Scores`](_autosummary/equate.evaluate.scores.html.md#equate.evaluate.scores.Scores)

### equate.evaluate.metrics.unit_cost(x, y)

Cost 1 per split or merge, whatever the sizes (GMD counts operations).

* **Return type:**
  [`float`](https://docs.python.org/3/builtins/functions.html#float)


# _autosummary/equate.evaluate.ranking.html.md

# equate.evaluate.ranking

Threshold-free and ranking metrics, and threshold selection as its own step.

[`pr_auc()`](_autosummary/equate.evaluate.ranking.html.md#equate.evaluate.ranking.pr_auc) (average precision) summarises a scorer without choosing a threshold and
stays honest under the heavy class imbalance of matching, where ROC-AUC flatters
(research doc 14, §4). [`select_threshold()`](_autosummary/equate.evaluate.ranking.html.md#equate.evaluate.ranking.select_threshold) is deliberately separate from scoring:
tuning on the test set should be something a user does on purpose, never by accident
(§3, §7.2).

### Functions

| [`pr_auc`](_autosummary/equate.evaluate.ranking.html.md#equate.evaluate.ranking.pr_auc)(scores, y_true)                           | Average precision: the area under the precision-recall step curve.             |
|---------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------|
| [`ranking_metrics`](_autosummary/equate.evaluate.ranking.html.md#equate.evaluate.ranking.ranking_metrics)(ranked, gold, \*[, ks])          | Recall@k, MRR and MAP for ranked candidate lists.                              |
| [`select_threshold`](_autosummary/equate.evaluate.ranking.html.md#equate.evaluate.ranking.select_threshold)(scores, y_true, \*[, optimize]) | The score threshold (`score >= t` predicts a match) that maximises `optimize`. |

### equate.evaluate.ranking.pr_auc(scores, y_true)

Average precision: the area under the precision-recall step curve.

Records with tied scores enter the ranking together (one threshold step), so the
figure does not depend on the input order of ties. No positives → `nan`.

```pycon
>>> round(pr_auc([0.9, 0.8, 0.7, 0.1], [1, 0, 1, 0]), 3)
0.833
```

* **Return type:**
  [`float`](https://docs.python.org/3/builtins/functions.html#float)

### equate.evaluate.ranking.ranking_metrics(ranked, gold, `*`, ks=(1, 5, 10))

Recall@k, MRR and MAP for ranked candidate lists.

`ranked[q]` is query `q`’s candidates, best first; `gold[q]` is its true match
or a collection of them. Queries with no gold are skipped; a query whose gold never
appears contributes 0.

```pycon
>>> m = ranking_metrics({'a': ['x', 'y'], 'b': ['z', 'w']}, {'a': 'y', 'b': 'z'}, ks=(1,))
>>> m['recall_at_1'], m['mrr']
(0.5, 0.75)
```

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

### equate.evaluate.ranking.select_threshold(scores, y_true, `*`, optimize='f1')

The score threshold (`score >= t` predicts a match) that maximises `optimize`.

Pass **validation** scores and labels. `optimize` is `'f1'`, `'precision'` or
`'recall'`; ties go to the higher threshold (fewer predicted matches). Returns the
threshold and the `Scores` it achieves on the data it was chosen on — which
are therefore optimistic, and are not a test result.

```pycon
>>> t, s = select_threshold([0.9, 0.8, 0.4, 0.3], [1, 1, 0, 1])
>>> t, round(s.f1, 3)
(0.3, 0.857)
```

* **Return type:**
  [`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`float`](https://docs.python.org/3/builtins/functions.html#float), [`Scores`](_autosummary/equate.evaluate.scores.html.md#equate.evaluate.scores.Scores)]


# _autosummary/equate.evaluate.scores.html.md

# equate.evaluate.scores

The one score type every metric returns: precision and recall, never F1 alone.

[`Scores`](_autosummary/equate.evaluate.scores.html.md#equate.evaluate.scores.Scores) is the SSOT for how a match quality figure is represented (research
doc 14, §2.5): an F1 without the precision/recall it averages hides whether a matcher
is over- or under-linking, so the type carries all three plus the support they were
computed over.

### Classes

| [`Scores`](_autosummary/equate.evaluate.scores.html.md#equate.evaluate.scores.Scores)(precision, recall, f1[, support])   | Precision, recall and their harmonic mean, plus what they were computed over.   |
|---------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------|

### *class* equate.evaluate.scores.Scores(precision, recall, f1, support=None)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Precision, recall and their harmonic mean, plus what they were computed over.

```pycon
>>> s = Scores.from_counts(tp=3, n_pred=4, n_true=6)
>>> s.precision, s.recall, round(s.f1, 3)
(0.75, 0.5, 0.6)
>>> s.support
6
```

#### as_dict()

The fields as a plain dict (for tables, JSON, a dataframe row).

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

#### *classmethod* from_counts(`*`, tp, n_pred, n_true)

Build from true-positive, predicted and gold counts.

An empty prediction has precision 1.0 (it asserted nothing false); an empty gold
set has recall 1.0 (there was nothing to find). Both empty is a perfect score.

* **Return type:**
  [`Scores`](_autosummary/equate.evaluate.scores.html.md#equate.evaluate.scores.Scores)

#### *classmethod* from_pr(precision, recall, `*`, support=None)

Build from precision and recall; F1 is derived, so it can never disagree.

* **Return type:**
  [`Scores`](_autosummary/equate.evaluate.scores.html.md#equate.evaluate.scores.Scores)

#### support *: [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)[[int](https://docs.python.org/3/builtins/functions.html#int)]* *= None*

the size of the gold side (true pairs, or records for a cluster metric)


# _autosummary/equate.evaluate.split.html.md

# equate.evaluate.split

Leakage-aware splitting: split over entities, so test entities are unseen.

The most common way a matching benchmark lies is a pair-level split: the same real-world
entity shows up in train and test, and the model memorises it (research doc 14, §7.2).
[`entity_split()`](_autosummary/equate.evaluate.split.html.md#equate.evaluate.split.entity_split) makes the right split the easy one — it partitions **entity ids**,
so every record of an entity lands in exactly one part — and [`assert_no_leakage()`](_autosummary/equate.evaluate.split.html.md#equate.evaluate.split.assert_no_leakage)
is the cheap post-hoc guard for a split made some other way.

### Functions

| [`assert_no_leakage`](_autosummary/equate.evaluate.split.html.md#equate.evaluate.split.assert_no_leakage)(entity_ids, \*parts)       | Raise `AssertionError` if any entity has records in more than one of `parts`.   |
|-----------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------|
| [`entity_split`](_autosummary/equate.evaluate.split.html.md#equate.evaluate.split.entity_split)(entity_ids, \*[, ratios, seed]) | Split records into train / val / test by entity, never by record or pair.       |

### Classes

| [`Split`](_autosummary/equate.evaluate.split.html.md#equate.evaluate.split.Split)(train, val, test)   | Record indices of each part; the entity ids of a part never occur in another.   |
|----------------------------------------------------------------------------|---------------------------------------------------------------------------------|

### *class* equate.evaluate.split.Split(train, val, test)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Record indices of each part; the entity ids of a part never occur in another.

### equate.evaluate.split.assert_no_leakage(entity_ids, \*parts)

Raise `AssertionError` if any entity has records in more than one of `parts`.

```pycon
>>> assert_no_leakage([0, 0, 1], [0], [1])
Traceback (most recent call last):
    ...
AssertionError: entity 0 appears in parts 0 and 1 — the split leaks it
```

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

### equate.evaluate.split.entity_split(entity_ids, `*`, ratios=(0.6, 0.2, 0.2), seed=0)

Split records into train / val / test by entity, never by record or pair.

`entity_ids[i]` is record `i`’s true entity (e.g. from
[`cross_pairs_to_labels()`](_autosummary/equate.evaluate.html.md#equate.evaluate.cross_pairs_to_labels) over a two-table gold matching).
Entities, not records, are shuffled (`seed`) and cut by `ratios`, so the parts
are disjoint in entities and roughly — not exactly — proportional in records.

```pycon
>>> s = entity_split([0, 0, 1, 1, 2, 3, 4, 4, 5, 6], seed=1)
>>> assert_no_leakage([0, 0, 1, 1, 2, 3, 4, 4, 5, 6], s.train, s.test)
>>> sorted(s.train + s.val + s.test) == list(range(10))
True
```

* **Return type:**
  [`Split`](_autosummary/equate.evaluate.split.html.md#equate.evaluate.split.Split)


# _autosummary/equate.evaluate.store.html.md

# equate.evaluate.store

Where downloaded benchmark data lives: a store (a `MutableMapping`), never the package.

Benchmark loaders read their raw files through [`fetch()`](_autosummary/equate.evaluate.store.html.md#equate.evaluate.store.fetch), which takes the bytes from a
*store* when they are there and otherwise downloads them once, checks them against a
pinned SHA-256, and writes them to the store. The store is any `MutableMapping[str,
bytes]` — a `dict` in tests, a `dol` store for S3 or a database — and defaults to
[`FileStore`](_autosummary/equate.evaluate.store.html.md#equate.evaluate.store.FileStore) over [`data_dir()`](_autosummary/equate.evaluate.store.html.md#equate.evaluate.store.data_dir) (`$EQUATE_DATA_DIR`, else
`$XDG_DATA_HOME/equate/benchmarks`, else `~/.local/share/equate/benchmarks`).

Downloads need nothing beyond the standard library; the `equate[benchmarks]` extra is
declared so that `pip install 'equate[benchmarks]'` stays the stable spelling as
loaders gain optional dependencies.

### Functions

| [`data_dir`](_autosummary/equate.evaluate.store.html.md#equate.evaluate.store.data_dir)()                                     | The default root of the benchmark cache (not created until something is written).                                                                           |
|-------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`default_store`](_autosummary/equate.evaluate.store.html.md#equate.evaluate.store.default_store)()                                | The default benchmark cache: a [`FileStore`](_autosummary/equate.evaluate.store.html.md#equate.evaluate.store.FileStore) over [`data_dir()`](_autosummary/equate.evaluate.store.html.md#equate.evaluate.store.data_dir). |
| [`fetch`](_autosummary/equate.evaluate.store.html.md#equate.evaluate.store.fetch)(key, source, \*[, store, download, get]) | The bytes of `source`, from `store` if cached, else downloaded and cached.                                                                                  |
| [`http_get`](_autosummary/equate.evaluate.store.html.md#equate.evaluate.store.http_get)(url, \*[, timeout])                   | Download `url` (stdlib `urllib`) and return its bytes.                                                                                                      |

### Classes

| [`Source`](_autosummary/equate.evaluate.store.html.md#equate.evaluate.store.Source)(url[, sha256])   | A remote file: where it is, and the SHA-256 its bytes must have.        |
|--------------------------------------------------------------------------|-------------------------------------------------------------------------|
| [`FileStore`](_autosummary/equate.evaluate.store.html.md#equate.evaluate.store.FileStore)(root)         | A `MutableMapping[str, bytes]` over the files under `root` (dol-style). |

### *class* equate.evaluate.store.FileStore(root)

Bases: [`MutableMapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.MutableMapping)

A `MutableMapping[str, bytes]` over the files under `root` (dol-style).

Keys are relative POSIX paths (`'wdc_products/80multi.zip'`) of plain names: no
`..`/`.`/empty segment, backslash, drive or `.part` suffix, so a key cannot escape
`root` on any platform. Writes are atomic even with concurrent writers (a unique
temporary file in the same directory, then a rename), so a reader never sees a
truncated file.

```pycon
>>> import tempfile
>>> s = FileStore(tempfile.mkdtemp())
>>> s['suite/file.csv'] = b'a,b'
>>> list(s), s['suite/file.csv']
(['suite/file.csv'], b'a,b')
```

### *class* equate.evaluate.store.Source(url, sha256=None)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

A remote file: where it is, and the SHA-256 its bytes must have.

`sha256=None` skips the integrity check (for a file whose publisher re-issues it).

### equate.evaluate.store.data_dir()

The default root of the benchmark cache (not created until something is written).

* **Return type:**
  [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)

### equate.evaluate.store.default_store()

The default benchmark cache: a [`FileStore`](_autosummary/equate.evaluate.store.html.md#equate.evaluate.store.FileStore) over [`data_dir()`](_autosummary/equate.evaluate.store.html.md#equate.evaluate.store.data_dir).

* **Return type:**
  [`FileStore`](_autosummary/equate.evaluate.store.html.md#equate.evaluate.store.FileStore)

### equate.evaluate.store.fetch(key, source, `*`, store=None, download=True, get=None)

The bytes of `source`, from `store` if cached, else downloaded and cached.

The bytes are checked against `source.sha256` **every time**, cached or not: a
cached copy that no longer matches (corrupted on disk, or a pin updated for a
re-issued file) is downloaded again; a download that does not match raises
`ValueError` and nothing is written. With `download=False` a missing or stale
key raises `FileNotFoundError` instead of reaching the network. `get(url) ->
bytes` is the downloader (default [`http_get()`](_autosummary/equate.evaluate.store.html.md#equate.evaluate.store.http_get)).

* **Return type:**
  [`bytes`](https://docs.python.org/3/builtins/stdtypes.html#bytes)

### equate.evaluate.store.http_get(url, `*`, timeout=120)

Download `url` (stdlib `urllib`) and return its bytes.

* **Return type:**
  [`bytes`](https://docs.python.org/3/builtins/stdtypes.html#bytes)


# _autosummary/equate.facade.html.md

# equate.facade

The equate facade: the one-line `match(A, B)` entry point.

Wires the pipeline — featurize → compare (over the blocker’s candidates) → match — with
sensible defaults, and returns a structured [`equate.base.Matching`](_autosummary/equate.base.html.md#equate.base.Matching). Every stage is
swappable by one keyword (decision register D4): `featurize=`, `compare=`, `block=`,
`how=`. This is the canonical case (doc 10 §1): two collections -> optimally-matched
(and scored) pairs, zero config.

### Functions

| [`match`](_autosummary/equate.facade.html.md#equate.facade.match)(A[, B, featurize, compare, block, ...])     | Match two collections into a [`Matching`](_autosummary/equate.base.html.md#equate.base.Matching) of scored `(i, j)` pairs.                                  |
|----------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`score_matrix`](_autosummary/equate.facade.html.md#equate.facade.score_matrix)(A, B, \*[, featurize, compare, ...]) | Score `A` against `B` into a [`ScoreMatrix`](_autosummary/equate.base.html.md#equate.base.ScoreMatrix) — stages ① and ②.                                    |
| [`dedupe`](_autosummary/equate.facade.html.md#equate.facade.dedupe)(A, \*[, compare, block, threshold, ...])   | Deduplicate a single collection into entity groups.                                                                                                                    |
| [`resolve`](_autosummary/equate.facade.html.md#equate.facade.resolve)(\*collections, \*\*kwargs)                | Resolve entities across multiple collections: pool them (in order) and [`dedupe()`](_autosummary/equate.facade.html.md#equate.facade.dedupe) -> a Partition over the pooled items. |

### equate.facade.dedupe(A, `*`, compare='ratio', block=None, threshold=0.7, cluster='connected_components', sense=None)

Deduplicate a single collection into entity groups.

Self-compares `A`’s candidate pairs, keeps those passing `threshold`, and clusters
them -> a [`Partition`](_autosummary/equate.base.html.md#equate.base.Partition) over `A` (iterate it for the duplicate
`(i, j)` pairs; `.groups()` for the clusters). `block` (a blocker) restricts the
candidate pairs (self-join); the default compares all `i < j` pairs. `cluster` is
`'connected_components'` (transitive closure) or `'correlation'`. `sense` defaults
to the comparator’s declared polarity — a *distance* comparator (e.g.
`levenshtein_distance`) uses `'minimize'` so *lower* scores link, a similarity uses
`'maximize'`. Records (mappings) are compared by the text of their values with a named
comparator that reads text (not the set comparators, such as `'jaccard'`: they see the
field names); a callable `compare` or `block` gets the records themselves.

```pycon
>>> from equate import dedupe
>>> dedupe(['Jon Smith', 'Jon Smyth', 'Kate Doe'], threshold=0.8).groups()
{0: [0, 1], 1: [2]}
```

### equate.facade.match(A, B=None, `*`, featurize=None, compare=None, block=None, how='assign', threshold=None, cluster='connected_components', sense=None)

Match two collections into a [`Matching`](_autosummary/equate.base.html.md#equate.base.Matching) of scored `(i, j)` pairs.

Pipeline (each stage swappable by one keyword):

- **featurize / compare** — with `compare=None` (default), the *vector route*:
  featurize both sides with `featurize` (TF-IDF by default) and score by cosine.
  With a `compare` comparator (a registered name or a callable), the *direct
  pairwise route* on the raw items.
- **block** — `None` (default) scores all pairs (dense); a blocker (name/callable)
  scores only the candidate pairs into a sparse matrix, and the matcher stays sparse-aware.
  They are scored by `featurize` when it is given, else by `compare` (`'ratio'`).
- **sense** — `None` (default) reads it off the comparator’s declared polarity: a
  *distance* comparator (`'dtw'`, `'levenshtein_distance'`) is minimized, anything
  else maximized. Pass `'maximize'` / `'minimize'` to override.
- **how** — the matcher objective: `'assign'` (optimal 1:1, the default),
  `'greedy'`, `'stable'`, or `'soft'` (an optimal-transport plan; `.plan` is set).
  With `'cluster'`, a [`Partition`](_autosummary/equate.base.html.md#equate.base.Partition) of the pooled `A + B`.
- **threshold** — the lowest score (the highest, when minimizing) a pair may have. The
  matcher solves first; weaker pairs are then dropped. `None` (default) keeps every
  pair, except with `'cluster'`, where it means `0.5`.

Returns a `Matching`: iterate it for `(i, j)` pairs, `dict(...)` it for a mapping,
`.labeled_pairs()` for `(A[i], B[j])`; `.scores` holds each matched pair’s score.

```pycon
>>> keys = ['apple pie', 'banana split', 'cherry tart']
>>> values = ['cherry tarte', 'aple pie', 'banana split']
>>> m = match(keys, values, compare='ratio')
>>> dict(m.labeled_pairs())
{'apple pie': 'aple pie', 'banana split': 'banana split', 'cherry tart': 'cherry tarte'}
```

### equate.facade.resolve(\*collections, \*\*kwargs)

Resolve entities across multiple collections: pool them (in order) and
[`dedupe()`](_autosummary/equate.facade.html.md#equate.facade.dedupe) -> a Partition over the pooled items. Generalizes cross-collection
matching to n-way linkage. Accepts the same keywords as [`dedupe()`](_autosummary/equate.facade.html.md#equate.facade.dedupe).

### equate.facade.score_matrix(A, B, `*`, featurize=None, compare=None, block=None, sense=None)

Score `A` against `B` into a [`ScoreMatrix`](_autosummary/equate.base.html.md#equate.base.ScoreMatrix) — stages ① and ②.

The scoring half of [`match()`](_autosummary/equate.facade.html.md#equate.facade.match), exposed on its own for callers that keep the scores
and match later or repeatedly (the interactive loop re-solves from them on every edit;
see [`equate.service`](_autosummary/equate.service.html.md#module-equate.service)). The keywords mean exactly what they mean in [`match()`](_autosummary/equate.facade.html.md#equate.facade.match):
the default is the TF-IDF + cosine vector route; `compare=` takes the direct pairwise
route; `block=` scores only the blocker’s candidates into a sparse matrix (by
`featurize` when given, else by `compare`, `'ratio'` by default); `sense`
defaults to the comparator’s declared polarity.

Records (mappings) are scored by the text of their values with a named strategy that
reads text, and a named blocker reads that text too. The set comparators
(`'jaccard'`, `'overlap'`, `'containment'`) compare the field *names* of two
records. A callable (`compare`, `featurize` or `block`) gets the records themselves.

```pycon
>>> sm = score_matrix(['apple', 'kiwi'], ['kiwis', 'apples'], compare='ratio')
>>> sm.shape, sm.sense
((2, 2), 'maximize')
```


# _autosummary/equate.featurize.html.md

# equate.featurize

The featurize stage (①): map objects to comparable representations.

A *featurizer* is a batch callable `Iterable[object] -> representations`. The default
is a pure numpy/scipy char-n-gram TF-IDF ([`equate.featurize.tfidf`](_autosummary/equate.featurize.tfidf.html.md#module-equate.featurize.tfidf)) — no heavy
dependencies; dense embedders (SBERT, OpenAI, …) are optional extras
([`equate.featurize.text`](_autosummary/equate.featurize.text.html.md#module-equate.featurize.text)). Select a featurizer by name via the [`featurizers`](_autosummary/equate.featurize.html.md#equate.featurize.featurizers)
registry, or pass a callable. Corpus-dependent featurizers (TF-IDF) are built by
fitting on a corpus, which [`resolve_featurizer()`](_autosummary/equate.featurize.html.md#equate.featurize.resolve_featurizer) handles.

### Module Attributes

| [`featurizers`](_autosummary/equate.featurize.html.md#equate.featurize.featurizers)   | the featurize-stage strategy registry (name -> lazy factory)   |
|----------------------------------------------------------------|----------------------------------------------------------------|

### Functions

| [`identity`](_autosummary/equate.featurize.html.md#equate.featurize.identity)(objects)                                 | The identity featurizer: use the objects themselves as their representation.                                                                                                                      |
|----------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`record_text`](_autosummary/equate.featurize.html.md#equate.featurize.record_text)(obj)                                  | Text of `obj`: a mapping's non-empty values joined by spaces, else `str(obj)`.                                                                                                                    |
| [`value_set`](_autosummary/equate.featurize.html.md#equate.featurize.value_set)(columns, \*[, normalize])               | Each column as the `frozenset` of its normalized, non-missing values (batched).                                                                                                                   |
| [`resolve_featurizer`](_autosummary/equate.featurize.html.md#equate.featurize.resolve_featurizer)([spec, corpus])                | Resolve `spec` to a ready-to-use batch featurizer.                                                                                                                                                |
| [`mk_tfidf`](_autosummary/equate.featurize.html.md#equate.featurize.mk_tfidf)(\*learn_texts[, ngram_range, lowercase]) | Fit a char-n-gram TF-IDF on the given collection(s) and return the fitted, callable batch featurizer — the pure numpy/scipy replacement for the legacy grub-backed `equate.util.mk_text_to_vect`. |
| [`char_ngrams`](_autosummary/equate.featurize.html.md#equate.featurize.char_ngrams)(text[, ngram_range, lowercase])       | Character n-grams of `text` over the inclusive `ngram_range`.                                                                                                                                     |
| [`grakel_featurizer`](_autosummary/equate.featurize.html.md#equate.featurize.grakel_featurizer)(\*[, kernel, label])            | A GraKeL graph kernel as a fittable featurizer — requires `equate[graph-kernels]`.                                                                                                                |

### Classes

| [`TfidfFeaturizer`](_autosummary/equate.featurize.html.md#equate.featurize.TfidfFeaturizer)(\*[, ngram_range, lowercase])   | Fittable char-n-gram TF-IDF featurizer producing L2-normalized sparse vectors.                                                                                                                                                                  |
|--------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`FeaturizerMeta`](_autosummary/equate.featurize.html.md#equate.featurize.FeaturizerMeta)([output_kinds, normalize, ...])  | Declared properties of a featurizer (decision register D9), so the framework can pick a legal index/metric, auto-apply a required query/passage prefix, refuse a non-commercial model in a commercial context, and offer Matryoshka truncation. |
| [`WLFeaturizer`](_autosummary/equate.featurize.html.md#equate.featurize.WLFeaturizer)(\*[, iterations, label])           | Weisfeiler-Lehman subtree featurizer: `graphs -> L2-normalized sparse counts`.                                                                                                                                                                  |

### *class* equate.featurize.FeaturizerMeta(output_kinds=('vector',), normalize=False, dim=None, license=None, max_seq_len=None, query_prefix=None, passage_prefix=None, truncatable_to=())

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Declared properties of a featurizer (decision register D9), so the framework
can pick a legal index/metric, auto-apply a required query/passage prefix, refuse a
non-commercial model in a commercial context, and offer Matryoshka truncation.

- `output_kinds`: what the representation is — `'vector'` / `'set'` /
  `'bitstring'` / `'scalar'` / `'structured'` (a multi-functional embedder may
  emit several, e.g. dense + sparse);
- `normalize`: whether output vectors are already L2-normalized;
- `dim` / `max_seq_len`: dimensionality and max input length, when fixed;
- `license`: SPDX/label, so a commercial context can refuse non-commercial models;
- `query_prefix` / `passage_prefix`: instruction prefixes some embedders require
  (e.g. E5’s `"query: "` / `"passage: "`) — a silent-omission footgun;
- `truncatable_to`: Matryoshka dims the embedding can be safely truncated to.

### *class* equate.featurize.TfidfFeaturizer(`*`, ngram_range=(2, 4), lowercase=True)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Fittable char-n-gram TF-IDF featurizer producing L2-normalized sparse vectors.

Fit on a corpus to learn the vocabulary and inverse document frequencies, then
transform texts to vectors. A fitted instance is itself a batch featurizer, so
`vecs = featurizer(texts)` works.

#### meta *= FeaturizerMeta(output_kinds=('vector',), normalize=True, dim=None, license='core', max_seq_len=None, query_prefix=None, passage_prefix=None, truncatable_to=())*

declared metadata (see equate.base.FeaturizerMeta)

### *class* equate.featurize.WLFeaturizer(`*`, iterations=3, label=None)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Weisfeiler-Lehman subtree featurizer: `graphs -> L2-normalized sparse counts`.

Fit on a corpus of graphs to fix the vocabulary of WL labels (one column per label
seen in any round), then transform graphs into count vectors over it; labels never
seen in the corpus are ignored. A fitted instance is itself a batch featurizer.

Two isomorphic graphs (same labels) always get the same vector; the converse holds
up to the WL test’s power (it cannot tell some regular graphs apart). Neighbors are
*out*-neighbors (a directed graph is refined along its edges), and edge weights are
ignored – the subtree kernel counts structure, not strength.

```pycon
>>> path3 = {0: [1], 1: [0, 2], 2: [1]}
>>> triangle = {0: [1, 2], 1: [0, 2], 2: [0, 1]}
>>> wl = WLFeaturizer(iterations=2).fit([path3, triangle])
>>> X = wl([path3, {'a': ['b'], 'b': ['a', 'c'], 'c': ['b']}, triangle])
>>> cos = (X @ X.T).toarray()  # rows are L2-normalized
>>> float(round(cos[0, 1], 6)), bool(cos[0, 2] < 1)  # isomorphic -> 1; path vs triangle < 1
(1.0, True)
```

#### fit(graphs)

Learn the WL-label vocabulary from `graphs`; returns `self`.

#### transform(graphs)

Count vectors (`csr`, one row per graph), L2-normalized.

### equate.featurize.char_ngrams(text, ngram_range=(2, 4), `*`, lowercase=True)

Character n-grams of `text` over the inclusive `ngram_range`.

The whole string is padded with one leading and one trailing space (so prefixes and
suffixes are captured), and n-grams slide over the entire padded string — they *may
therefore span the spaces between words*. This is deliberate (it helps fuzzy
name/SKU matching) and differs from scikit-learn’s per-word `char_wb` analyzer. A
text too short for any `n` in the range falls back to the padded string itself, so
tiny or empty inputs still yield a (single) feature rather than an all-zero vector.
A record (a mapping) is read through [`record_text()`](_autosummary/equate.featurize.records.html.md#equate.featurize.records.record_text);
any other non-string raises `TypeError`.

```pycon
>>> char_ngrams('cat', (2, 3))
[' c', 'ca', 'at', 't ', ' ca', 'cat', 'at ']
>>> char_ngrams('', (3, 4))          # too short for any n: falls back to the padding
['  ']
```

### equate.featurize.featurizers *= <equate.registry.Registry object>*

the featurize-stage strategy registry (name -> lazy factory)

### equate.featurize.grakel_featurizer(`*`, kernel='WeisfeilerLehman', label=None, \*\*kernel_params)

A GraKeL graph kernel as a fittable featurizer — requires `equate[graph-kernels]`.

`kernel` names a class in `grakel.kernels` (`'WeisfeilerLehman'`,
`'ShortestPath'`, `'GraphletSampling'`, …), built with `normalize=True` and
`**kernel_params`. After `fit(corpus)`, a graph’s vector is its (normalized)
kernel value against each corpus graph — the empirical kernel map, so cosine/ANN work
on it like on any embedding.

### equate.featurize.identity(objects)

The identity featurizer: use the objects themselves as their representation.

This is the degenerate case that recovers exact matching (φ = id).

### equate.featurize.mk_tfidf(\*learn_texts, ngram_range=(2, 4), lowercase=True)

Fit a char-n-gram TF-IDF on the given collection(s) and return the fitted,
callable batch featurizer — the pure numpy/scipy replacement for the legacy
grub-backed `equate.util.mk_text_to_vect`.

### equate.featurize.record_text(obj)

Text of `obj`: a mapping’s non-empty values joined by spaces, else `str(obj)`.

```pycon
>>> record_text({'name': 'Jon Smith', 'city': 'Paris', 'zip': None})
'Jon Smith Paris'
>>> record_text(42)
'42'
```

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### equate.featurize.resolve_featurizer(spec=None, `*`, corpus=None, \*\*config)

Resolve `spec` to a ready-to-use batch featurizer.

- `None` -> the default `'tfidf'`;
- a registered name (`str`) -> built via its factory (`**config` is forwarded, so
  an unknown option raises rather than being silently ignored);
- a callable -> returned as-is (assumed already a batch featurizer).

A *fittable* featurizer (one exposing `fit`, e.g. TF-IDF) is fit on `corpus`
here — and a corpus is then required: resolving a fittable featurizer without one
raises immediately (a clear error at the call site) instead of returning a
half-built object that only fails later inside `transform`.

### equate.featurize.value_set(columns, \*, normalize=<function normalize_value>)

Each column as the `frozenset` of its normalized, non-missing values (batched).

```pycon
>>> [sorted(s) for s in value_set([['Paris', 'paris ', None], [1, 2.0]])]
[['paris'], ['1', '2']]
```

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)

### Modules

| [`columns`](_autosummary/equate.featurize.columns.html.md#module-equate.featurize.columns)   | Column featurizers: a column (a sequence of cell values) as a comparable object.                                          |
|--------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------|
| [`graph`](_autosummary/equate.featurize.graph.html.md#module-equate.featurize.graph)       | Graph featurizers (stage ①): turn whole graphs into vectors (graph kernels).                                              |
| [`records`](_autosummary/equate.featurize.records.html.md#module-equate.featurize.records)   | The text of an object, for text featurizers: a record (mapping) is its joined values.                                     |
| [`text`](_autosummary/equate.featurize.text.html.md#module-equate.featurize.text)         | Dense text-embedding featurizers, behind optional extras.                                                                 |
| [`tfidf`](_autosummary/equate.featurize.tfidf.html.md#module-equate.featurize.tfidf)       | Pure-numpy/scipy character-n-gram TF-IDF — equate's zero-heavy-dependency default text featurizer (decision register D9). |


# _autosummary/equate.featurize.columns.html.md

# equate.featurize.columns

Column featurizers: a column (a sequence of cell values) as a comparable object.

Lifting the pipeline from cells to columns (research doc 07, §8.1): a column’s values are
its signal when headers are missing or untrustworthy. [`value_set()`](_autosummary/equate.featurize.columns.html.md#equate.featurize.columns.value_set) represents each
column as the set of its distinct, normalized, non-missing values — the input of the set
comparators (`jaccard`, `overlap`, `containment`) used for join-key discovery and
near-duplicate columns.

### Functions

| [`value_set`](_autosummary/equate.featurize.columns.html.md#equate.featurize.columns.value_set)(columns, \*[, normalize])   | Each column as the `frozenset` of its normalized, non-missing values (batched).                                                                     |
|----------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------|
| [`normalize_value`](_autosummary/equate.featurize.columns.html.md#equate.featurize.columns.normalize_value)(v)                    | The default cell normalization: text, stripped and lower-cased; `1.0` and `1` read alike (an integral real drops its `.0`, numpy scalars included). |
| [`is_missing`](_autosummary/equate.featurize.columns.html.md#equate.featurize.columns.is_missing)(v)                         | `None`, an empty/blank string, a NaN of any float type, or pandas' `NA` / `NaT`.                                                                    |

### equate.featurize.columns.is_missing(v)

`None`, an empty/blank string, a NaN of any float type, or pandas’ `NA` / `NaT`.

```pycon
>>> [is_missing(v) for v in (None, ' ', float('nan'), 0, 'x')]
[True, True, True, False, False]
```

* **Return type:**
  [`bool`](https://docs.python.org/3/builtins/functions.html#bool)

### equate.featurize.columns.normalize_value(v)

The default cell normalization: text, stripped and lower-cased; `1.0` and `1`
read alike (an integral real drops its `.0`, numpy scalars included).

```pycon
>>> normalize_value('  Paris '), normalize_value(3.0), normalize_value(3)
('paris', '3', '3')
```

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### equate.featurize.columns.value_set(columns, \*, normalize=<function normalize_value>)

Each column as the `frozenset` of its normalized, non-missing values (batched).

```pycon
>>> [sorted(s) for s in value_set([['Paris', 'paris ', None], [1, 2.0]])]
[['paris'], ['1', '2']]
```

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)


# _autosummary/equate.featurize.graph.html.md

# equate.featurize.graph

Graph featurizers (stage ①): turn whole graphs into vectors (graph kernels).

A graph kernel maps each graph to a feature vector, so matching a collection of graphs
goes back to the *indexable* featurize-then-compare route: cosine scoring, ANN/LSH
blocking, the flat matchers — with no special-casing in the match layer (doc `12` §3.4,
decision D8).

- [`WLFeaturizer`](_autosummary/equate.featurize.graph.html.md#equate.featurize.graph.WLFeaturizer) (`'wl'`, core) — the **Weisfeiler-Lehman subtree** feature map
  (Shervashidze et al. 2011): relabel each node by its own label plus the multiset of
  its neighbors’ labels, `iterations` times, and count the labels seen. Linear in the
  number of edges per iteration; pure numpy/scipy.
- [`grakel_featurizer()`](_autosummary/equate.featurize.graph.html.md#equate.featurize.graph.grakel_featurizer) (`'grakel'`, `equate[graph-kernels]`) — any GraKeL
  kernel (WL, shortest-path, graphlet, …) as an *empirical kernel map*: a graph’s
  vector is its kernel value against each corpus graph.

Graphs may be networkx graphs, `{node: neighbors}` mappings or adjacency matrices
(see `equate._graph.as_graph()`).

### Module Attributes

| [`DFLT_WL_ITERATIONS`](_autosummary/equate.featurize.graph.html.md#equate.featurize.graph.DFLT_WL_ITERATIONS)   | WL refinement rounds (the subtree depth).   |
|-----------------------------------------------------------------------|---------------------------------------------|

### Functions

| [`grakel_featurizer`](_autosummary/equate.featurize.graph.html.md#equate.featurize.graph.grakel_featurizer)(\*[, kernel, label])   | A GraKeL graph kernel as a fittable featurizer — requires `equate[graph-kernels]`.   |
|-------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------|

### Classes

| [`WLFeaturizer`](_autosummary/equate.featurize.graph.html.md#equate.featurize.graph.WLFeaturizer)(\*[, iterations, label])   | Weisfeiler-Lehman subtree featurizer: `graphs -> L2-normalized sparse counts`.   |
|------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------|

### equate.featurize.graph.DFLT_WL_ITERATIONS *= 3*

WL refinement rounds (the subtree depth). 3-5 is the usual range.

### *class* equate.featurize.graph.WLFeaturizer(`*`, iterations=3, label=None)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Weisfeiler-Lehman subtree featurizer: `graphs -> L2-normalized sparse counts`.

Fit on a corpus of graphs to fix the vocabulary of WL labels (one column per label
seen in any round), then transform graphs into count vectors over it; labels never
seen in the corpus are ignored. A fitted instance is itself a batch featurizer.

Two isomorphic graphs (same labels) always get the same vector; the converse holds
up to the WL test’s power (it cannot tell some regular graphs apart). Neighbors are
*out*-neighbors (a directed graph is refined along its edges), and edge weights are
ignored – the subtree kernel counts structure, not strength.

```pycon
>>> path3 = {0: [1], 1: [0, 2], 2: [1]}
>>> triangle = {0: [1, 2], 1: [0, 2], 2: [0, 1]}
>>> wl = WLFeaturizer(iterations=2).fit([path3, triangle])
>>> X = wl([path3, {'a': ['b'], 'b': ['a', 'c'], 'c': ['b']}, triangle])
>>> cos = (X @ X.T).toarray()  # rows are L2-normalized
>>> float(round(cos[0, 1], 6)), bool(cos[0, 2] < 1)  # isomorphic -> 1; path vs triangle < 1
(1.0, True)
```

#### fit(graphs)

Learn the WL-label vocabulary from `graphs`; returns `self`.

#### transform(graphs)

Count vectors (`csr`, one row per graph), L2-normalized.

### equate.featurize.graph.grakel_featurizer(`*`, kernel='WeisfeilerLehman', label=None, \*\*kernel_params)

A GraKeL graph kernel as a fittable featurizer — requires `equate[graph-kernels]`.

`kernel` names a class in `grakel.kernels` (`'WeisfeilerLehman'`,
`'ShortestPath'`, `'GraphletSampling'`, …), built with `normalize=True` and
`**kernel_params`. After `fit(corpus)`, a graph’s vector is its (normalized)
kernel value against each corpus graph — the empirical kernel map, so cosine/ANN work
on it like on any embedding.


# _autosummary/equate.featurize.records.html.md

# equate.featurize.records

The text of an object, for text featurizers: a record (mapping) is its joined values.

Text featurizers (TF-IDF, embedders) need a string. A record — a dict from JSON, a CSV row
— has none of its own, so it is read as its non-empty values joined by spaces; anything
else as `str(obj)`. This is what lets `match(records_a, records_b)` work on the
default vector route.

### Functions

| [`record_text`](_autosummary/equate.featurize.records.html.md#equate.featurize.records.record_text)(obj)   | Text of `obj`: a mapping's non-empty values joined by spaces, else `str(obj)`.   |
|---------------------------------------------------------------------|----------------------------------------------------------------------------------|

### equate.featurize.records.record_text(obj)

Text of `obj`: a mapping’s non-empty values joined by spaces, else `str(obj)`.

```pycon
>>> record_text({'name': 'Jon Smith', 'city': 'Paris', 'zip': None})
'Jon Smith Paris'
>>> record_text(42)
'42'
```

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)


# _autosummary/equate.featurize.text.html.md

# equate.featurize.text

Dense text-embedding featurizers, behind optional extras.

Each is a *lazily-built* strategy: the heavy library is imported only when the
strategy is actually constructed, via `equate._dependencies.require()`, so a
missing extra raises a friendly `MissingDependencyError` instead of breaking
`import equate`. A representative set is provided here; more embedders (bge-m3, e5,
nomic, cohere, voyage, and image/audio modalities) are added the same way as their
stages land — see the `equate-dev-add-strategy` skill.

### Functions

| [`sbert_featurizer`](_autosummary/equate.featurize.text.html.md#equate.featurize.text.sbert_featurizer)(\*[, model])   | Sentence-Transformers (SBERT) embedder — requires `equate[embeddings]`.   |
|----------------------------------------------------------------------------------|---------------------------------------------------------------------------|
| [`openai_featurizer`](_autosummary/equate.featurize.text.html.md#equate.featurize.text.openai_featurizer)(\*[, model])  | OpenAI embeddings — requires `equate[api]` and an `OPENAI_API_KEY`.       |

### equate.featurize.text.openai_featurizer(`*`, model='text-embedding-3-small')

OpenAI embeddings — requires `equate[api]` and an `OPENAI_API_KEY`.

Returns a batch featurizer `texts -> embedding matrix`.

### equate.featurize.text.sbert_featurizer(`*`, model='sentence-transformers/all-MiniLM-L6-v2')

Sentence-Transformers (SBERT) embedder — requires `equate[embeddings]`.

Returns a batch featurizer `texts -> L2-normalized embedding matrix`.


# _autosummary/equate.featurize.tfidf.html.md

# equate.featurize.tfidf

Pure-numpy/scipy character-n-gram TF-IDF — equate’s zero-heavy-dependency default
text featurizer (decision register D9). No scikit-learn or grub required.

Character n-grams make it robust to typos and morphology, which suits fuzzy name/SKU
matching; the output vectors are L2-normalized, so cosine similarity is a dot product.

### Functions

| [`mk_tfidf`](_autosummary/equate.featurize.tfidf.html.md#equate.featurize.tfidf.mk_tfidf)(\*learn_texts[, ngram_range, lowercase])   | Fit a char-n-gram TF-IDF on the given collection(s) and return the fitted, callable batch featurizer — the pure numpy/scipy replacement for the legacy grub-backed `equate.util.mk_text_to_vect`.   |
|------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`char_ngrams`](_autosummary/equate.featurize.tfidf.html.md#equate.featurize.tfidf.char_ngrams)(text[, ngram_range, lowercase])         | Character n-grams of `text` over the inclusive `ngram_range`.                                                                                                                                       |

### Classes

| [`TfidfFeaturizer`](_autosummary/equate.featurize.tfidf.html.md#equate.featurize.tfidf.TfidfFeaturizer)(\*[, ngram_range, lowercase])   | Fittable char-n-gram TF-IDF featurizer producing L2-normalized sparse vectors.   |
|--------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------|

### *class* equate.featurize.tfidf.TfidfFeaturizer(`*`, ngram_range=(2, 4), lowercase=True)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Fittable char-n-gram TF-IDF featurizer producing L2-normalized sparse vectors.

Fit on a corpus to learn the vocabulary and inverse document frequencies, then
transform texts to vectors. A fitted instance is itself a batch featurizer, so
`vecs = featurizer(texts)` works.

#### meta *= FeaturizerMeta(output_kinds=('vector',), normalize=True, dim=None, license='core', max_seq_len=None, query_prefix=None, passage_prefix=None, truncatable_to=())*

declared metadata (see equate.base.FeaturizerMeta)

### equate.featurize.tfidf.char_ngrams(text, ngram_range=(2, 4), `*`, lowercase=True)

Character n-grams of `text` over the inclusive `ngram_range`.

The whole string is padded with one leading and one trailing space (so prefixes and
suffixes are captured), and n-grams slide over the entire padded string — they *may
therefore span the spaces between words*. This is deliberate (it helps fuzzy
name/SKU matching) and differs from scikit-learn’s per-word `char_wb` analyzer. A
text too short for any `n` in the range falls back to the padded string itself, so
tiny or empty inputs still yield a (single) feature rather than an all-zero vector.
A record (a mapping) is read through [`record_text()`](_autosummary/equate.featurize.records.html.md#equate.featurize.records.record_text);
any other non-string raises `TypeError`.

```pycon
>>> char_ngrams('cat', (2, 3))
[' c', 'ca', 'at', 't ', ' ca', 'cat', 'at ']
>>> char_ngrams('', (3, 4))          # too short for any n: falls back to the padding
['  ']
```

### equate.featurize.tfidf.mk_tfidf(\*learn_texts, ngram_range=(2, 4), lowercase=True)

Fit a char-n-gram TF-IDF on the given collection(s) and return the fitted,
callable batch featurizer — the pure numpy/scipy replacement for the legacy
grub-backed `equate.util.mk_text_to_vect`.


# _autosummary/equate.fusion.html.md

# equate.fusion

Fuse aligned records field by field, weighting sources by trust, and report conflicts.

The stage after `equate.align_sources()` (data fusion, or “truth discovery” when the
source weights are learned): for each item, each field’s candidate values are grouped
into **votes** (values that agree), each vote weighs the summed `trust` of the sources
behind it, and the heaviest vote wins. The value kept is the one from the most trusted
source in the winning vote, and its source is recorded as the field’s provenance.

A field is a **conflict** when a losing vote weighs at least `conflict_ratio` of the
winning one: trusted sources disagree (a field no source is trusted for never is).
Numbers agree only when equal by default: give timing fields a tolerance, e.g.
`agree={'start': lambda a, b: abs(a - b) < 0.1}`. A noisy, low-trust source contradicting a trusted
one is expected and not reported; two trusted sources disagreeing is exactly what a
person should check.

```pycon
>>> from equate import align_sources
>>> sheet = [{'text': 'bonjour', 'fr': 'hello'}, {'text': 'merci', 'fr': 'thanks'}]
>>> ocr = [{'text': 'bonjour'}, {'text': 'mercl'}]
>>> audio = [{'text': 'bonjou', 'start': 0.0}, {'text': 'merci', 'start': 1.5}]
>>> al = align_sources({'sheet': sheet, 'ocr': ocr, 'audio': audio})
>>> fused = fuse(al, trust={'audio': {'text': 0.3}})
>>> [item.values for item in fused]
[{'text': 'bonjour', 'fr': 'hello', 'start': 0.0},
 {'text': 'merci', 'fr': 'thanks', 'start': 1.5}]
>>> [(c.field, c.votes[1].sources) for c in fused[1].conflicts]
[('text', ['ocr'])]
```

### Module Attributes

| [`DFLT_CONFLICT_RATIO`](_autosummary/equate.fusion.html.md#equate.fusion.DFLT_CONFLICT_RATIO)   | a losing vote weighing at least this fraction of the winner makes the field a conflict   |
|------------------------------------------------------------------------|------------------------------------------------------------------------------------------|
| [`DFLT_TRUST`](_autosummary/equate.fusion.html.md#equate.fusion.DFLT_TRUST)            | the trust of a source (or a source's field) that `trust` does not mention                |

### Functions

| [`fuse`](_autosummary/equate.fusion.html.md#equate.fusion.fuse)(groups, \*[, trust, agree, ...])   | Fuse each aligned item's records into one, field by field.                                 |
|------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------|
| [`default_agree`](_autosummary/equate.fusion.html.md#equate.fusion.default_agree)(a, b)                     | Whether two field values agree: `==`, strings compared case- and whitespace-insensitively. |

### Classes

| [`Fusion`](_autosummary/equate.fusion.html.md#equate.fusion.Fusion)(items, sources)                          | The result of [`fuse()`](_autosummary/equate.fusion.html.md#equate.fusion.fuse): one [`FusedItem`](_autosummary/equate.fusion.html.md#equate.fusion.FusedItem) per aligned item, in order.   |
|--------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`FusedItem`](_autosummary/equate.fusion.html.md#equate.fusion.FusedItem)(values, provenance[, conflicts, ...]) | One item, fused.                                                                                                                                                    |
| [`FieldVote`](_autosummary/equate.fusion.html.md#equate.fusion.FieldVote)(value, sources, weight)               | A value some sources agree on, and the summed trust behind it.                                                                                                      |
| [`FieldConflict`](_autosummary/equate.fusion.html.md#equate.fusion.FieldConflict)(field, votes)                     | A field whose trusted sources disagree.                                                                                                                             |

### equate.fusion.DFLT_CONFLICT_RATIO *= 0.5*

a losing vote weighing at least this fraction of the winner makes the field a conflict

### equate.fusion.DFLT_TRUST *= 1.0*

the trust of a source (or a source’s field) that `trust` does not mention

### *class* equate.fusion.FieldConflict(field, votes)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

A field whose trusted sources disagree. `votes` is heaviest first; the first is
the value kept.

#### *property* value

The value kept.

### *class* equate.fusion.FieldVote(value, sources, weight)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

A value some sources agree on, and the summed trust behind it.

### *class* equate.fusion.FusedItem(values, provenance, conflicts=list(), votes=dict(), members=dict(), missing=list(), margin=None, reordered=False)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

One item, fused.

- `values`: `{field: value}`;
- `provenance`: `{field: source}`, the source each value was taken from;
- `conflicts`: the [`FieldConflict`](_autosummary/equate.fusion.html.md#equate.fusion.FieldConflict) fields;
- `votes`: `{field: [FieldVote, ...]}` for every field, heaviest first (what a
  trust estimator or a review screen reads);
- `members`: `{source: index}` of the records fused (from the alignment);
- `missing`: the sources that have no record for this item;
- `margin` / `reordered`: carried over from the alignment (low margin = unsure).

#### *property* needs_review

Whether the item has a conflict or is out of order (margins are the caller’s
to threshold: their scale depends on the comparators).

### *class* equate.fusion.Fusion(items, sources)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

The result of [`fuse()`](_autosummary/equate.fusion.html.md#equate.fusion.fuse): one [`FusedItem`](_autosummary/equate.fusion.html.md#equate.fusion.FusedItem) per aligned item, in order.

#### *property* conflicts

`(item_index, FieldConflict)` for every conflict, in item order.

#### *property* unmatched

The items only one source has (the others lack them), when there are several
sources.

### equate.fusion.default_agree(a, b)

Whether two field values agree: `==`, strings compared case- and
whitespace-insensitively.

```pycon
>>> default_agree(' Merci  beaucoup', 'merci beaucoup')
True
```

### equate.fusion.fuse(groups, `*`, trust=None, agree=None, conflict_ratio=0.5, fields=None)

Fuse each aligned item’s records into one, field by field.

`groups` is a [`SourceAlignment`](_autosummary/equate.sources.html.md#equate.sources.SourceAlignment) (from
`align_sources()`) or any iterable of its
[`SourceGroup`](_autosummary/equate.sources.html.md#equate.sources.SourceGroup) items.

- `trust`: `{source: weight}` or `{source: {field: weight}}`; anything unstated
  weighs [`DFLT_TRUST`](_autosummary/equate.fusion.html.md#equate.fusion.DFLT_TRUST) (so the default is equal trust). A weight of `0` keeps a
  source’s value only when no other source has the field.
- `agree`: when two values of a field agree: `None` ([`default_agree()`](_autosummary/equate.fusion.html.md#equate.fusion.default_agree)), a
  predicate `(a, b) -> bool`, or `{field: predicate}`.
- `conflict_ratio`: a field is a conflict when a losing vote weighs at least this
  fraction of the winning one.
- `fields`: the fields to fuse (default: every field of every record, in the order
  first seen).

Returns a [`Fusion`](_autosummary/equate.fusion.html.md#equate.fusion.Fusion): iterate it for [`FusedItem`](_autosummary/equate.fusion.html.md#equate.fusion.FusedItem) items; `.conflicts` and
`.unmatched` list what a person should look at.


# _autosummary/equate.interactive.html.md

# equate.interactive

The interactive stage: human-in-the-loop review and re-optimization.

The payoff of retaining **top-k candidates with scores** (doc 08-interactive): a user can
edit a match and the system re-solves the rest from the remembered alternatives. The pieces:

- [`CandidateStore`](_autosummary/equate.interactive.html.md#equate.interactive.CandidateStore) — the per-item top-k SSOT (built from a score matrix; serializable);
- [`k_best_assignments()`](_autosummary/equate.interactive.html.md#equate.interactive.k_best_assignments) — Murty’s k-best global matchings, in order (in-house, pure scipy);
- [`ConstraintSet`](_autosummary/equate.interactive.html.md#equate.interactive.ConstraintSet) + [`reoptimize()`](_autosummary/equate.interactive.html.md#equate.interactive.reoptimize) — every edit is a force/forbid constraint,
  re-solved with one constrained LAP, not a from-scratch recompute;
- [`review_queue()`](_autosummary/equate.interactive.html.md#equate.interactive.review_queue) / [`uncertainty_sampling()`](_autosummary/equate.interactive.html.md#equate.interactive.uncertainty_sampling) — rank items by confidence margin for
  human review and active-learning query selection.

Structured explanations use [`equate.base.Explanation`](_autosummary/equate.base.html.md#equate.base.Explanation). Heavier active-learning
backends (modAL / scikit-activeml) are optional (`equate[active]`); the margin-based
query strategy here needs no extra.

### Functions

| [`k_best_assignments`](_autosummary/equate.interactive.html.md#equate.interactive.k_best_assignments)(cost, k)                    | The `k` lowest-cost assignments of `cost`, in increasing-cost order (Murty).                          |
|-------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------|
| [`solve_constrained`](_autosummary/equate.interactive.html.md#equate.interactive.solve_constrained)(cost[, forced, forbidden])   | Minimum-cost assignment of `cost` with edge constraints.                                              |
| [`reoptimize`](_autosummary/equate.interactive.html.md#equate.interactive.reoptimize)(scores[, constraints, sense])       | Re-solve the optimal 1:1 assignment honoring `constraints` (confirmed/rejected).                      |
| [`review_queue`](_autosummary/equate.interactive.html.md#equate.interactive.review_queue)(candidate_store, \*[, ...])       | Order the left items of a [`CandidateStore`](_autosummary/equate.interactive.html.md#equate.interactive.CandidateStore) for review. |
| [`uncertainty_sampling`](_autosummary/equate.interactive.html.md#equate.interactive.uncertainty_sampling)(candidate_store, \*[, n]) | Active-learning query: the `n` most uncertain items to label next.                                    |

### Classes

| [`CandidateStore`](_autosummary/equate.interactive.html.md#equate.interactive.CandidateStore)(candidates[, sense, ...])   | Per left index `i`, its top-k `(right_index, score)` candidates, best-first.                      |
|---------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------|
| [`ConstraintSet`](_autosummary/equate.interactive.html.md#equate.interactive.ConstraintSet)([forced, forbidden])         | Append-only record of user edits: `forced` (confirmed) and `forbidden` (rejected) `(i, j)` edges. |

### *class* equate.interactive.CandidateStore(candidates, sense='maximize', row_labels=None, col_labels=None)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Per left index `i`, its top-k `(right_index, score)` candidates, best-first.

Iterating yields the top-1 `(i, j)` pairs, so `dict(store)` gives the greedy 1:n
match. `row_labels` / `col_labels` name the two collections.

#### *classmethod* from_scores(scores, `*`, k=5, sense='maximize', row_labels=None, col_labels=None)

Build a store of each row’s top-`k` candidates from a (dense or sparse) score
matrix.

A **sparse** matrix considers only its stored (candidate) cells — which is exactly
the blocking semantics (an absent cell is not a candidate), so for a blocked matrix
this intentionally differs from the dense all-cells behavior regardless of `sense`.

#### margin(i)

Confidence gap between item `i`’s top-1 and top-2 candidate scores.

A *small* margin means the top choice is uncertain (two close candidates) — the
signal for review triage and active-learning query selection. An item with 0 or 1
candidates is unambiguous (no rival to be confused with), so its margin is `+inf`
— it sorts LAST in a most-uncertain-first queue, never spuriously to the front.

#### top(i, n=1)

The top-`n` `(right_index, score)` candidates for left item `i`.

### *class* equate.interactive.ConstraintSet(forced=list(), forbidden=list())

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Append-only record of user edits: `forced` (confirmed) and `forbidden`
(rejected) `(i, j)` edges.

#### confirm(i, j)

Force edge `(i, j)` into the assignment (a user-confirmed match).

#### reject(i, j)

Forbid edge `(i, j)` from the assignment (a user-rejected match).

### equate.interactive.k_best_assignments(cost, k)

The `k` lowest-cost assignments of `cost`, in increasing-cost order (Murty).

Returns a list of `(assignment: {i: j}, total_cost)` — fewer than `k` if there are
not that many feasible assignments.

```pycon
>>> [c for _, c in k_best_assignments([[1, 2], [2, 1]], 2)]
[2.0, 4.0]
```

### equate.interactive.reoptimize(scores, constraints=None, `*`, sense='maximize')

Re-solve the optimal 1:1 assignment honoring `constraints` (confirmed/rejected).

Returns the matched `(i, j)` pairs. A rejected pair is a *hole* (a non-candidate, the
blocked-matching semantics of D11), not an `inf` cost: the re-solve matches as many
non-rejected pairs as possible, then the best score, so rejecting every candidate of an
item leaves it unmatched. Raises `ValueError` only if the constraints contradict each
other (the same pair both confirmed and rejected, or two confirms sharing a row or
column). This is O(one LAP): the whole point is that an edit is a cheap constrained
re-solve, not a from-scratch recompute.

### equate.interactive.review_queue(candidate_store, `*`, most_uncertain_first=True)

Order the left items of a [`CandidateStore`](_autosummary/equate.interactive.html.md#equate.interactive.CandidateStore) for review.

By default the most-uncertain items (smallest top-1/top-2 margin) come first — the
decisions a human should look at soonest.

### equate.interactive.solve_constrained(cost, forced=(), forbidden=())

Minimum-cost assignment of `cost` with edge constraints.

`forced` = `(i, j)` edges that MUST be in the assignment; `forbidden` = `(i, j)`
edges that must NOT. Returns `(assignment: {i: j}, total_cost)` or `None` if the
constraints admit no valid assignment.

### equate.interactive.uncertainty_sampling(candidate_store, `*`, n=10)

Active-learning query: the `n` most uncertain items to label next.

Uncertainty sampling — label the items whose top choice is least certain (smallest
margin), since those labels are the most informative for training a matcher.

### Modules

| [`candidate_store`](_autosummary/equate.interactive.candidate_store.html.md#module-equate.interactive.candidate_store)   | The CandidateStore: per left-item top-k candidates with scores — the SSOT for review and interactive re-optimization.   |
|--------------------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------|
| [`constraints`](_autosummary/equate.interactive.constraints.html.md#module-equate.interactive.constraints)           | Interactive constraints and re-optimization: every user edit is a constraint, not a recompute.                          |
| [`kbest`](_autosummary/equate.interactive.kbest.html.md#module-equate.interactive.kbest)                       | k-best assignments via Murty's algorithm (in-house; pure numpy/scipy).                                                  |
| [`review`](_autosummary/equate.interactive.review.html.md#module-equate.interactive.review)                     | Human review triage and active-learning query selection.                                                                |


# _autosummary/equate.interactive.candidate_store.html.md

# equate.interactive.candidate_store

The CandidateStore: per left-item top-k candidates with scores — the SSOT for review
and interactive re-optimization.

Retaining the top-k candidates (not just the single best) is what lets a user edit a match
and have the system re-solve from the remembered alternatives (doc 08-interactive). It is a
plain dataclass so it serializes (e.g. persist with `dol.cache_this` to resume a session).

### Classes

| [`CandidateStore`](_autosummary/equate.interactive.candidate_store.html.md#equate.interactive.candidate_store.CandidateStore)(candidates[, sense, ...])   | Per left index `i`, its top-k `(right_index, score)` candidates, best-first.   |
|---------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------|

### *class* equate.interactive.candidate_store.CandidateStore(candidates, sense='maximize', row_labels=None, col_labels=None)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Per left index `i`, its top-k `(right_index, score)` candidates, best-first.

Iterating yields the top-1 `(i, j)` pairs, so `dict(store)` gives the greedy 1:n
match. `row_labels` / `col_labels` name the two collections.

#### *classmethod* from_scores(scores, `*`, k=5, sense='maximize', row_labels=None, col_labels=None)

Build a store of each row’s top-`k` candidates from a (dense or sparse) score
matrix.

A **sparse** matrix considers only its stored (candidate) cells — which is exactly
the blocking semantics (an absent cell is not a candidate), so for a blocked matrix
this intentionally differs from the dense all-cells behavior regardless of `sense`.

#### margin(i)

Confidence gap between item `i`’s top-1 and top-2 candidate scores.

A *small* margin means the top choice is uncertain (two close candidates) — the
signal for review triage and active-learning query selection. An item with 0 or 1
candidates is unambiguous (no rival to be confused with), so its margin is `+inf`
— it sorts LAST in a most-uncertain-first queue, never spuriously to the front.

#### top(i, n=1)

The top-`n` `(right_index, score)` candidates for left item `i`.


# _autosummary/equate.interactive.constraints.html.md

# equate.interactive.constraints

Interactive constraints and re-optimization: every user edit is a constraint, not a
recompute.

A *confirm* forces an edge into the assignment; a *reject* forbids one. [`reoptimize()`](_autosummary/equate.interactive.constraints.html.md#equate.interactive.constraints.reoptimize)
re-solves the optimal assignment honoring the accumulated constraints — the primitive
behind “edit a match and the system updates the rest from the remembered alternatives”
(doc 08-interactive). The constraint set is append-only so a session’s edit history is a
replayable log.

### Functions

| [`reoptimize`](_autosummary/equate.interactive.constraints.html.md#equate.interactive.constraints.reoptimize)(scores[, constraints, sense])   | Re-solve the optimal 1:1 assignment honoring `constraints` (confirmed/rejected).   |
|---------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------|

### Classes

| [`ConstraintSet`](_autosummary/equate.interactive.constraints.html.md#equate.interactive.constraints.ConstraintSet)([forced, forbidden])   | Append-only record of user edits: `forced` (confirmed) and `forbidden` (rejected) `(i, j)` edges.   |
|---------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------|

### *class* equate.interactive.constraints.ConstraintSet(forced=list(), forbidden=list())

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Append-only record of user edits: `forced` (confirmed) and `forbidden`
(rejected) `(i, j)` edges.

#### confirm(i, j)

Force edge `(i, j)` into the assignment (a user-confirmed match).

#### reject(i, j)

Forbid edge `(i, j)` from the assignment (a user-rejected match).

### equate.interactive.constraints.reoptimize(scores, constraints=None, `*`, sense='maximize')

Re-solve the optimal 1:1 assignment honoring `constraints` (confirmed/rejected).

Returns the matched `(i, j)` pairs. A rejected pair is a *hole* (a non-candidate, the
blocked-matching semantics of D11), not an `inf` cost: the re-solve matches as many
non-rejected pairs as possible, then the best score, so rejecting every candidate of an
item leaves it unmatched. Raises `ValueError` only if the constraints contradict each
other (the same pair both confirmed and rejected, or two confirms sharing a row or
column). This is O(one LAP): the whole point is that an edit is a cheap constrained
re-solve, not a from-scratch recompute.


# _autosummary/equate.interactive.kbest.html.md

# equate.interactive.kbest

k-best assignments via Murty’s algorithm (in-house; pure numpy/scipy).

Enumerating the k lowest-cost assignments *in order* is the substrate for interactive
re-optimization: retain the top-k global matchings so that when a user confirms or rejects
an edge, the next-best consistent assignment is already known (decision register D10 /
doc 08-interactive). No well-maintained pure-Python Murty exists on PyPI, so equate ships
one. `solve_constrained` (a LAP with forced / forbidden edges) is also the primitive the
interactive re-optimization uses directly.

### Functions

| [`solve_constrained`](_autosummary/equate.interactive.kbest.html.md#equate.interactive.kbest.solve_constrained)(cost[, forced, forbidden])   | Minimum-cost assignment of `cost` with edge constraints.                     |
|-------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------|
| [`k_best_assignments`](_autosummary/equate.interactive.kbest.html.md#equate.interactive.kbest.k_best_assignments)(cost, k)                    | The `k` lowest-cost assignments of `cost`, in increasing-cost order (Murty). |

### equate.interactive.kbest.k_best_assignments(cost, k)

The `k` lowest-cost assignments of `cost`, in increasing-cost order (Murty).

Returns a list of `(assignment: {i: j}, total_cost)` — fewer than `k` if there are
not that many feasible assignments.

```pycon
>>> [c for _, c in k_best_assignments([[1, 2], [2, 1]], 2)]
[2.0, 4.0]
```

### equate.interactive.kbest.solve_constrained(cost, forced=(), forbidden=())

Minimum-cost assignment of `cost` with edge constraints.

`forced` = `(i, j)` edges that MUST be in the assignment; `forbidden` = `(i, j)`
edges that must NOT. Returns `(assignment: {i: j}, total_cost)` or `None` if the
constraints admit no valid assignment.


# _autosummary/equate.interactive.review.html.md

# equate.interactive.review

Human review triage and active-learning query selection.

Both rank items by *uncertainty* — the confidence margin between an item’s top-1 and top-2
candidates (small margin = an ambiguous, review-worthy decision). [`review_queue()`](_autosummary/equate.interactive.review.html.md#equate.interactive.review.review_queue)
orders items for a verification UI; [`uncertainty_sampling()`](_autosummary/equate.interactive.review.html.md#equate.interactive.review.uncertainty_sampling) picks the most-informative
items for an oracle to label (active learning). An `Oracle` is any callable
`(i, j) -> bool` (a human, an LLM, or a crowd) — kept as a plain protocol, not a class.

### Functions

| [`review_queue`](_autosummary/equate.interactive.review.html.md#equate.interactive.review.review_queue)(candidate_store, \*[, ...])       | Order the left items of a [`CandidateStore`](_autosummary/equate.interactive.html.md#equate.interactive.CandidateStore) for review.   |
|-------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------|
| [`uncertainty_sampling`](_autosummary/equate.interactive.review.html.md#equate.interactive.review.uncertainty_sampling)(candidate_store, \*[, n]) | Active-learning query: the `n` most uncertain items to label next.                                                                        |

### equate.interactive.review.review_queue(candidate_store, `*`, most_uncertain_first=True)

Order the left items of a [`CandidateStore`](_autosummary/equate.interactive.html.md#equate.interactive.CandidateStore) for review.

By default the most-uncertain items (smallest top-1/top-2 margin) come first — the
decisions a human should look at soonest.

### equate.interactive.review.uncertainty_sampling(candidate_store, `*`, n=10)

Active-learning query: the `n` most uncertain items to label next.

Uncertainty sampling — label the items whose top choice is least certain (smallest
margin), since those labels are the most informative for training a matcher.


# _autosummary/equate.matching.html.md

# equate.matching

The match stage (③): turn a score matrix into a correspondence.

A *Matcher* is a strategy over a score structure — the choice is the **objective**, not
the algorithm (decision register D4). Select by name via the [`matchers`](_autosummary/equate.matching.html.md#equate.matching.matchers) registry or
pass a callable `(scores, *, sense) -> pairs`. The optimal matcher is sparse-aware
(routes a blocked matrix to the sparse LAP); soft matching (optimal transport) lives in a
parallel [`soft_match()`](_autosummary/equate.matching.html.md#equate.matching.soft_match) / [`harden()`](_autosummary/equate.matching.html.md#equate.matching.harden) seam.

### Module Attributes

| [`matchers`](_autosummary/equate.matching.html.md#equate.matching.matchers)   | the match-stage strategy registry (name -> lazy factory)   |
|-------------------------------------------------------------|------------------------------------------------------------|

### Functions

| [`resolve_matcher`](_autosummary/equate.matching.html.md#equate.matching.resolve_matcher)([spec])                          | Resolve `spec` to a runner `(scores_or_scorematrix, *, sense=None) -> pairs`.                                                    |
|---------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------|
| [`optimal_matching`](_autosummary/equate.matching.html.md#equate.matching.optimal_matching)(scores, \*[, sense])            | Globally optimal 1:1 assignment (the linear assignment problem).                                                                 |
| [`greedy_matching`](_autosummary/equate.matching.html.md#equate.matching.greedy_matching)(scores, \*[, sense])             | Greedy 1:1: repeatedly take the best still-available `(i, j)`, removing both.                                                    |
| [`stable_matching`](_autosummary/equate.matching.html.md#equate.matching.stable_matching)(scores, \*[, sense])             | Gale-Shapley stable matching (optimizes stability, not total score).                                                             |
| [`soft_match`](_autosummary/equate.matching.html.md#equate.matching.soft_match)(scores, \*[, sense, reg, a, b])       | Entropic optimal-transport (Sinkhorn) plan over the cost derived from `scores`.                                                  |
| [`harden`](_autosummary/equate.matching.html.md#equate.matching.harden)(plan)                                     | Recover a hard 1:1 assignment from a transport `plan` (LAP maximizing mass).                                                     |
| [`resolve_quadratic_matcher`](_autosummary/equate.matching.html.md#equate.matching.resolve_quadratic_matcher)([spec])                | A registered name (built with `**config`) or a callable `(G1, G2, **kw) -> Matching`.                                            |
| [`align`](_autosummary/equate.matching.html.md#equate.matching.align)(G1, G2, \*[, how, node_affinity, seeds])   | Align the nodes of two graphs -> a [`Matching`](_autosummary/equate.base.html.md#equate.base.Matching) of node pairs. |
| [`isorank`](_autosummary/equate.matching.html.md#equate.matching.isorank)(G1, G2, \*[, node_affinity, seeds, ...]) | Align two graphs with IsoRank -> a [`Matching`](_autosummary/equate.base.html.md#equate.base.Matching) of node pairs. |
| [`rrwm`](_autosummary/equate.matching.html.md#equate.matching.rrwm)(G1, G2, \*[, node_affinity, seeds, ...])    | Align two graphs with pygmtools' RRWM — requires `equate[graph-matching]`.                                                       |

### equate.matching.align(G1, G2, `*`, how='isorank', node_affinity=None, seeds=None, \*\*config)

Align the nodes of two graphs -> a [`Matching`](_autosummary/equate.base.html.md#equate.base.Matching) of node pairs.

`how` picks the quadratic matcher (`'isorank'` core, `'rrwm'` via
`equate[graph-matching]`, or a callable); `node_affinity` is an optional prior
(an `(n1, n2)` array or a `(u, v) -> float` callable, non-negative) and usually
what makes topology-only alignment work (see `isorank_scores()`); `seeds` are
known `(G1 node, G2 node)` anchors. Other keywords configure the matcher (e.g.
`extract='greedy'`, `alpha=0.9`). Graphs may be networkx graphs, `{node:
neighbors}` mappings or adjacency matrices.

```pycon
>>> star = {'hub': ['x', 'y', 'z'], 'x': ['hub'], 'y': ['hub'], 'z': ['hub']}
>>> other = {0: [3], 1: [3], 2: [3], 3: [0, 1, 2]}
>>> dict(align(star, other).labeled_pairs())['hub']
3
```

### equate.matching.greedy_matching(scores, `*`, sense=None)

Greedy 1:1: repeatedly take the best still-available `(i, j)`, removing both.

Order-dependent and not globally optimal, but fast. Iterates
[`stored_entries()`](_autosummary/equate.base.html.md#equate.base.ScoreMatrix.stored_entries), so for a sparse (blocked) matrix only
the stored candidate cells are considered — an absent cell is never a match.

### equate.matching.harden(plan)

Recover a hard 1:1 assignment from a transport `plan` (LAP maximizing mass).

### equate.matching.isorank(G1, G2, `*`, node_affinity=None, seeds=None, extract='optimal', label=None, \*\*config)

Align two graphs with IsoRank -> a [`Matching`](_autosummary/equate.base.html.md#equate.base.Matching) of node pairs.

`matching.labeled_pairs()` yields `(G1 node, G2 node)`; `.plan` holds the full
IsoRank score matrix. `extract` is the flat matcher that turns it into a 1:1
correspondence (any name or callable [`equate.matching.resolve_matcher()`](_autosummary/equate.matching.html.md#equate.matching.resolve_matcher) takes);
`**config` goes to `isorank_scores()` (`alpha`, `max_iter`, `tol`).

```pycon
>>> G1 = {'a': ['b'], 'b': ['a', 'c', 'd'], 'c': ['b'], 'd': ['b', 'e'], 'e': ['d']}
>>> G2 = {1: [2, 4], 2: [1], 3: [4], 4: [1, 3, 5], 5: [4]}  # the same graph, renamed
>>> dict(isorank(G1, G2).labeled_pairs())['b'], dict(isorank(G1, G2).labeled_pairs())['d']
(4, 1)
```

### equate.matching.matchers *= <equate.registry.Registry object>*

the match-stage strategy registry (name -> lazy factory)

### equate.matching.optimal_matching(scores, `*`, sense=None)

Globally optimal 1:1 assignment (the linear assignment problem).

Accepts a [`ScoreMatrix`](_autosummary/equate.base.html.md#equate.base.ScoreMatrix) (native) or a raw dense/sparse array with
`sense=` (back-compat). Solves `linear_sum_assignment` on
[`dense_cost()`](_autosummary/equate.base.html.md#equate.base.ScoreMatrix.dense_cost) — so a **sparse (blocked)** matrix has its
absent cells worst-cased (never preferred over a real pair) and any assignment landing
on a non-candidate cell is dropped via [`candidate_mask()`](_autosummary/equate.base.html.md#equate.base.ScoreMatrix.candidate_mask):
a row with no candidate is left unmatched (a *partial* matching), an all-absent matrix
yields no matches. Densifying the cost is a correctness stopgap; a non-densifying
sparse LAP is a future optimization (scipy’s sparse solver silently drops
explicitly-stored zero-score candidates, so it is not used here).

### equate.matching.resolve_matcher(spec='optimal', \*\*config)

Resolve `spec` to a runner `(scores_or_scorematrix, *, sense=None) -> pairs`.

A registered name (or a facade `how=` alias like `'assign' -> 'optimal'`) is built
via the registry; a callable is used as-is. The returned runner coerces its argument to
a [`ScoreMatrix`](_autosummary/equate.base.html.md#equate.base.ScoreMatrix) and then either hands that matrix to a **native**
matcher (so it worst-cases holes through the sanctioned views) or hands a **legacy**
raw-array matcher a hole-worst-cased dense array — so the sparse hole-worst-casing holds
no matter which contract the matcher follows (D11).

Note this returns a *runner*, not `spec` itself: unlike the pre-D11 version it is no
longer an identity passthrough for a callable (`resolve_matcher(f) is f` was true, and
is not any more). The runner carries the wrapped matcher’s `__name__`/`__doc__`, and
the original is recoverable via `__wrapped__`.

### equate.matching.resolve_quadratic_matcher(spec='isorank', \*\*config)

A registered name (built with `**config`) or a callable `(G1, G2, **kw) -> Matching`.

### equate.matching.rrwm(G1, G2, `*`, node_affinity=None, seeds=None, extract='optimal', label=None, sigma=1.0, \*\*rrwm_params)

Align two graphs with pygmtools’ RRWM — requires `equate[graph-matching]`.

Builds the quadratic affinity `K` from Gaussian edge-weight agreement (bandwidth
`sigma`) with `node_affinity` on its diagonal, solves it with `pygmtools.rrwm`
(`**rrwm_params` forwarded), and extracts a 1:1 correspondence with the flat
`extract` matcher. Seeds *condition* the solve: every assignment contradicting one
(its node paired elsewhere) is removed from `K` and the seed pair gets the top
affinity, so the rest is aligned around it; seeds are then kept as given. Graphs with
no edges and no prior fall back to a uniform node affinity. Uses the numpy backend
and never changes pygmtools’ global backend.

### equate.matching.soft_match(scores, `*`, sense=None, reg=0.1, a=None, b=None)

Entropic optimal-transport (Sinkhorn) plan over the cost derived from `scores`.

Accepts a [`ScoreMatrix`](_autosummary/equate.base.html.md#equate.base.ScoreMatrix) (native) or a raw array with `sense=`.
Returns a dense transport-plan matrix whose rows/cols sum to the marginals `a`/`b`
(uniform by default). Requires `equate[ot]` (POT). `reg` (entropic regularization)
must be > 0 (`reg=0` divides by zero inside Sinkhorn).

### equate.matching.stable_matching(scores, `*`, sense=None)

Gale-Shapley stable matching (optimizes stability, not total score).

See [`equate.util.stable_marriage_matching()`](_autosummary/equate.util.html.md#equate.util.stable_marriage_matching). Ranks preferences by
[`dense_cost()`](_autosummary/equate.base.html.md#equate.base.ScoreMatrix.dense_cost) (absent cells worst-cased), so a sparse
(blocked) cell never out-ranks a real candidate; hole-assignments are then dropped via
[`candidate_mask()`](_autosummary/equate.base.html.md#equate.base.ScoreMatrix.candidate_mask).

### Modules

| [`assign`](_autosummary/equate.matching.assign.html.md#module-equate.matching.assign)                   | Assignment matchers (stage ③): turn a score matrix into matched `(i, j)` pairs.                                                                                               |
|---------------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`embedding_align`](_autosummary/equate.matching.embedding_align.html.md#module-equate.matching.embedding_align) | Embedding-based network alignment: embed both graphs' nodes, then match the embeddings.                                                                                       |
| [`quadratic`](_autosummary/equate.matching.quadratic.html.md#module-equate.matching.quadratic)             | Quadratic matchers: align the *nodes* of two graphs (network alignment).                                                                                                      |
| [`soft`](_autosummary/equate.matching.soft.html.md#module-equate.matching.soft)                       | Soft / optimal-transport matching (stage ③): a fractional transport plan rather than a hard assignment — the home for graded, partial, unequal-mass and cross-modal matching. |


# _autosummary/equate.matching.assign.html.md

# equate.matching.assign

Assignment matchers (stage ③): turn a score matrix into matched `(i, j)` pairs.

Expose the *objective* (optimal / greedy / stable), not the algorithm. The optimal
matcher is **sparse-aware**: a blocked (sparse) score matrix routes to the sparse LAP
solver instead of densifying. All route similarity→cost through the `to_cost` SSOT
(decision register D2), so a `sense` of `'maximize'` (similarity) or `'minimize'`
(distance) is honored consistently.

### Functions

| [`optimal_matching`](_autosummary/equate.matching.assign.html.md#equate.matching.assign.optimal_matching)(scores, \*[, sense])   | Globally optimal 1:1 assignment (the linear assignment problem).              |
|------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------|
| [`greedy_matching`](_autosummary/equate.matching.assign.html.md#equate.matching.assign.greedy_matching)(scores, \*[, sense])    | Greedy 1:1: repeatedly take the best still-available `(i, j)`, removing both. |
| [`stable_matching`](_autosummary/equate.matching.assign.html.md#equate.matching.assign.stable_matching)(scores, \*[, sense])    | Gale-Shapley stable matching (optimizes stability, not total score).          |

### equate.matching.assign.greedy_matching(scores, `*`, sense=None)

Greedy 1:1: repeatedly take the best still-available `(i, j)`, removing both.

Order-dependent and not globally optimal, but fast. Iterates
[`stored_entries()`](_autosummary/equate.base.html.md#equate.base.ScoreMatrix.stored_entries), so for a sparse (blocked) matrix only
the stored candidate cells are considered — an absent cell is never a match.

### equate.matching.assign.optimal_matching(scores, `*`, sense=None)

Globally optimal 1:1 assignment (the linear assignment problem).

Accepts a [`ScoreMatrix`](_autosummary/equate.base.html.md#equate.base.ScoreMatrix) (native) or a raw dense/sparse array with
`sense=` (back-compat). Solves `linear_sum_assignment` on
[`dense_cost()`](_autosummary/equate.base.html.md#equate.base.ScoreMatrix.dense_cost) — so a **sparse (blocked)** matrix has its
absent cells worst-cased (never preferred over a real pair) and any assignment landing
on a non-candidate cell is dropped via [`candidate_mask()`](_autosummary/equate.base.html.md#equate.base.ScoreMatrix.candidate_mask):
a row with no candidate is left unmatched (a *partial* matching), an all-absent matrix
yields no matches. Densifying the cost is a correctness stopgap; a non-densifying
sparse LAP is a future optimization (scipy’s sparse solver silently drops
explicitly-stored zero-score candidates, so it is not used here).

### equate.matching.assign.stable_matching(scores, `*`, sense=None)

Gale-Shapley stable matching (optimizes stability, not total score).

See [`equate.util.stable_marriage_matching()`](_autosummary/equate.util.html.md#equate.util.stable_marriage_matching). Ranks preferences by
[`dense_cost()`](_autosummary/equate.base.html.md#equate.base.ScoreMatrix.dense_cost) (absent cells worst-cased), so a sparse
(blocked) cell never out-ranks a real candidate; hole-assignments are then dropped via
[`candidate_mask()`](_autosummary/equate.base.html.md#equate.base.ScoreMatrix.candidate_mask).


# _autosummary/equate.matching.embedding_align.html.md

# equate.matching.embedding_align

Embedding-based network alignment: embed both graphs’ nodes, then match the embeddings.

Two quadratic matchers (doc `12` §4) that scale past IsoRank-style propagation by
reasoning over node *embeddings* instead of the `n1 x n2` product graph, both in-house
numpy (no extra):

- `'regal'` — REGAL / xNetMF (Heimann et al., CIKM 2018): each node is described by the
  degree distribution of its k-hop neighbourhood (plus its label), the two graphs are
  embedded *jointly* through a Nyström factorization of that similarity, and nodes are
  matched by embedding similarity. Needs no correspondence to start from.
- `'cone'` — CONE-Align (Chen et al., CIKM 2020): each graph gets its own proximity
  embedding (NetMF), and the two embedding spaces are aligned by alternating an
  orthogonal Procrustes rotation with an entropic optimal-transport correspondence,
  starting from REGAL’s structural similarity (or `node_affinity`).

Both return a [`Matching`](_autosummary/equate.base.html.md#equate.base.Matching) through the same flat `extract` step as
IsoRank, with the node-pair scores in `.plan`. Use them as `equate.align(G1, G2,
how='regal')` or `how='cone'`.

### Functions

| [`regal`](_autosummary/equate.matching.embedding_align.html.md#equate.matching.embedding_align.regal)(G1, G2, \*[, node_affinity, seeds, ...])   | Align two graphs with REGAL (xNetMF embeddings) -> a [`Matching`](_autosummary/equate.base.html.md#equate.base.Matching).   |
|---------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------|
| [`regal_scores`](_autosummary/equate.matching.embedding_align.html.md#equate.matching.embedding_align.regal_scores)(G1, G2, \*[, node_affinity, ...])   | The REGAL node-pair score matrix `exp(-||y_u - y_v||)` (`n1 x n2`).                                                                    |
| [`cone`](_autosummary/equate.matching.embedding_align.html.md#equate.matching.embedding_align.cone)(G1, G2, \*[, node_affinity, seeds, ...])    | Align two graphs with CONE-Align -> a [`Matching`](_autosummary/equate.base.html.md#equate.base.Matching) of node pairs.    |
| [`cone_scores`](_autosummary/equate.matching.embedding_align.html.md#equate.matching.embedding_align.cone_scores)(G1, G2, \*[, node_affinity, ...])    | The CONE-Align correspondence plan (`n1 x n2`, sums to 1).                                                                             |
| [`sinkhorn_plan`](_autosummary/equate.matching.embedding_align.html.md#equate.matching.embedding_align.sinkhorn_plan)(cost, \*[, reg, max_iter, tol])    | Entropic optimal-transport plan between uniform marginals (log-domain Sinkhorn).                                                       |

### equate.matching.embedding_align.cone(G1, G2, `*`, node_affinity=None, seeds=None, extract='optimal', label=None, \*\*config)

Align two graphs with CONE-Align -> a [`Matching`](_autosummary/equate.base.html.md#equate.base.Matching) of node pairs.

`**config` goes to [`cone_scores()`](_autosummary/equate.matching.embedding_align.html.md#equate.matching.embedding_align.cone_scores); `.plan` holds the final transport plan.

### equate.matching.embedding_align.cone_scores(G1, G2, `*`, node_affinity=None, seeds=None, dim=64, window=10, n_iter=30, reg=0.05, label=None)

The CONE-Align correspondence plan (`n1 x n2`, sums to 1).

Embeds each graph on its own (NetMF, `dim` dimensions, `window` hops), then
alternates `n_iter` times: a rotation `Q` aligning the spaces (orthogonal
Procrustes on the current correspondence) and a correspondence `P` (entropic OT,
`reg`, on the distances after rotation). It starts from `node_affinity` when given,
else from REGAL’s structural similarity. Seed rows/columns are pinned in every step.
The plan’s marginals are accurate to about `1e-4` (relative): enough to rank and
extract; [`sinkhorn_plan()`](_autosummary/equate.matching.embedding_align.html.md#equate.matching.embedding_align.sinkhorn_plan) is the place for a precise plan.

### equate.matching.embedding_align.regal(G1, G2, `*`, node_affinity=None, seeds=None, extract='optimal', label=None, \*\*config)

Align two graphs with REGAL (xNetMF embeddings) -> a [`Matching`](_autosummary/equate.base.html.md#equate.base.Matching).

`**config` goes to [`regal_scores()`](_autosummary/equate.matching.embedding_align.html.md#equate.matching.embedding_align.regal_scores); `seeds` are kept as given.

```pycon
>>> G1 = {'a': ['b'], 'b': ['a', 'c', 'd'], 'c': ['b'], 'd': ['b', 'e'], 'e': ['d']}
>>> G2 = {1: [2, 4], 2: [1], 3: [4], 4: [1, 3, 5], 5: [4]}  # the same graph, renamed
>>> dict(regal(G1, G2).labeled_pairs())['b']
4
```

### equate.matching.embedding_align.regal_scores(G1, G2, `*`, node_affinity=None, max_hops=2, discount=0.1, gamma_struct=1.0, gamma_attr=1.0, dim=None, seed=0, label=None)

The REGAL node-pair score matrix `exp(-||y_u - y_v||)` (`n1 x n2`).

Embeddings come from xNetMF over both graphs at once (so they share a space with no
correspondence given): structural identity = degree histograms of the `max_hops`
neighbourhood, plus a label mismatch term (`label=`). `dim` sets the number of
landmarks (default `10 log2 n`); `seed` picks them reproducibly. A
`node_affinity` prior multiplies the scores.

### equate.matching.embedding_align.sinkhorn_plan(cost, `*`, reg=0.05, max_iter=1000, tol=1e-06)

Entropic optimal-transport plan between uniform marginals (log-domain Sinkhorn).

Pure numpy (no POT): the plan `P` minimizes `<P, cost> - reg * H(P)` with rows
summing to `1/n` and columns to `1/m`. `reg` is relative to the cost’s spread,
so the same value works at any cost scale. Warns if `max_iter` runs out first.

```pycon
>>> P = sinkhorn_plan(np.array([[0.0, 1.0], [1.0, 0.0]]), reg=0.01)
>>> P.round(3).tolist()
[[0.5, 0.0], [0.0, 0.5]]
```


# _autosummary/equate.matching.quadratic.html.md

# equate.matching.quadratic

Quadratic matchers: align the *nodes* of two graphs (network alignment).

The second matcher arity (decision register D8, doc `12` §4). A flat matcher picks
pairs from a fixed score matrix; here how well `u` matches `v` *depends on how their
neighbors are matched* — a quadratic assignment problem — so the scores and the
correspondence are produced together, from the two graphs. Each quadratic matcher builds a
node-pair score matrix and hands it to a **flat** matcher (`extract=`, default the
optimal LAP) for the final 1:1 correspondence.

- `'isorank'` (core) — IsoRank (Singh, Xu & Berger 2008): “two nodes match if their
  neighbors match”, the stationary point of a random walk on the product graph, blended
  with an optional prior `node_affinity`.
- `'final'` (core) — FINAL (Zhang & Tong 2016): IsoRank’s propagation gated by node
  attribute agreement (`label=` / `attribute_similarity=`).
- `'regal'`, `'cone'` (core, [`equate.matching.embedding_align`](_autosummary/equate.matching.embedding_align.html.md#module-equate.matching.embedding_align)) — embedding
  aligners: REGAL/xNetMF (joint structural embeddings) and CONE-Align (per-graph NetMF
  embeddings aligned by Procrustes + optimal transport).
- `'gw'` (`equate[ot]`) — Gromov-Wasserstein optimal transport on shortest-path
  distances (fused with `node_affinity` when given); `.plan` is the transport plan.
- `'rrwm'` (`equate[graph-matching]`) — pygmtools’ reweighted random walk solver on
  the full quadratic affinity (edge-weight agreement + `node_affinity`).

PLANETALIGN is not wrapped: it has no PyPI distribution, and the in-house aligners above
cover its core methods (a git-sourced backend can register here later as another entry).

Use [`align()`](_autosummary/equate.matching.quadratic.html.md#equate.matching.quadratic.align) (also `equate.align`), or pick a strategy from the
[`quadratic_matchers`](_autosummary/equate.matching.quadratic.html.md#equate.matching.quadratic.quadratic_matchers) registry. `seeds` are known node correspondences
(anchors): they are kept as given and steer the rest.

### Module Attributes

| [`DFLT_ISORANK_ALPHA`](_autosummary/equate.matching.quadratic.html.md#equate.matching.quadratic.DFLT_ISORANK_ALPHA)   | weight of the topology term vs the `node_affinity` prior (1 = topology only).   |
|-----------------------------------------------------------------------|---------------------------------------------------------------------------------|
| [`DFLT_EDGE_SIGMA`](_autosummary/equate.matching.quadratic.html.md#equate.matching.quadratic.DFLT_EDGE_SIGMA)      | bandwidth of the Gaussian edge-weight agreement used by `'rrwm'`.               |
| [`quadratic_matchers`](_autosummary/equate.matching.quadratic.html.md#equate.matching.quadratic.quadratic_matchers)   | the quadratic-matcher strategy registry (name -> lazy factory)                  |

### Functions

| [`resolve_quadratic_matcher`](_autosummary/equate.matching.quadratic.html.md#equate.matching.quadratic.resolve_quadratic_matcher)([spec])                | A registered name (built with `**config`) or a callable `(G1, G2, **kw) -> Matching`.                                            |
|---------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------|
| [`align`](_autosummary/equate.matching.quadratic.html.md#equate.matching.quadratic.align)(G1, G2, \*[, how, node_affinity, seeds])   | Align the nodes of two graphs -> a [`Matching`](_autosummary/equate.base.html.md#equate.base.Matching) of node pairs. |
| [`isorank`](_autosummary/equate.matching.quadratic.html.md#equate.matching.quadratic.isorank)(G1, G2, \*[, node_affinity, seeds, ...]) | Align two graphs with IsoRank -> a [`Matching`](_autosummary/equate.base.html.md#equate.base.Matching) of node pairs. |
| [`isorank_scores`](_autosummary/equate.matching.quadratic.html.md#equate.matching.quadratic.isorank_scores)(G1, G2, \*[, node_affinity, ...]) | The IsoRank node-pair score matrix `R` (`n1 x n2`, sums to 1).                                                                   |
| [`rrwm`](_autosummary/equate.matching.quadratic.html.md#equate.matching.quadratic.rrwm)(G1, G2, \*[, node_affinity, seeds, ...])    | Align two graphs with pygmtools' RRWM — requires `equate[graph-matching]`.                                                       |
| [`final`](_autosummary/equate.matching.quadratic.html.md#equate.matching.quadratic.final)(G1, G2, \*[, node_affinity, seeds, ...])   | Align two graphs with FINAL -> a [`Matching`](_autosummary/equate.base.html.md#equate.base.Matching) of node pairs.   |
| [`final_scores`](_autosummary/equate.matching.quadratic.html.md#equate.matching.quadratic.final_scores)(G1, G2, \*[, node_affinity, ...])   | The FINAL node-pair score matrix (Zhang & Tong, KDD 2016; the FINAL-N variant).                                                  |
| [`gw`](_autosummary/equate.matching.quadratic.html.md#equate.matching.quadratic.gw)(G1, G2, \*[, node_affinity, seeds, ...])      | Align two graphs by Gromov-Wasserstein optimal transport — `equate[ot]` (POT).                                                   |

### equate.matching.quadratic.DFLT_EDGE_SIGMA *= 1.0*

bandwidth of the Gaussian edge-weight agreement used by `'rrwm'`.

### equate.matching.quadratic.DFLT_ISORANK_ALPHA *= 0.8*

weight of the topology term vs the `node_affinity` prior (1 = topology only).

### equate.matching.quadratic.align(G1, G2, `*`, how='isorank', node_affinity=None, seeds=None, \*\*config)

Align the nodes of two graphs -> a [`Matching`](_autosummary/equate.base.html.md#equate.base.Matching) of node pairs.

`how` picks the quadratic matcher (`'isorank'` core, `'rrwm'` via
`equate[graph-matching]`, or a callable); `node_affinity` is an optional prior
(an `(n1, n2)` array or a `(u, v) -> float` callable, non-negative) and usually
what makes topology-only alignment work (see [`isorank_scores()`](_autosummary/equate.matching.quadratic.html.md#equate.matching.quadratic.isorank_scores)); `seeds` are
known `(G1 node, G2 node)` anchors. Other keywords configure the matcher (e.g.
`extract='greedy'`, `alpha=0.9`). Graphs may be networkx graphs, `{node:
neighbors}` mappings or adjacency matrices.

```pycon
>>> star = {'hub': ['x', 'y', 'z'], 'x': ['hub'], 'y': ['hub'], 'z': ['hub']}
>>> other = {0: [3], 1: [3], 2: [3], 3: [0, 1, 2]}
>>> dict(align(star, other).labeled_pairs())['hub']
3
```

### equate.matching.quadratic.final(G1, G2, `*`, node_affinity=None, seeds=None, extract='optimal', label=None, \*\*config)

Align two graphs with FINAL -> a [`Matching`](_autosummary/equate.base.html.md#equate.base.Matching) of node pairs.

Like [`isorank()`](_autosummary/equate.matching.quadratic.html.md#equate.matching.quadratic.isorank), with node attributes (`label=` or `attribute_similarity=`)
gating the propagation; `**config` goes to [`final_scores()`](_autosummary/equate.matching.quadratic.html.md#equate.matching.quadratic.final_scores).

```pycon
>>> G1 = {'a': ['b'], 'b': ['a', 'c'], 'c': ['b']}
>>> G2 = {1: [2], 2: [1, 3], 3: [2]}
>>> kinds = {'a': 'x', 'b': 'y', 'c': 'z', 1: 'z', 2: 'y', 3: 'x'}
>>> dict(final(G1, G2, label=kinds.get).labeled_pairs())
{'a': 3, 'b': 2, 'c': 1}
```

### equate.matching.quadratic.final_scores(G1, G2, `*`, node_affinity=None, seeds=None, attribute_similarity=None, alpha=0.8, max_iter=100, tol=1e-09, label=None)

The FINAL node-pair score matrix (Zhang & Tong, KDD 2016; the FINAL-N variant).

IsoRank’s “two nodes match if their neighbors match”, with every step of the walk on
the product graph filtered by **node-attribute agreement** `N` (from `label=`, or
`attribute_similarity`) and symmetrically degree-normalized:
`X <- alpha * N * D^-1/2 (A1 (N * D^-1/2 * X) A2^T) + (1 - alpha) * H`, `H` the
normalized prior (`node_affinity`, seeds pinned as in IsoRank). Without attributes
(`N` all ones) it reduces to IsoRank-style propagation. Returned as a
`ScoreMatrix` (`sense='maximize'`).

### equate.matching.quadratic.gw(G1, G2, `*`, node_affinity=None, seeds=None, extract='optimal', label=None, alpha=0.5, \*\*gw_params)

Align two graphs by Gromov-Wasserstein optimal transport — `equate[ot]` (POT).

GW finds the coupling of the two node sets that best preserves *distances*: nodes
far apart in `G1` should map to nodes far apart in `G2` (shortest-path lengths,
scaled to `[0, 1]`). With a `node_affinity` (or `seeds`) it is *fused* GW: a
node-feature cost `1 - affinity/max` weighted `1 - alpha` against the structure
(`alpha`). `.plan` holds the transport plan, the soft correspondence; `extract`
hardens it. `**gw_params` go to POT (`max_iter`, `tol_rel`, …); options that
change POT’s return type (`log`) are refused.

### equate.matching.quadratic.isorank(G1, G2, `*`, node_affinity=None, seeds=None, extract='optimal', label=None, \*\*config)

Align two graphs with IsoRank -> a [`Matching`](_autosummary/equate.base.html.md#equate.base.Matching) of node pairs.

`matching.labeled_pairs()` yields `(G1 node, G2 node)`; `.plan` holds the full
IsoRank score matrix. `extract` is the flat matcher that turns it into a 1:1
correspondence (any name or callable [`equate.matching.resolve_matcher()`](_autosummary/equate.matching.html.md#equate.matching.resolve_matcher) takes);
`**config` goes to [`isorank_scores()`](_autosummary/equate.matching.quadratic.html.md#equate.matching.quadratic.isorank_scores) (`alpha`, `max_iter`, `tol`).

```pycon
>>> G1 = {'a': ['b'], 'b': ['a', 'c', 'd'], 'c': ['b'], 'd': ['b', 'e'], 'e': ['d']}
>>> G2 = {1: [2, 4], 2: [1], 3: [4], 4: [1, 3, 5], 5: [4]}  # the same graph, renamed
>>> dict(isorank(G1, G2).labeled_pairs())['b'], dict(isorank(G1, G2).labeled_pairs())['d']
(4, 1)
```

### equate.matching.quadratic.isorank_scores(G1, G2, `*`, node_affinity=None, seeds=None, alpha=0.8, max_iter=100, tol=1e-09, label=None)

The IsoRank node-pair score matrix `R` (`n1 x n2`, sums to 1).

Iterates `R <- alpha * W1 R W2^T + (1 - alpha) * E` to its fixed point, where
`W` is each graph’s column-stochastic walk matrix and `E` the normalized prior
(`node_affinity`; uniform when `None`). `seeds` pin their rows/columns of the
prior to the given partner (at the prior’s own top value), so their anchoring
propagates to the neighbors. A directed graph walks *against* its edges (the column
normalization uses in-degrees). Warns when `max_iter` runs out before `tol`.
Returned as a `ScoreMatrix` (`sense='maximize'`) labeled with the two node lists.

The prior does real work: from topology alone (`node_affinity=None`) the scores
tend to the product of node degrees, which cannot tell equal-degree nodes apart. Pass
a node similarity (attributes, names, degrees) for anything but degree-distinct graphs.

### equate.matching.quadratic.quadratic_matchers *= <equate.registry.Registry object>*

the quadratic-matcher strategy registry (name -> lazy factory)

### equate.matching.quadratic.resolve_quadratic_matcher(spec='isorank', \*\*config)

A registered name (built with `**config`) or a callable `(G1, G2, **kw) -> Matching`.

### equate.matching.quadratic.rrwm(G1, G2, `*`, node_affinity=None, seeds=None, extract='optimal', label=None, sigma=1.0, \*\*rrwm_params)

Align two graphs with pygmtools’ RRWM — requires `equate[graph-matching]`.

Builds the quadratic affinity `K` from Gaussian edge-weight agreement (bandwidth
`sigma`) with `node_affinity` on its diagonal, solves it with `pygmtools.rrwm`
(`**rrwm_params` forwarded), and extracts a 1:1 correspondence with the flat
`extract` matcher. Seeds *condition* the solve: every assignment contradicting one
(its node paired elsewhere) is removed from `K` and the seed pair gets the top
affinity, so the rest is aligned around it; seeds are then kept as given. Graphs with
no edges and no prior fall back to a uniform node affinity. Uses the numpy backend
and never changes pygmtools’ global backend.


# _autosummary/equate.matching.soft.html.md

# equate.matching.soft

Soft / optimal-transport matching (stage ③): a fractional transport plan rather than a
hard assignment — the home for graded, partial, unequal-mass and cross-modal matching.
Requires `equate[ot]`. Its structured siblings return plans too (decision register D8):
Gromov-Wasserstein couples two *graphs* (`equate.align(G1, G2, how='gw')`, `.plan`),
and soft-DTW couples the *elements* of two sequences
(`equate.compare.sequence.soft_dtw_alignment`).

### Functions

| [`soft_match`](_autosummary/equate.matching.soft.html.md#equate.matching.soft.soft_match)(scores, \*[, sense, reg, a, b])   | Entropic optimal-transport (Sinkhorn) plan over the cost derived from `scores`.   |
|-----------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------|
| [`harden`](_autosummary/equate.matching.soft.html.md#equate.matching.soft.harden)(plan)                                 | Recover a hard 1:1 assignment from a transport `plan` (LAP maximizing mass).      |

### equate.matching.soft.harden(plan)

Recover a hard 1:1 assignment from a transport `plan` (LAP maximizing mass).

### equate.matching.soft.soft_match(scores, `*`, sense=None, reg=0.1, a=None, b=None)

Entropic optimal-transport (Sinkhorn) plan over the cost derived from `scores`.

Accepts a [`ScoreMatrix`](_autosummary/equate.base.html.md#equate.base.ScoreMatrix) (native) or a raw array with `sense=`.
Returns a dense transport-plan matrix whose rows/cols sum to the marginals `a`/`b`
(uniform by default). Requires `equate[ot]` (POT). `reg` (entropic regularization)
must be > 0 (`reg=0` divides by zero inside Sinkhorn).


# _autosummary/equate.registry.html.md

# equate.registry

A tiny name-keyed strategy registry with lazy factories (open-closed dispatch).

Each pipeline stage (featurize, compare, block, match, cluster) owns a `Registry`
mapping a string `name` to a lazy factory that builds the strategy on demand, so a
heavy optional import fires only when that strategy is actually used. Users select a
strategy by name (`featurize='tfidf'`) or pass a callable directly — [`Registry.resolve()`](_autosummary/equate.registry.html.md#equate.registry.Registry.resolve)
accepts both, and users can register their own strategies without subclassing.

### Classes

| [`Registry`](_autosummary/equate.registry.html.md#equate.registry.Registry)(kind)   | A `name -> lazy factory` registry for one pipeline stage's strategies.   |
|-------------------------------------------------------------------|--------------------------------------------------------------------------|

### Exceptions

| [`UnknownStrategyError`](_autosummary/equate.registry.html.md#equate.registry.UnknownStrategyError)   | No strategy is registered under that name (a `KeyError`, for back-compat).   |
|-------------------------------------------------------------------------|------------------------------------------------------------------------------|

### *class* equate.registry.Registry(kind)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

A `name -> lazy factory` registry for one pipeline stage’s strategies.

```pycon
>>> reg = Registry('demo')
>>> @reg.register('double')
... def _double_factory():
...     return lambda x: x * 2
>>> reg.names()
['double']
>>> reg.create('double')(21)          # look up + build + call
42
>>> reg.resolve(str.upper)('hi')       # a callable passes through unchanged
'HI'
>>> 'double' in reg
True
```

#### create(name, \*args, \*\*kwargs)

Build the strategy registered under `name` (calls its lazy factory).

#### factory(name)

Return the (uncalled) factory registered under `name`.

* **Return type:**
  [`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)

#### meta(name)

Return the declared metadata for `name` (`None` if none was declared).

Raises `KeyError` for an unknown name, consistent with [`factory()`](_autosummary/equate.registry.html.md#equate.registry.Registry.factory) — so
an unknown name is never silently conflated with a known name that has no meta.

* **Return type:**
  [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)

#### names()

Sorted list of registered strategy names.

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)

#### register(name, factory=None, `*`, meta=None)

Register `factory` under `name`. Usable as a decorator or directly.

The factory is called lazily (by [`create()`](_autosummary/equate.registry.html.md#equate.registry.Registry.create)/[`resolve()`](_autosummary/equate.registry.html.md#equate.registry.Registry.resolve)), so any heavy
import inside it fires only on use. `meta` is optional declared metadata
(e.g. a `FeaturizerMeta`/`ComparatorMeta`).

#### resolve(spec, \*args, \*\*kwargs)

Resolve `spec` to a strategy.

A callable `spec` passes through unchanged; a `str` is looked up and its
factory is called with `(*args, **kwargs)`.

### *exception* equate.registry.UnknownStrategyError

Bases: [`KeyError`](https://docs.python.org/3/builtins/exceptions.html#KeyError)

No strategy is registered under that name (a `KeyError`, for back-compat).

Its own type lets a surface tell a caller’s unknown name (an HTTP 422) from a
`KeyError` raised by a bug.


# _autosummary/equate.service.html.md

# equate.service

The service layer: equate’s matching core as JSON-in/JSON-out operations.

This module is the **surface-free** half of the HTTP service (doc 10 §5, decision D10).
Every operation is a plain method taking JSON-able arguments and returning a dataclass of
JSON-able fields, so any surface can project it: [`mk_app()`](_autosummary/equate.service.html.md#equate.service.mk_app) mounts it as an HTTP API
with `qh` (`pip install 'equate[service]'`), and the review UI in `ui/` consumes the
same payloads through Zod schemas generated from [`json_schemas()`](_autosummary/equate.service.html.md#equate.service.json_schemas).

Two kinds of operation:

- **stateless** — [`MatchService.match()`](_autosummary/equate.service.html.md#equate.service.MatchService.match): two collections in, scored pairs out (the
  batch core, cached by content);
- **session-scoped** — the interactive loop of doc 08. [`MatchService.open_session()`](_autosummary/equate.service.html.md#equate.service.MatchService.open_session)
  scores the two collections *once* and keeps a [`CandidateStore`](_autosummary/equate.interactive.html.md#equate.interactive.CandidateStore)
  of top-k candidates; [`candidates()`](_autosummary/equate.service.html.md#equate.service.MatchService.candidates) reads (or refreshes) one item’s
  top-k; [`edit()`](_autosummary/equate.service.html.md#equate.service.MatchService.edit) applies confirm / reject / reassign edits and returns
  the locally re-optimized assignment (one constrained LAP over the cached scores, never a
  re-score); [`label()`](_autosummary/equate.service.html.md#equate.service.MatchService.label) is the active-learning `Oracle` endpoint: it
  records a human/LLM/crowd label and returns the next most-informative query.

Every response carries an [`Accounting`](_autosummary/equate.service.html.md#equate.service.Accounting) of the time and item counts each tier
(`score`, `match`, `reoptimize`, …) cost, so a caller can budget expensive
cascades (doc 06). Sessions live in any `MutableMapping` (`sessions=`), so a
persistent `dol` store replaces the in-memory dict without touching this code.

```pycon
>>> svc = MatchService()
>>> result = svc.match(['apple pie', 'banana split'], ['banana splitt', 'aple pie'])
>>> [(p.left, p.right) for p in result.pairs]
[('apple pie', 'aple pie'), ('banana split', 'banana splitt')]
```

### Functions

| [`explain_pair`](_autosummary/equate.service.html.md#equate.service.explain_pair)(left, right, score, \*[, ...])   | A structured [`Explanation`](_autosummary/equate.base.html.md#equate.base.Explanation) of a pair: a per-field diff.   |
|------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------|
| [`record_text`](_autosummary/equate.service.html.md#equate.service.record_text)(obj)                              | Text of `obj`: a mapping's non-empty values joined by spaces, else `str(obj)`.                                                   |
| [`to_jsonable`](_autosummary/equate.service.html.md#equate.service.to_jsonable)(obj)                              | Convert a boundary dataclass (or nested containers of them) to plain JSON data.                                                  |
| [`json_schemas`](_autosummary/equate.service.html.md#equate.service.json_schemas)()                                | JSON Schemas of the boundary types, keyed by type name.                                                                          |
| [`mk_app`](_autosummary/equate.service.html.md#equate.service.mk_app)([service, cors_origins, ui_dir, ...])  | Mount a [`MatchService`](_autosummary/equate.service.html.md#equate.service.MatchService) as an HTTP API (FastAPI, built with `qh`).                 |
| [`serve`](_autosummary/equate.service.html.md#equate.service.serve)(\*[, host, port, service, ui_dir])      | Run the HTTP service with uvicorn (`python -m equate.service serve`).                                                            |

### Classes

| [`MatchService`](_autosummary/equate.service.html.md#equate.service.MatchService)(\*[, sessions, cache, mk_id, ...])   | equate's matching core as stateless + session-scoped JSON-able operations.      |
|----------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------|
| [`SessionData`](_autosummary/equate.service.html.md#equate.service.SessionData)(A, B, scores)                         | The immutable part of a session: both collections and their score matrix.       |
| [`Accounting`](_autosummary/equate.service.html.md#equate.service.Accounting)([tiers])                               | Per-tier cost/latency ledger.                                                   |
| [`TierCost`](_autosummary/equate.service.html.md#equate.service.TierCost)([calls, seconds, items])                 | What one tier (`score`, `match`, `reoptimize`, ...) has cost so far.            |
| [`Edit`](_autosummary/equate.service.html.md#equate.service.Edit)(action, item, candidate[, source])           | One user edit of the assignment.                                                |
| [`Label`](_autosummary/equate.service.html.md#equate.service.Label)(item, candidate, is_match[, source])        | An oracle's verdict on one `item -> candidate` pair (active learning).          |
| [`FieldDiff`](_autosummary/equate.service.html.md#equate.service.FieldDiff)(field, left, right, similarity)         | One field of a side-by-side comparison: both values and their similarity.       |
| [`CandidateView`](_autosummary/equate.service.html.md#equate.service.CandidateView)(candidate, right, score[, ...])     | A scored candidate for an item, with the right-hand object and an explanation.  |
| [`PairView`](_autosummary/equate.service.html.md#equate.service.PairView)(item, candidate, left, right, score)     | A matched pair: indices, both objects, the score, and whether a user fixed it.  |
| [`ReviewItem`](_autosummary/equate.service.html.md#equate.service.ReviewItem)(item, left, assigned, status, ...)     | One row of the review queue: an item, its current match and its alternatives.   |
| [`Query`](_autosummary/equate.service.html.md#equate.service.Query)(item, left, candidate, margin)              | An active-learning query: the pair an oracle should label next.                 |
| [`MatchResult`](_autosummary/equate.service.html.md#equate.service.MatchResult)(pairs[, groups, accounting, cached])  | Stateless match output: `pairs` (or `groups` for `how='cluster'`).              |
| [`SessionView`](_autosummary/equate.service.html.md#equate.service.SessionView)(session_id, n_left, n_right, ...)     | A session's state: its current assignment and the review queue to work through. |
| [`EditResult`](_autosummary/equate.service.html.md#equate.service.EditResult)(session_id, assignment, changed, ...)  | The result of an edit: the re-optimized assignment and what it changed.         |
| [`LabelResult`](_autosummary/equate.service.html.md#equate.service.LabelResult)(label, result, next[, applied])       | The result of a label: what was recorded, the edit result, and the next query.  |
| [`Session`](_autosummary/equate.service.html.md#equate.service.Session)(session_id, store, k, assignment[, ...])  | Server-side session state.                                                      |

### Exceptions

| [`SessionNotFound`](_autosummary/equate.service.html.md#equate.service.SessionNotFound)   | No session with that id (an HTTP 404).                                                            |
|--------------------------------------------------------------------|---------------------------------------------------------------------------------------------------|
| [`SessionConflict`](_autosummary/equate.service.html.md#equate.service.SessionConflict)   | The session changed in the store since it was read (an HTTP 409): another process saved it first. |

### *class* equate.service.Accounting(tiers=dict())

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Per-tier cost/latency ledger. `tiers` maps a tier name to its [`TierCost`](_autosummary/equate.service.html.md#equate.service.TierCost).

Plain data (it is part of a session, which must pickle into any store); an external
budget or metrics sink attaches through the `hook` argument of [`record()`](_autosummary/equate.service.html.md#equate.service.Accounting.record).

#### merge(other)

Add `other`’s tiers into this ledger (a committed operation’s costs).

#### record(tier, seconds, items=0, `*`, hook=None)

Add one call of `tier` that took `seconds` over `items` items, and tell
`hook(tier, seconds, items)` if one is given.

#### snapshot()

A copy, so a response never aliases the session’s live ledger.

#### timed(tier, items=0, `*`, hook=None)

Context manager recording the wall-clock time of its body under `tier`.

### *class* equate.service.CandidateView(candidate, right, score, explanation=None)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

A scored candidate for an item, with the right-hand object and an explanation.

### *class* equate.service.Edit(action, item, candidate, source='human')

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

One user edit of the assignment.

- `confirm` — force `item -> candidate` (a confirmed match);
- `reject` — forbid `item -> candidate`;
- `reassign` — confirm a *different* candidate for `item` (its previous forced
  match, and any other item forced onto `candidate`, are released);
- `clear` — drop any constraint on `item -> candidate` (undo).

`item` indexes the left collection, `candidate` the right one; `source` says who
made the edit (`'human'`, `'llm'`, …) — provenance for a later precedence policy.

### *class* equate.service.EditResult(session_id, assignment, changed, accounting)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

The result of an edit: the re-optimized assignment and what it changed.

`changed` lists the items whose match moved, so a UI re-renders only that block.

### *class* equate.service.FieldDiff(field, left, right, similarity)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

One field of a side-by-side comparison: both values and their similarity.

### *class* equate.service.Label(item, candidate, is_match, source='human')

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

An oracle’s verdict on one `item -> candidate` pair (active learning).

### *class* equate.service.LabelResult(label, result, next, applied=True)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

The result of a label: what was recorded, the edit result, and the next query.

### *class* equate.service.MatchResult(pairs, groups=None, accounting=Accounting(), cached=False)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Stateless match output: `pairs` (or `groups` for `how='cluster'`).

### *class* equate.service.MatchService(\*, sessions=None, cache='default', mk_id=<function MatchService.<lambda>>, field_compare='ratio', on_cost=None, precedence=None)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

equate’s matching core as stateless + session-scoped JSON-able operations.

Every seam is a keyword argument with a working default:

- `sessions` — where sessions live (any `MutableMapping`; default an in-memory
  dict; pass a pickle-valued `dol` store to persist them);
- `cache` — where stateless match results are cached (default a bounded LRU; pass
  `None` to disable);
- `mk_id` — session-id factory (default `uuid4().hex`);
- `field_compare` — the per-field comparator used in explanations;
- `on_cost` — `(tier, seconds, items)` hook called on every accounted tier;
- `precedence` — edit sources ranked most authoritative first (`('human',
  'llm')`): a less authoritative edit never overrides a more authoritative one
  (default `None`: the latest edit wins, whoever made it).

#### candidates(session_id, item, `*`, k=None)

Item `item`’s top-k candidates (best first), with explanations.

With `k` (larger or smaller than the session’s), the item’s top-k is
**refreshed** from the cached scores and stored — no re-scoring.

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)

#### close_session(session_id)

Forget a session. Returns whether it existed.

* **Return type:**
  [`bool`](https://docs.python.org/3/builtins/functions.html#bool)

#### edit(session_id, edits)

Apply `edits` ([`Edit`](_autosummary/equate.service.html.md#equate.service.Edit) or dicts) and re-optimize the assignment.

Atomic: if an edit is invalid or the edits leave no feasible assignment, a
`ValueError` is raised and the session is unchanged. One constrained LAP over the
cached scores — an edit is a cheap re-solve, never a re-score. Concurrent edits of
one session (in this process) are serialized, so none is lost.

* **Return type:**
  [`EditResult`](_autosummary/equate.service.html.md#equate.service.EditResult)

#### label(session_id, item, candidate, is_match, `*`, source='human')

Record an oracle label and apply it (a match confirms, a non-match rejects).

Returns the edit result and the next active-learning [`Query`](_autosummary/equate.service.html.md#equate.service.Query) — the most
uncertain item no label has decided yet (`None` when none is left).

* **Return type:**
  [`LabelResult`](_autosummary/equate.service.html.md#equate.service.LabelResult)

#### match(A, B, `*`, featurize=None, compare=None, block=None, how='assign', threshold=None, sense=None)

Match two collections (stateless). Mirrors `equate.match()`.

`how` is `'assign'` (optimal 1:1), `'greedy'`, `'stable'`, `'soft'` or
`'cluster'` (then `groups` lists the entity clusters over the pooled `A + B`
indices, `B` offset by `len(A)`). Pairs below `threshold` (above it, for a
`'minimize'` sense) are dropped. Results are cached by content.

* **Return type:**
  [`MatchResult`](_autosummary/equate.service.html.md#equate.service.MatchResult)

#### next_query(session_id)

The next pair to label: uncertainty sampling over the not-yet-decided items.

An item is decided once it is confirmed. The pair offered is the item’s current
match when it has one, else its best candidate that is neither rejected for it nor
confirmed for another item — so labelling never steals a confirmed match back and
forth. An item with no such candidate left is skipped.

* **Return type:**
  [`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Query`](_autosummary/equate.service.html.md#equate.service.Query)]

#### open_session(A, B, `*`, k=5, featurize=None, compare=None, block=None, sense=None, floor=None)

Score `A` against `B` once and open an interactive review session.

The session keeps each item’s top-`k` candidates and the optimal 1:1
assignment; every later edit re-solves from these cached scores.

`floor` is the lowest acceptable score (the highest acceptable distance for a
`'minimize'` sense). Pairs past it are not candidates at all: never proposed,
never offered for review, and a reject never pushes an item onto one — the item is
left unmatched. Like blocking (D11), the assignment is then *lexicographic*: as
many acceptable pairs as possible, then the best total score — so a floor can
change the opening assignment, not just trim it. That is unlike
[`match()`](_autosummary/equate.service.html.md#equate.service.MatchService.match)’s `threshold`, which solves first and then drops weak pairs.

* **Return type:**
  [`SessionView`](_autosummary/equate.service.html.md#equate.service.SessionView)

#### review(session_id, `*`, n=None, include_confirmed=True)

The review queue: items ordered most-uncertain first (smallest margin).

Confirmed items come last (a human already decided them); `include_confirmed=
False` drops them. Each [`ReviewItem`](_autosummary/equate.service.html.md#equate.service.ReviewItem) carries its top-k candidates with
field-diff explanations — everything a review row needs.

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)

#### view(session_id, `*`, n=None)

The current state of a session (`n` caps the review queue length).

* **Return type:**
  [`SessionView`](_autosummary/equate.service.html.md#equate.service.SessionView)

### *class* equate.service.PairView(item, candidate, left, right, score, status='proposed')

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

A matched pair: indices, both objects, the score, and whether a user fixed it.

### *class* equate.service.Query(item, left, candidate, margin)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

An active-learning query: the pair an oracle should label next.

### *class* equate.service.ReviewItem(item, left, assigned, status, margin, candidates)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

One row of the review queue: an item, its current match and its alternatives.

`margin` is the top-1/top-2 score gap (`None` when there is no rival) — small
means ambiguous, which is why the queue puts it first.

### *class* equate.service.Session(session_id, store, k, assignment, edits=list(), labels=list(), accounting=Accounting(), floor=None, version=0)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Server-side session state. Not a boundary type: [`SessionView`](_autosummary/equate.service.html.md#equate.service.SessionView) is its view.

The mutable part only — the edit log, labels, assignment and candidates — saved after
every change; `A`, `B` and `scores` read through the attached
[`SessionData`](_autosummary/equate.service.html.md#equate.service.SessionData). Everything is plain data, so both pickle into any `dol` store
passed as `MatchService(sessions=...)`. `version` counts saves: a save that finds
a newer version in the store raises [`SessionConflict`](_autosummary/equate.service.html.md#equate.service.SessionConflict) instead of overwriting a
change made by another process.

### *exception* equate.service.SessionConflict

Bases: [`RuntimeError`](https://docs.python.org/3/builtins/exceptions.html#RuntimeError)

The session changed in the store since it was read (an HTTP 409): another process
saved it first. Re-read the session and retry the edit.

### *class* equate.service.SessionData(A, B, scores)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

The immutable part of a session: both collections and their score matrix.

Written once, when the session opens; every later save writes only the small
[`Session`](_autosummary/equate.service.html.md#equate.service.Session) state — not the `n × m` scores (equate#23).

### *exception* equate.service.SessionNotFound

Bases: [`KeyError`](https://docs.python.org/3/builtins/exceptions.html#KeyError)

No session with that id (an HTTP 404).

### *class* equate.service.SessionView(session_id, n_left, n_right, sense, k, assignment, review, edits, labels, accounting, floor=None)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

A session’s state: its current assignment and the review queue to work through.

### *class* equate.service.TierCost(calls=0, seconds=0.0, items=0)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

What one tier (`score`, `match`, `reoptimize`, …) has cost so far.

### equate.service.explain_pair(left, right, score, `*`, field_compare='ratio')

A structured [`Explanation`](_autosummary/equate.base.html.md#equate.base.Explanation) of a pair: a per-field diff.

Records (mappings) are compared field by field over the union of their keys; any other
object is one field named `value`. A side that is absent, `None` or `''` has no
similarity (`None`): missing is not the same as different. `details['fields']` is a list of
[`FieldDiff`](_autosummary/equate.service.html.md#equate.service.FieldDiff) dicts — the payload a UI renders as a side-by-side diff.

```pycon
>>> e = explain_pair({'name': 'Jon'}, {'name': 'Jon', 'city': 'Paris'}, 0.8)
>>> [(f['field'], f['similarity']) for f in e.details['fields']]
[('name', 1.0), ('city', None)]
```

### equate.service.json_schemas()

JSON Schemas of the boundary types, keyed by type name.

Generated from the dataclasses with `pydantic` (part of `equate[service]`). The UI
keeps a snapshot of the *field names* (`ui/src/schema/fields.json`) and a test on
each side fails when the Python types and the Zod schemas drift apart.

### equate.service.mk_app(service=None, `*`, cors_origins=('http://localhost:5173', 'http://127.0.0.1:5173'), ui_dir=None, api_prefix='/api')

Mount a [`MatchService`](_autosummary/equate.service.html.md#equate.service.MatchService) as an HTTP API (FastAPI, built with `qh`).

Routes (JSON in, JSON out):

```default
POST   /match                                       stateless match
POST   /sessions                                    open a review session
GET    /sessions/{session_id}                       session state + review queue
DELETE /sessions/{session_id}                       close it
GET    /sessions/{session_id}/candidates/{item}     an item's top-k
POST   /sessions/{session_id}/candidates/{item}     refresh it with {"k": ...}
POST   /sessions/{session_id}/edits                 {"edits": [...]} -> re-optimized
POST   /sessions/{session_id}/label                 oracle label -> next query
GET    /sessions/{session_id}/next                  the next query to label
```

An unknown session is a 404, a session another process changed first a 409, an
invalid edit or unknown strategy a 422. Handlers run in a worker thread, so a long
scoring call does not block other requests. The default in-memory session store is
per process: with several server processes (`uvicorn --workers N`) pass a shared
store, `MatchService(sessions=<dol store>)`, or a request can reach a process that
does not hold its session. `cors_origins`
lets the review UI’s dev server (vite, port 5173) call it; pass `()` to disable.
Requires `pip install 'equate[service]'`.

`ui_dir` serves the review UI from the same app: a built bundle (`cd ui && npm run
build` → `ui/dist`) is mounted at `/` and the routes above move under
`api_prefix` (default `/api`, the path the UI calls — as its dev proxy does), so
one process and one origin serve both; the API’s docs are at `{api_prefix}/docs`.
The bundle has its API path baked in at build time, so a different `api_prefix`
needs a UI built with the same `VITE_EQUATE_API`.

### equate.service.record_text(obj)

Text of `obj`: a mapping’s non-empty values joined by spaces, else `str(obj)`.

```pycon
>>> record_text({'name': 'Jon Smith', 'city': 'Paris', 'zip': None})
'Jon Smith Paris'
>>> record_text(42)
'42'
```

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### equate.service.serve(`*`, host='127.0.0.1', port=8000, service=None, ui_dir=None)

Run the HTTP service with uvicorn (`python -m equate.service serve`).

With `ui_dir` (`python -m equate.service serve ui=ui/dist`) it also serves the
built review UI, at `http://host:port/`.

### equate.service.to_jsonable(obj)

Convert a boundary dataclass (or nested containers of them) to plain JSON data.

Non-finite floats become `None` (JSON has no `inf`/`nan`); tuples become lists;
numpy scalars become Python numbers.


# _autosummary/equate.sources.html.md

# equate.sources

Align several sources of the same items: one group per item, at most one record per source.

Several sources often describe the same items, each partially and each with its own kind
of error, and no shared identifier: a recording split into utterances (good timing, noisy
transcript), a printed sheet (exact text, no timing), an OCR or PDF extraction (exact
text, broken layout). [`align_sources()`](_autosummary/equate.sources.html.md#equate.sources.align_sources) decides which records of the sources are the
same item; [`equate.fusion.fuse()`](_autosummary/equate.fusion.html.md#equate.fusion.fuse) then merges each item field by field and reports
where the sources disagree.

The alignment is **progressive** (the classic multiple-sequence-alignment strategy): the
first source is the backbone, and each further source is aligned against the groups built
so far. One step is a two-collection matching problem over a *gain* matrix,
`gain[g, j] = similarity(group g, record j) - threshold` (a record’s similarity to a
group is its best similarity to any member), solved by the `order` strategy:

- `'monotone'` (default): the sources list the items in the same order, gaps allowed.
  Solved by equate’s [`needleman_wunsch_alignment()`](_autosummary/equate.compare.sequence.html.md#equate.compare.sequence.needleman_wunsch_alignment) with the
  gain as substitution score and free gaps, so a record missing from one source becomes a
  gap instead of shifting everything after it. Records left over on both sides within
  `window` positions of each other are then paired by assignment when they match, which
  is how a **local order swap** (two items read in the opposite order) is recovered rather
  than cascading; such groups are marked `reordered`.
- `'free'`: no order; an optimal assignment (equate’s `'assign'` matcher). Any other
  matcher name from `equate.matchers` (`'greedy'`, `'stable'`) works the same way.
- any callable `gain ScoreMatrix -> iterable of (g, j)`: your own strategy.

Records are compared on the fields they share (`compare`), with equate’s comparators or
any callable, so domain knowledge (a phonetic reading, a unit normaliser) is injected, not
built in. A group’s `margin` is its score minus the best score a nearby rival record
would get in its place: low (or negative) where the alignment is unsure.

```pycon
>>> sheet = [{'text': 'bonjour'}, {'text': 'merci'}, {'text': 'au revoir'}]
>>> audio = [{'text': 'bonjou', 'start': 0.0}, {'text': 'au revoar', 'start': 2.1}]
>>> al = align_sources({'sheet': sheet, 'audio': audio})
>>> [g.members for g in al]
[{'sheet': 0, 'audio': 0}, {'sheet': 1}, {'sheet': 2, 'audio': 1}]
```

### Module Attributes

| [`DFLT_ALIGN_THRESHOLD`](_autosummary/equate.sources.html.md#equate.sources.DFLT_ALIGN_THRESHOLD)   | minimum record similarity for two records to be the same item (strictly above it)   |
|-------------------------------------------------------------------------|-------------------------------------------------------------------------------------|
| [`DFLT_ORDER_WINDOW`](_autosummary/equate.sources.html.md#equate.sources.DFLT_ORDER_WINDOW)      | how far (in positions) a `'monotone'` alignment looks for swapped items and rivals  |
| [`DFLT_FIELD_COMPARATOR`](_autosummary/equate.sources.html.md#equate.sources.DFLT_FIELD_COMPARATOR)  | the comparator used for a shared string field when `compare` names no comparator    |

### Functions

| [`align_sources`](_autosummary/equate.sources.html.md#equate.sources.align_sources)(sources, \*[, compare, order, ...])   | Align N sources of records into groups, one per item, at most one record per source.   |
|------------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------|
| [`record_similarity`](_autosummary/equate.sources.html.md#equate.sources.record_similarity)([compare, combine, missing])      | Build a record comparator `(a, b) -> float` from per-field comparators.                |
| [`monotone_order`](_autosummary/equate.sources.html.md#equate.sources.monotone_order)(gain, \*[, window])                  | Order-preserving pairing of `gain`'s rows and columns, gaps free.                      |
| [`free_order`](_autosummary/equate.sources.html.md#equate.sources.free_order)(gain)                                    | Pair rows and columns of `gain` by optimal assignment, keeping positive gains.         |

### Classes

| [`SourceGroup`](_autosummary/equate.sources.html.md#equate.sources.SourceGroup)(members, records[, scores, ...])   | One item: the records the sources hold for it, at most one per source.                                     |
|-------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------|
| [`SourceAlignment`](_autosummary/equate.sources.html.md#equate.sources.SourceAlignment)(groups, sources[, order, ...]) | The result of [`align_sources()`](_autosummary/equate.sources.html.md#equate.sources.align_sources): groups in alignment order. |

### equate.sources.DFLT_ALIGN_THRESHOLD *= 0.5*

minimum record similarity for two records to be the same item (strictly above it)

### equate.sources.DFLT_FIELD_COMPARATOR *= 'ratio'*

the comparator used for a shared string field when `compare` names no comparator

### equate.sources.DFLT_ORDER_WINDOW *= 2*

how far (in positions) a `'monotone'` alignment looks for swapped items and rivals

### *class* equate.sources.SourceAlignment(groups, sources, order='monotone', threshold=0.5)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

The result of [`align_sources()`](_autosummary/equate.sources.html.md#equate.sources.align_sources): groups in alignment order.

Iterates as its [`SourceGroup`](_autosummary/equate.sources.html.md#equate.sources.SourceGroup) items; `sources` names every input source, in
order (so a consumer can tell which sources a group lacks).

#### missing(group)

The sources that have no record for `group`.

### *class* equate.sources.SourceGroup(members, records, scores=list(), score=None, margin=None, reordered=False)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

One item: the records the sources hold for it, at most one per source.

- `members`: `{source: index}` into that source’s sequence, in source order;
- `records`: `{source: record}`, the records themselves;
- `scores`: the pairwise record similarities, as `(source_a, source_b, score)`;
- `score`: their mean (`None` for a single-source group);
- `margin`: `score` minus the best a nearby rival record would score in a member’s
  place, over all members (low or negative = unsure; `None` for a single record);
- `reordered`: the group crosses another one, i.e. some source lists this item out of
  the order the others do (a local swap).

JSON-able when the records are.

#### *property* sources

The sources holding this item.

### equate.sources.align_sources(sources, `*`, compare=None, order='monotone', threshold=0.5, window=2)

Align N sources of records into groups, one per item, at most one record per source.

`sources` maps a source name to a sequence of records (dicts, or objects with
attributes). The first source is the backbone of the progressive alignment: put the
most complete one first.

- `compare`: how two records are scored (see [`record_similarity()`](_autosummary/equate.sources.html.md#equate.sources.record_similarity)): `None`
  (shared string fields, `ratio`), `{field: comparator}` with equate’s comparator
  names or any callables, or one record callable `(a, b) -> float`. Similarities,
  higher = more alike, roughly in `[0, 1]`.
- `order`: `'monotone'` (same order, gaps allowed; default), `'free'`
  (optimal assignment), any matcher name from `equate.matchers` (`'greedy'`,
  `'stable'`, …), or a callable taking the gains as a
  [`ScoreMatrix`](_autosummary/equate.base.html.md#equate.base.ScoreMatrix) (`-inf` where two records share no compared
  > field) and returning `(group, record)` pairs; pairs without a positive gain are
  > dropped.
- `threshold`: two records are aligned only if their similarity is strictly above it.
  A record joins a group through its best similarity to the group’s members, so one
  noisy member does not keep it out.
- `window`: for `'monotone'`, how many positions away a swapped item is looked for;
  for `'monotone'` also how many positions away rival records are looked for when
  computing `margin` (other orders look everywhere). `None`: everywhere; `0`: no
  swap repair.

Returns a [`SourceAlignment`](_autosummary/equate.sources.html.md#equate.sources.SourceAlignment) (iterate it for [`SourceGroup`](_autosummary/equate.sources.html.md#equate.sources.SourceGroup) items).

A group holds **at most one record per source**: segmentation is the caller’s job. When
one source merges two items into a record (an utterance covering two lines) or splits
one over two, split or merge those records before aligning, or the extra one is left
as its own group.

With two sources and the items in the same order, this is `equate.match()` on the
shared fields, keeping pairs above `threshold`.

### equate.sources.free_order(gain)

Pair rows and columns of `gain` by optimal assignment, keeping positive gains.

```pycon
>>> free_order([[-1, 1], [1, -1]])
[(0, 1), (1, 0)]
```

### equate.sources.monotone_order(gain, `*`, window=2)

Order-preserving pairing of `gain`’s rows and columns, gaps free.

A Needleman-Wunsch global alignment with `gain` as substitution score and zero gap
cost: the maximum-gain set of non-crossing pairs. Rows and columns it leaves unpaired
are then paired by assignment when they have positive gain and lie within `window`
positions of the gap they sit in (a local order swap); those pairs cross the others.
`window=0` keeps the alignment strictly monotone; `None` repairs at any distance.

```pycon
>>> monotone_order([[1, -1], [-1, 1]])
[(0, 0), (1, 1)]
>>> sorted(monotone_order([[-1, 1], [1, -1]]))  # a swap, recovered
[(0, 1), (1, 0)]
>>> monotone_order([[-1, 1], [1, -1]], window=0)
[(0, 1)]
```

### equate.sources.record_similarity(compare=None, \*, combine=<function mean>, missing=0.0)

Build a record comparator `(a, b) -> float` from per-field comparators.

`compare` is:

- `None` (default): every field both records hold as a string, scored with
  [`DFLT_FIELD_COMPARATOR`](_autosummary/equate.sources.html.md#equate.sources.DFLT_FIELD_COMPARATOR) (two plain strings are compared directly);
- a mapping `{field: comparator}` (a registered name or a callable): those fields;
- a callable `(a, b) -> float`: returned as it is.

The per-field scores are a [`comparison_vector()`](_autosummary/equate.compare.vectorize.html.md#equate.compare.vectorize.comparison_vector) over
the fields **both records actually have** (a field missing or `None` on either side
is left out, not scored zero), reduced by `combine`: a combiner of
[`equate.compare.vectorize`](_autosummary/equate.compare.vectorize.html.md#module-equate.compare.vectorize), which takes the `{field: score}` mapping (the
default `mean`, `weighted_sum`, `fellegi_sunter`), or a reducer of numbers
(`max`, `min`, `sum`, `statistics.median`, …), which gets the scores. So a
source with extra fields is compared on what it shares. Records sharing no compared
field score `missing`.

```pycon
>>> sim = record_similarity({'fr': 'ratio', 'zh': 'ratio'}, combine=max)
>>> sim({'fr': 'merci', 'zh': '谢谢'}, {'fr': 'merci', 'zh': '鞋'})  # the better field
1.0
```

```pycon
>>> sim = record_similarity({'text': 'ratio'})
>>> sim({'text': 'merci'}, {'text': 'merci', 'pinyin': 'xiexie'})
1.0
>>> sim({'start': 1.0}, {'text': 'merci'})
0.0
```


# _autosummary/equate.util.html.md

# equate.util

Utils for equate.

### Functions

| `ensure_sparse`(matrix)                                                                           |                                                                                                                                                       |
|---------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`greedy_matching`](_autosummary/equate.util.html.md#equate.util.greedy_matching)(similarity_matrix)               | Greedy Algorithm: Iteratively picks the highest similarity pair and removes the matched items from the pool.                                          |
| [`hungarian_matching`](_autosummary/equate.util.html.md#equate.util.hungarian_matching)(similarity_matrix, \*[, ...]) | Hungarian Algorithm (Optimal Matching): Finds the optimal 1:1 assignment, minimizing the total cost (equivalently, maximizing the total similarity).  |
| [`kuhn_munkres_matching`](_autosummary/equate.util.html.md#equate.util.kuhn_munkres_matching)(similarity_matrix, \*)     | Kuhn-Munkres Algorithm: Another implementation of the Hungarian algorithm using the `networkx` package (requires the optional `equate[graph]` extra). |
| [`match_greedily`](_autosummary/equate.util.html.md#equate.util.match_greedily)(keys, values, \*[, ...])          | Generates the best (key, value) matches of each key of keys with a value of values.                                                                   |
| [`match_keys_to_values`](_autosummary/equate.util.html.md#equate.util.match_keys_to_values)(keys, values[, ...])        | Match each key to a value via a similarity matrix and a matcher.                                                                                      |
| [`maximal_matching`](_autosummary/equate.util.html.md#equate.util.maximal_matching)(similarity_matrix)              | Maximal Matching in Bipartite Graph: Finds a maximal matching in a bipartite graph.                                                                   |
| [`mk_text_to_vect`](_autosummary/equate.util.html.md#equate.util.mk_text_to_vect)(\*learn_texts)                   | Legacy grub-backed TF-IDF featurizer (requires the optional `equate[grub]` extra).                                                                    |
| [`similarity_matrix`](_autosummary/equate.util.html.md#equate.util.similarity_matrix)(keys, values, \*[, ...])       | Return a matrix of the similarity of the keys to the values.                                                                                          |
| [`stable_marriage_matching`](_autosummary/equate.util.html.md#equate.util.stable_marriage_matching)(similarity_matrix, \*)  | Stable Marriage Problem (Gale-Shapley Algorithm): Solves the stable marriage problem, ensuring a stable matching.                                     |
| `transform_text`(text, transformer)                                                               |                                                                                                                                                       |

### equate.util.greedy_matching(similarity_matrix)

Greedy Algorithm: Iteratively picks the highest similarity pair and removes the
matched items from the pool.

* **Parameters:**
  **similarity_matrix** – A sparse matrix of similarities.
* **Returns:**
  List of tuples (row_index, col_index) for matched pairs.

### equate.util.hungarian_matching(similarity_matrix, `*`, sense='maximize', cost_matrix=None)

Hungarian Algorithm (Optimal Matching): Finds the optimal 1:1 assignment,
minimizing the total cost (equivalently, maximizing the total similarity).

* **Parameters:**
  * **similarity_matrix** – A matrix of scores. `sense='maximize'` treats them as
    similarities (higher = better, the default); `sense='minimize'` treats them
    as costs/distances. The conversion goes through the `to_cost` SSOT.
  * **cost_matrix** – An explicit cost matrix to use instead (overrides `sense`).
* **Returns:**
  An iterator of (row_index, col_index) tuples for matched pairs.

### equate.util.kuhn_munkres_matching(similarity_matrix, `*`, sense='maximize')

Kuhn-Munkres Algorithm: Another implementation of the Hungarian algorithm using
the `networkx` package (requires the optional `equate[graph]` extra).

* **Parameters:**
  **similarity_matrix** – A matrix of scores (see `sense`); converted to edge
  costs via the `to_cost` SSOT.
* **Returns:**
  List of tuples (row_index, col_index) for matched pairs.

### equate.util.match_greedily(keys, values, `*`, score_func=None, minimum_score=-inf)

Generates the best (key, value) matches of each key of keys with a value of
values. The score_func is used to gauge the strength of a match. If not provided,
the default score_func is `difflib.SequenceMatcher(None, a, b).ratio()` — a
normalized measure of matching subsequences in [0, 1] (higher is more alike).

```pycon
>>> keys = ['apple', 'banana', 'carrot']
>>> values = ['car', 'app', 'carob', 'cabana']
>>> dict(match_greedily(keys, values))
{'apple': 'app', 'banana': 'cabana', 'carrot': 'carob'}
```

### equate.util.match_keys_to_values(keys, values, obj_to_vect=None, similarity_func=None, matcher=<function hungarian_matching>)

Match each key to a value via a similarity matrix and a matcher.

Builds `similarity_matrix(keys, values, ...)` (TF-IDF + cosine by default) and
applies `matcher` (optimal Hungarian assignment by default), yielding
`(key, value)` pairs. `obj_to_vect` and `similarity_func` default to the
lazily-resolved TF-IDF featurizer and cosine comparator when left as `None`.

### equate.util.maximal_matching(similarity_matrix)

Maximal Matching in Bipartite Graph: Finds a maximal matching in a bipartite graph.
See [https://www.geeksforgeeks.org/maximum-bipartite-matching/](https://www.geeksforgeeks.org/maximum-bipartite-matching/).

Accepts a dense array, a **sparse (blocked)** matrix, or a
[`ScoreMatrix`](_autosummary/equate.base.html.md#equate.base.ScoreMatrix). Only *candidate* cells become graph edges, so a
structurally-absent cell is not an edge at all: it can be neither preferred nor
assigned, and max-cardinality is maximized over real candidates (D11). Reading the
matrix cell-by-cell instead would turn every hole into a real weight-`0.0` edge —
which silently beats any negative similarity.

* **Parameters:**
  **similarity_matrix** – A dense/sparse matrix of similarities, or a `ScoreMatrix`.
* **Returns:**
  Iterator of tuples (row_index, col_index) for matched pairs.

### equate.util.mk_text_to_vect(\*learn_texts)

Legacy grub-backed TF-IDF featurizer (requires the optional `equate[grub]`
extra). The default text featurizer is now equate’s pure numpy/scipy char-n-gram
TF-IDF — see [`equate.featurize.mk_tfidf()`](_autosummary/equate.featurize.html.md#equate.featurize.mk_tfidf).

### equate.util.similarity_matrix(keys, values, `*`, obj_to_vect=None, similarity_func=None)

Return a matrix of the similarity of the keys to the values.

By default the featurizer is learned from `keys` and `values` using equate’s
pure numpy/scipy char-n-gram TF-IDF ([`equate.featurize`](_autosummary/equate.featurize.html.md#module-equate.featurize)), and similarity is
cosine (`equate._vector.cosine_similarity()`) — no scikit-learn or grub needed.
Pass `obj_to_vect` to use a different batch featurizer (precomputed embeddings, or
a registered name resolved via `equate.featurize.resolve_featurizer`), and
`similarity_func` to use a different similarity.

```pycon
>>> keys = ['apple pie', 'apple crumble', 'banana split']
>>> values = ['american pie', 'big apple', 'american girl', 'banana republic']
>>> m = similarity_matrix(keys, values)
>>> m.round(2).tolist()
[[0.32, 0.42, 0.01, 0.0], [0.04, 0.35, 0.01, 0.02], [0.03, 0.04, 0.02, 0.44]]
```

### equate.util.stable_marriage_matching(similarity_matrix, `*`, sense='maximize')

Stable Marriage Problem (Gale-Shapley Algorithm):
Solves the stable marriage problem, ensuring a stable matching. Note this
optimizes *stability* (no blocking pair), not total score, and is
proposer-optimal / receiver-pessimal — so it can differ from the optimal
assignment found by `hungarian_matching`.
See: [https://en.wikipedia.org/wiki/Stable_marriage_problem](https://en.wikipedia.org/wiki/Stable_marriage_problem)

* **Parameters:**
  **similarity_matrix** – A matrix of scores (see `sense`); preferences are
  ranked by the `to_cost` distance, so higher similarity is more preferred.
* **Returns:**
  List of tuples (row_index, col_index) for matched pairs.


# ai-agents.html.md

# For AI agents

`equate` ships artifacts for coding agents alongside its code. This page lists
them, says where each lives in the repository, and points at the
machine-readable copies of this documentation.

## Skills

Skills are folders holding a `SKILL.md` (the [Agent Skills](https://agentskills.io) format): a description that tells an agent when to use it and a body with the procedure. Install one into your agent with `gh skill` (any host: `--agent claude-code`, `copilot`, `cursor`, `codex`, `gemini`), or use the copy bundled in the wheel.

### `equate-dev-add-strategy`

How to add a new strategy to equate — a featurizer, comparator, blocker, matcher, or clusterer — the equate way. Covers picking the stage/subpackage, satisfying the callable protocol + declaring strategy metadata, registering it in the name-keyed registry with a LAZY factory, wiring an optional heavy dependency as a pip extra with a check_requirements-style error (never a raw ImportError), and adding deterministic tests that skip when the optional dep is absent. Triggers when adding, registering, or wrapping a matching strategy or a third-party library behind an equate extra.

```bash
gh skill install thorwhalen/equate equate-dev-add-strategy --agent claude-code
```

Source: [`skills/equate-dev-add-strategy`](https://github.com/thorwhalen/equate/tree/HEAD/skills/equate-dev-add-strategy).

### `equate-dev-architecture`

Read before designing, reviewing, or modifying equate’s core matching architecture. Covers the featurize→compare→match/resolve pipeline, the module layout, the stage protocols, the resolved score-sense / ScoreMatrix / structured-return contracts, and the “own the orchestration, wrap the libraries” rule. Triggers when working on equate’s public API, adding or adjusting a pipeline stage, choosing where a concern lives, or making any design decision about the matching core. The module map describes the shipped code; open issues hold what is still to build.

```bash
gh skill install thorwhalen/equate equate-dev-architecture --agent claude-code
```

Source: [`skills/equate-dev-architecture`](https://github.com/thorwhalen/equate/tree/HEAD/skills/equate-dev-architecture).

## Instruction files

Files agents read before working in this repository.

- [`.claude/CLAUDE.md`](https://github.com/thorwhalen/equate/tree/HEAD/.claude/CLAUDE.md): read by Claude Code

## Machine-readable documentation

This site publishes the same documentation in forms that fit an agent’s context window:

- [`llms.txt`](https://thorwhalen.github.io/equate/llms.txt): an index of every page with a one-line description ([llms.txt](https://llmstxt.org) format)
- [`equate.md`](https://thorwhalen.github.io/equate/equate.md): the whole documentation as one Markdown file
- `<page>.html.md`: a rendered Markdown twin of every page, advertised from each page’s `<head>` with `<link rel="alternate" type="text/markdown">`
- [`objects.inv`](https://thorwhalen.github.io/equate/objects.inv): the Sphinx inventory: a symbol-to-URL index (`sphobjinv convert plain objects.inv -`)


# about-this-build.html.md

# About this build

This documentation was built on **2026-12-23 19:25 UTC** from commit 94dd090 on branch master, for **equate 0.1.7** (from pyproject.toml).

#### WARNING
The documentation and the package may be misaligned:

- The documented version (0.1.7) is behind the latest release on PyPI (0.1.8): `pip install equate` gives newer code than these docs describe.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 94dd090f99ed399a0164ded24c03e4fda01c0c5e |
| Branch              | master                                   |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/thorwhalen/equate     |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | thorwhalen/equate                                                             |
| Run          | 51417997306                                                                   |
| Ref          | refs/heads/master                                                             |
| Event commit | 94dd090f99ed399a0164ded24c03e4fda01c0c5e (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.32  |
| Sphinx   | 9.1.1   |
| docutils | 0.22.4  |
| Python   | 3.12.16 |

## Configuration as resolved

|               |                           |
|---------------|---------------------------|
| theme         | auto (Sphinx theme furo)  |
| accent        | #56489b                   |
| api_generator | autosummary               |
| ignore        | tests/, scrap/, examples/ |
| agent_outputs | true                      |
| aggregates    | md                        |
| ai_artifacts  | true                      |

## Package on PyPI

Latest release: 0.1.8, newer than the documented version (0.1.7).

## Reproduce

```bash
git clone https://github.com/thorwhalen/equate && cd equate
git checkout 94dd090f99ed399a0164ded24c03e4fda01c0c5e
pip install "epythet==0.2.32"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).


