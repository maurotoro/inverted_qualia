# Live runs: the undetectability experiment

Operational plan for the runs still missing from the project. Scope and context:
issue [#4](https://github.com/maurotoro/inverted_qualia/issues/4); semantics:
`docs/adr/0001-inversion-semantics-and-label-policy.md`; language: `GLOSSARY.md`.

**Scientific question.** For which **Inversions** is an **Observer**
behaviorally undetectable: indistinguishable from the plain Observer by naming
behavior alone, on the same stimuli?

**Status.** The machinery exists and is verified (issues #2, #8, #9, #3). What
is missing is everything in `experiments/`: the runs themselves, the result
files, the results document, and the dashboard. This file specifies them
_before_ the data is collected, so the decision criteria are fixed in advance.

---

## 1. Prerequisites (small code additions, before any run)

R2 is invalid without these; R1/R3 tolerate them but should have them too.

1. ✅ **Shared, seeded splits** — _done_. `Observer(..., split_seed=<int>)`;
   the split depends only on the stimuli and their Color families, so
   Observers built with the same seed hold identical test rows whatever
   their Inversion; `split_seed=None` keeps random splits. One seed per
   experiment, recorded in the results.
2. ✅ **Cross-prediction functions** — _done_, replacing the
   `compare_qualia_spaces` stub in `observer.py`:
   - `Observer.name_colors()`: one Series of predicted Color families per
     Color space over the shared test stimuli;
   - `report_agreement(observers)`: pairwise agreement of the label vectors
     ("A|B" = B's naming scored against A's as reference) — the behavioral
     test R2a;
   - `transfer_predictions(source, target)`: the source's fitted naming
     model applied to the target's coordinates, scored against the true
     Color families — the representational test R2b;
   - `AGREEMENT_METRICS`: the default four-metric set (both families).
3. ✅ **Results serialization** — _done_. `inverted_qualia/results.py`:
   `save_run(results_dir, run_id, config, scores, name=...)` writes one JSON
   per run (atomic rename) with the config, the full scores, a summary
   (mean, std, percentile-bootstrap 95% CI over `summarize_scores`'s shape
   mirroring — works for R1 score arrays, R2a matrices and R2b tables
   alike), and `environment_info()` (python, package versions, platform,
   git commit, UTC timestamp). `results/` is committed so the dashboard can
   serve the files directly.
4. **Default metric set.** Every score reported in two families:
   - _permutation-invariant_: `v_measure_score`, `adjusted_rand_score`
     ("is the subject internally consistent?")
   - _label-aware_: `f1_score` (weighted), `accuracy_score`
     ("does the subject name colors like we do?")

   Rationale (measured in #3): a systematic family swap is invisible to
   v_measure but collapses accuracy to chance; a random scramble collapses
   both. Reporting one family alone would misclassify the interesting cases.

## 2. The Observer matrix

Datasets: **rgb** (573 colors, 9 basic families) and **satfaces** (196k
colors, 22 name-level families). Color spaces: **rgb, hsv, cie** (CIELAB).

| id                       | Inversion              | label_policy            | Role / prediction                                                                                 |
| ------------------------ | ---------------------- | ----------------------- | ------------------------------------------------------------------------------------------------- |
| `plain`                  | —                      | relearned               | baseline; defines every reference band                                                            |
| `inv_hue`                | hue reflection         | relearned               | equivariant in hsv → ~undetectable there; rgb/cie are nonlinear maps → the interesting deviations |
| `inv_hue`                | hue reflection         | **fixed**               | internally consistent, systematically renamed → detectable only by label-aware metrics            |
| `inv_sat`                | saturation reflection  | both                    | reflection is _not_ family-preserving; prediction: partially detectable                           |
| `inv_val`                | value reflection       | both                    | lightness inversion; prediction: detectable (dark↔light is behaviorally salient)                  |
| `rand_hue`               | hue reassignment       | both                    | unsystematic but coherent colors; prediction: detectable                                          |
| `scramble_qualia`        | global scramble        | (plain anchors, forced) | **control** — must be detected, or the method is invalid                                          |
| `scramble_within_family` | within-family scramble | relearned               | **candidate** — prediction: undetectable at naming granularity                                    |

`scores` from the verification runs (single iteration, v_measure) to sanity-band
against: plain rgb ≈ 0.40–0.55; plain satfaces ≈ 0.65–0.72; scramble_qualia ≈
0.06–0.13. These are smoke bands, not expectations to publish.

## 3. Runs

### R1 — Consistency distributions (self-naming)

For every Observer id × dataset × Color space × metric: run
`test_classification(n_iter = N)` and store all N scores per space.

- **rgb**: `N = 200` (the number `experiments/test_observer.py` originally
  intended). Cheap: minutes with `n_jobs=-1`.
- **satfaces**: full train is ~176k rows. Either `N = 30` at full size, or
  subsample train to ~20k rows and run `N = 100`. Decide by wall-clock;
  record the choice in the results JSON.

Deliverable: distribution (not just mean) of Consistency per Observer —
violin/box plots are the dashboard's core figure. Includes the plain Observer's
band as the reference.

### R2a — Behavioral agreement (the primary undetectability test)

Same stimuli, do they say the same words? For each pair
(plain, X) and each Color space: both Observers name the shared test stimuli
with their own policies; agreement between the two label vectors is scored
with all four metrics. Directions both ways (plain→X and X→plain differ
because the train splits differ slightly in composition).

- Pairs: plain × {7 other Observer ids} × 2 directions × 3 spaces.
- rgb only for the full matrix; satfaces for `scramble_qualia`,
  `scramble_within_family`, `inv_hue` (the ones whose verdicts matter most).

Deliverable: the cross-agreement matrix per space — the dashboard's heatmap.

### R2b — Model transfer (representational test)

`transfer_predictions`: fit on plain's train split, apply to the inverted
Observer's coordinates of the same test stimuli. This asks whether the
inverted subject's _internal geometry_ looks like ours to our model,
independently of how they name things. Same matrix shape as R2a.

### R3 — Cross-Color-space transfer (exploratory)

Train in one Color space, evaluate in another, within the same Observer:
standardize each space (z-score), fit 1-NN on the train rows of space X,
predict the test rows from space Y coordinates; fill the 3×3 transfer matrix
(X = train space, Y = eval space) for the plain Observer and for
`inv_hue`/`scramble_within_family` relearned. Exploratory: no verdict hinges
on it, but it probes whether the internal map is space-coherent.

### R4 — Verdict synthesis

One table, filled from R1–R2a, per Observer × dataset:

| Observer | R1 invariant / label-aware | R2a invariant / label-aware | Verdict |
| -------- | -------------------------- | --------------------------- | ------- |

**Pre-registered decision criteria** (fixed now, before the runs):

- **Method validation (gate).** `scramble_qualia` must be _detected_ in R2a
  by both metric families (label-aware ≈ chance, invariant ≈ chance-level
  vs the plain band). If not, stop and fix the method before interpreting
  anything else.
- **Undetectable**: R2a invariant _and_ label-aware distributions overlap the
  plain↔plain baseline (bootstrap 95% CI overlap; permutation test p ≥ 0.05).
- **Consistent but renamed**: R2a invariant ≈ baseline while label-aware
  ≈ chance. (The fixed-label channel-inversion signature found in #3.)
- **Detectable**: R2a fails both families.

## 4. Compute budget (rough, on this machine)

| Run                          | rgb      | satfaces                               |
| ---------------------------- | -------- | -------------------------------------- |
| R1 (per Observer, 200 iters) | ~1–2 min | ~15–60 min at N=30; less if subsampled |
| R2a (full matrix)            | ~10 min  | minutes ×3 Observers at N=1            |
| R2b                          | minutes  | minutes                                |
| R3                           | seconds  | seconds                                |

`test_classification` parallelizes with joblib (`n_jobs=-1`); satfaces
multiplies memory per worker (176k-row frames pickled per worker) — if RAM
pressure appears, drop to `n_jobs=4` or subsample.

## 5. Outputs

```
results/
  R1__rgb__plain__relearned.json
  R1__rgb__inv_hue__fixed.json
  ...
  R2a__rgb__matrix.json
  R2b__rgb__matrix.json
  R3__transfer_matrix.json
experiments/
  run_R1_consistency.py
  run_R2_crosspred.py
  run_R3_crossspace.py
  live-runs.md          ← this document
```

JSON schema (one file per run): `run_id`, `timestamp`, `config` (dataset,
inversion, label_policy, discriminator, seed, n_iter), `environment` (python /
numpy / pandas / sklearn versions, git commit), `scores` (per space, per
metric, the full array), `summary` (mean, std, bootstrap CI).

## 6. Results document (after the runs)

`docs/results.md`: methods summary (one paragraph, linking ADR-0001 and this
file), the R4 verdict table, the key figures, and a limitations section
(k-means non-equivariance under cyclic hue; CIELAB min-max normalization is
dataset-global; satfaces family scheme is name-level, not the 9 basic terms;
single seed family per run). Written _after_ the data exists — no results
prose before that.

## 7. Live dashboard (GitHub Pages)

Zero-build static page so the site always reflects the latest committed
results:

- `dashboard/index.html` — Plotly.js from CDN, `fetch()`es the JSON files
  from `results/` at load time, renders:
  1. **Consistency distributions** — violin/box per Observer, faceted by
     Color space, rgb and satfaces selectable.
  2. **Cross-agreement heatmaps** — Observer × Observer per space, toggling
     invariant / label-aware metric family (this toggle is the dashboard's
     punchline: the same matrix, two stories).
  3. **Verdict table** — R4, colored by verdict.
- Serve via GitHub Pages from the `dashboard/` folder (Settings → Pages).
  Enabling Pages is a one-click repo setting — human step.
- Optional later: a `workflow_dispatch` GitHub Action that re-runs the
  experiment scripts and commits fresh `results/*.json`, making the page
  genuinely live on demand.

## 8. Execution order

1. Prerequisites (1–4) — small, `ready-for-agent` work.
2. R1 on rgb (fast smoke of the whole pipeline end-to-end).
3. R2a/R2b on rgb → first verdict table draft.
4. R1 satfaces + R2a on the three key Observers.
5. R3 whenever convenient.
6. Freeze results → write the results document → build/point the dashboard.

## 9. Methodology notes from the first live runs (2026-12-22)

Findings from executing sections 3-4; they amend the protocol above.

1. **Subsampling breaks the within-family identity.** `scramble_within_family`
   permutes values across the full dataset, so a *train subsample* taken after
   the scramble holds a different random subset of each family's color pool
   than the plain Observer's train does. The R2a satfaces numbers first
   obtained at `--satfaces-train-size 20000` (kept in git history) therefore
   measured a subsampling artifact, not the hypothesis: hsv agreement 0.367
   against a 0.824 floor, with all confusions between neighbor families
   (blue/light-blue, olive/brown, pink/red). **R2a on satfaces must run at
   full train size**, where the scrambled train multiset is identical to the
   plain one and the hypothesis gets its clean test.
2. **Single-draw R2a is a noisy statistic.** Across 16 independent fit pairs,
   two *identical* plain Observers agreed between 0.671 and 0.960 (hsv). Any
   single naming pass carries ~±0.15 of k-means noise. The verdict criteria
   should compare agreement *distributions* (repeated naming passes) against
   the plain-twin floor distribution, not single draws; until R2a is repeated,
   lean on the R1 distributions and R2b when reading single-pass numbers.
3. **The rgb within-family divergence is a Prototype-rule effect (working
   hypothesis).** On rgb, Prototypes are single named colors, so a
   within-family scramble jitters each family's Prototype into overlapping
   regions and flips anchor assignments; on satfaces the median Prototypes
   are invariant under the permutation. The full-train R2a satfaces run now
   in flight decides this: agreement ~at floor confirms the Prototype rule
   drives the rgb divergence (an ADR-worthy nuance); agreement still below
   floor refutes the within-family candidate outright.
4. **Fixed en route**: satfaces Prototypes lost their `color_family` column in
   the groupby, so Prototype rows entered `train` with a NaN family -- harmless
   for R1/R2 (they score against test labels only) but fatal for R3's
   supervised fit. Fixed in `_derive_prototypes`; R1/R2 satfaces results were
   unaffected and needed no rerun.
