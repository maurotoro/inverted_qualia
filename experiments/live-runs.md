# Live runs: the undetectability experiment (v2 — two-space supervised design)

Operational plan for the runs of the redesigned model. Context: issue
[#4](https://github.com/maurotoro/inverted_qualia/issues/4); decisions:
`docs/adr/0002-supervised-categorization.md`; language: `GLOSSARY.md`;
implementation plan: `docs/plan/refactor-modular-restructure-1.md`.

**Scientific question.** For which **Inversions** is an **Observer**
undetectable: does the subject, trained to name their own (inverted)
spectrum with the fixed shared labels, perform and name like the plain
Observer?

**Space roles.** Inversions are expressed on the manipulation space (HSV);
Observers learn and are evaluated in the perception space (CIELAB); rgb is
the datasets' storage format. The HSV→CIELAB map is nonlinear, so no exact
equivariance shortcut remains: every detectability number is empirical.

**Status.** Phases 1-3 of the restructure are complete (packages, 37-test
suite, scripts); the live-run batch is in flight (rgb, then satfaces).

---

## 1. The Observer matrix

One Observer per (categorizer, Inversion) — the capacity axis crossed with
the transformation taxonomy:

- **Categorizers** (the capacity axis): `LDA` (linear regions; deterministic),
  `MLP` (nonlinear regions; stochastic), `KMeans` (the clustering-era
  mechanism kept for comparison; weak by diagnosis).
- **Inversions**: `plain`, `inv_hue` (reflection), `shift_hue` (rotation by
  half a turn — the complementaries), `inv_sat`, `inv_val`, `rand_hue`,
  `scramble_qualia` (control), `scramble_within_family` (bookend).
- Datasets: **rgb** (573 colors, 9 basic families) and **satfaces** (196k
  colors, 22 name-level families; train subsampled to 20k for runtime).
- One plain twin per categorizer provides the same-seed noise floor.

## 2. Registered predictions (recorded before the batch; smoke-measured)

- **Control gate**: `scramble_qualia` learns chance-level naming for every
  categorizer (measured: 0.083-0.113, chance = 1/9 ≈ 0.111). If it doesn't
  hold in the full runs, stop and fix the method.
- **Hue reflection**: accuracy parity (measured LDA −0.000, MLP −0.015) and
  high naming agreement (~0.89); the plain decoder reading the reflected
  experience collapses to 0.156-0.196 with the mirror signature — red is the
  fixed point of h → 1 − h (decoded as red ≥ 0.8), green↔blue swapped.
- **Hue shift (½ turn)**: accuracy near parity (LDA −0.08, MLP −0.06); the
  plain decoder reading the shifted experience collapses to ≈ 0.00 with the
  complement signature (orange → decoded blue 1.00, purple → green 1.00).
  The rotation has no fixed points, hence the deeper decode failure than the
  reflection.
- **δ-recovery hypothesis**: the transfer confusion matrix encodes the
  rotation amount; sweeping `shift_hue(amount)` should let us recover δ from
  the decode data alone — measuring the subject's inversion from the outside.
- **Capacity axis**: the MLP compensates the nonlinear warps of `inv_sat` /
  `inv_val` better than the linear LDA (smoke: 0.490 vs 0.338; 0.569 vs
  0.342). The full runs quantify this per inversion.
- **Within-family bookend (refined)**: accuracy parity holds exactly
  (measured 0.618 vs 0.618); naming drifts at family boundaries because the
  scramble decouples the training sample from the train stimuli's own colors
  (the decoupling signature). Detectable by word comparison, invisible to
  accuracy.

## 3. Runs

- **R1** — naming-performance distributions: N trainings per Observer
  (deterministic categorizers: N=1), accuracy/f1/v-measure/ARI each, per
  dataset. Gives the accuracy-parity reference bands and the Consistency of
  the stochastic categorizers. rgb: N=200; satfaces: N=100 at 20k train.
- **R2a** — behavioral agreement: all ordered pairs of trained Observers
  (plus one plain twin per categorizer) naming the shared test stimuli,
  scored with both metric families. Undetectable ⇔ agreement at the noise
  floor in both families.
- **R2b** — representational transfer: each plain Observer's fitted model
  reads every same-kind Observer's CIELAB coordinates; the readout is scored
  against the true families, and its confusion structure is the Inversion's
  signature (mirror for reflections, cyclic-complement for rotations).
- **R4** — verdict synthesis per Observer: (1) control gate; (2) accuracy
  parity vs the plain band; (3) naming agreement vs the noise floor; (4) the
  transfer/decode signature. Verdicts: *undetectable* (2+3 hold),
  *consistent-but-renamed* (2 holds, 3 fails), *detectable* (2 fails).

## 4. Pending methodological step: the population floor

The same-seed twin floor is trivially 1.00 for the deterministic LDA. The
honest comparator is the **population floor**: plain Observers trained on
*different experience draws* (a `train_seed` separate from the split seed —
a small Trainer extension). Measure it right after the batch: train plain
LDA/MLP observers at several train seeds, name the shared test stimuli, and
record the agreement distribution as the floor for the verdict table.

## 5. Outputs

```
results/
  R1__rgb__<observer>.json          # scores: {metric: [N values]}
  R2a__rgb__matrix.json             # {pair: {metric: score}}
  R2b__rgb__transfers.json          # {categorizer: {target: {metric: score}}}
  ... satfaces equivalents
experiments/
  run_R1_consistency.py · run_R2_crosspred.py · run_common.py · live-runs.md
```

## 6. Dashboard (GitHub Pages) — after the runs

Static page served from `dashboard/`: Plotly from CDN, `fetch()`es the
result JSONs, renders (1) the accuracy-parity distributions per Observer,
(2) the R2a agreement heatmap with an invariant/label-aware toggle, (3) the
R2b transfer readouts with the confusion signature, (4) the R4 verdict
table. Enabling Pages is a one-click repo setting (human step).

## 7. Execution order

1. ~~Prerequisites + restructure + suite (Phases 1-3 of the plan)~~ done
2. Live batch rgb → satfaces (in flight)
3. Population floor (train_seed extension + small run)
4. R4 verdict table → results document → dashboard

## 8. Methodology notes (clustering era, kept as history)

The clustering-era runs (per-space observers, prototype anchoring) were
retired by ADR-0002; their findings that still matter:

- The subsample-vs-scramble interaction: training subsamples interact with
  value scrambles for *unsupervised* mechanisms (the multiset identity
  breaks); supervised categorizers are robust to it. Keep `train_size`
  fixed within a comparison.
- Single-draw agreement is a noisy statistic (~±0.15 between identical
  clustering-era observers); distributions, not draws.
- The within-family decoupling signature was first seen there (naming
  drift with accuracy parity) and re-confirmed in the new model.
