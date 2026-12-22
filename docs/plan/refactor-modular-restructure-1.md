---
goal: Restructure inverted_qualia into pipeline-stage packages with supervised categorizers
version: 1.0
date_created: 2026-12-22
owner: Mauricio Toro Espejo
status: 'In progress'
tags: [architecture, refactor, migration, testing]
---

# Introduction

![Status: Planned](https://img.shields.io/badge/status-Planned-blue)

Restructure the `inverted_qualia` package so that module boundaries equal
pipeline stages (`load → transform → split → fit → score → compare → record`),
replace clustering-as-perception with supervised categorizers (LDA, MLP; the
clustering mechanism kept as a comparison variant), retire the label-policy
axis, and restart the live experiments on the new core. Decisions already
ratified: full-package layout, fitted models live on the Observer, plan scope
is code + runs (dashboard/results doc come later as their own plan).

## 1. Requirements & Constraints

- **REQ-001**: Package layout under `inverted_qualia/`: `data/`, `color_spaces/`, `observers/`, `training/`, `scoring/`, each with `__init__.py`.
- **REQ-002**: `data/` loads both datasets into Qualia-space DataFrames: `rgb.txt` (index = stimulus name; columns `r,g,b,h,s,v,c,i,e,color_family,light_family`; 573 rows, 9 families) and `satfaces.txt` (RangeIndex + `name` column; 22 families; names with ≤100 samples filtered out). Includes `derive_prototypes(qualia, file)` (by-name rows for rgb; per-family median WITH restored `color_family` column for satfaces).
- **REQ-003**: `color_spaces/` exposes `Color`, `SPACE_COLUMNS`, `PERCEPTION_SPACE = "cie"` (the space the Observers learn in), `MANIPULATION_SPACE = "hsv"` (the space the Inversions are expressed on), `get_hsv_and_cie_from_rgb`, and the seven transforms as pure frame→frame functions: `inv_hue`, `inv_sat`, `inv_val`, `rand_hue`, `shift_hue(amount=0.5)` (hue-wheel rotation; the amount is recorded in run configs), `scramble_qualia`, `scramble_within_family`. No marker attributes.
- **REQ-004**: `observers/categorizers.py` defines `Categorizer` (interface: `fit(X, y)`, `predict(X)`, class attr `deterministic`) with three adapters: `LDACategorizer` (`deterministic=True`, sklearn `LinearDiscriminantAnalysis`), `MLPCategorizer` (`StandardScaler` + `MLPClassifier` pipeline, `deterministic=False`), `KMeansCategorizer` (`deterministic=False`; KMeans on X, majority-vote label anchoring per cluster from `y`).
- **REQ-005**: `observers/observer.py` defines a slim `Observer`: identity (`name` property, `alias`), `qualia`, descriptive `prototypes`, `naming` (the fitted Categorizer over the perception space, filled by the Trainer), `train/test/eval_set` (filled by the Trainer). Observer performs NO splitting, fitting, or scoring.
- **REQ-006**: `training/trainer.py` defines `split_qualia(qualia, prototypes, seed, test_n=25, train_frac=0.9)` as a pure function (same stimuli + same seed ⇒ identical test rows, stratified by `color_family`, prototypes always in train) and `Trainer(observer, split_seed=None, train_size=0)` with `.split()`, `.fit()`, `.predict()`, `.score(metrics)` — one Categorizer per Observer, fitted on the perception-space (CIELAB) columns of the Observer's own spectrum — plus convenience `train_observer(observer, split_seed)`.
- **REQ-007**: Labels are fixed and shared; the label-policy axis is removed everywhere. Prototypes play no role in naming.
- **REQ-008**: `scoring/metrics.py` exposes `INVARIANT_METRICS = ("v_measure_score", "adjusted_rand_score")`, `LABEL_AWARE_METRICS = ("f1_score", "accuracy_score")`, `AGREEMENT_METRICS`, `score(y_true, y_pred, metric)`, `summarize_scores` (deterministic percentile-bootstrap 95% CI). `scoring/comparison.py` exposes `report_agreement`, `transfer_predictions` (guards: shared `split_seed`, identical test stimuli), `compare_observers`. `scoring/results.py` moves `save_run`/`environment_info` unchanged.
- **REQ-009**: `inverted_qualia/__init__.py` re-exports the public API for all five packages.
- **REQ-010**: `Observer.name_colors()` raises a clear `RuntimeError` when called before training.
- **REQ-011**: Experiment scripts re-pointed to the new API: R1 runs `n_iter=1` for deterministic categorizers; R2 builds one plain twin per categorizer (noise floor) and transfers within categorizer; R3 unchanged logic, new imports.
- **REQ-012**: Legacy modules (`inverted_qualia/color_spaces.py`, `inverted_qualia/observer.py`, `inverted_qualia/results.py`) deleted after migration; git history preserves them.
- **CON-001**: Python 3.14 venv at `.venv`; no new dependencies (LDA/MLP/KMeans/metrics all ship in scikit-learn, already in `pyproject.toml`).
- **CON-002**: Results schema v2: the per-space nesting is removed — Observers learn in the perception space only, so scores are flat per metric (the clustering-era v1 results remain in git history).
- **CON-003**: The pandas-3 `read_csv_rgb` fix (`stack().dropna()`) is preserved in the migration.
- **CON-004**: Experiment structure and seed convention stay: R1/R2/R3, `SEED = 20261222`.
- **CON-005**: Scramble semantics unchanged: global scramble destroys the (coordinate → label) pairing; within-family scramble preserves it exactly.
- **GUD-001**: Deep modules: small interfaces, behavior behind them (see `codebase-design` vocabulary: seam, adapter, depth).
- **GUD-002**: Pure functions for transforms, splits, and scoring; accept dependencies, return results.
- **GUD-003**: Scikit-learn conventions for the Trainer (`fit`/`predict`/`score`).
- **PAT-001**: Adapter pattern at the `Categorizer` seam.
- **PAT-002**: Module = pipeline stage.

## 2. Implementation Steps

### Implementation Phase 1

- **GOAL-001**: Scaffold the five packages, migrate all logic, retire legacy modules and docs.

| Task | Description | Completed | Date |
|------|-------------|-----------|------|
| TASK-001 | Create package skeletons `inverted_qualia/{data,color_spaces,observers,training,scoring}/__init__.py` (empty re-export stubs) | ✅ | 2026-12-22 |
| TASK-002 | Implement `data/loaders.py`: move `get_df_qualia`, `read_csv_rgb` (with the pandas-3 fix), `read_csv_satfaces` unchanged from `color_spaces.py` | ✅ | 2026-12-22 |
| TASK-003 | Implement `data/prototypes.py`: `derive_prototypes(qualia, file)` — by-name rows for rgb; per-family median with restored `color_family` column for satfaces | ✅ | 2026-12-22 |
| TASK-004 | Implement `color_spaces/spaces.py`: `Color`, `SPACE_COLUMNS`, `get_hsv_and_cie_from_rgb` | ✅ | 2026-12-22 |
| TASK-005 | Implement `color_spaces/inversions.py`: the six transforms with updated docstrings (new semantics; marker attribute removed) | ✅ | 2026-12-22 |
| TASK-006 | Implement `observers/categorizers.py`: `Categorizer` interface + `LDACategorizer`, `MLPCategorizer`, `KMeansCategorizer` | ✅ | 2026-12-22 |
| TASK-007 | Implement `observers/observer.py`: slim `Observer` (no split/fit/score logic; `name_colors` raises before training) | ✅ | 2026-12-22 |
| TASK-008 | Implement `training/trainer.py`: `split_qualia`, `Trainer`, `train_observer` | ✅ | 2026-12-22 |
| TASK-009 | Implement `scoring/metrics.py`: metric families, `score`, `summarize_scores` | ✅ | 2026-12-22 |
| TASK-010 | Implement `scoring/comparison.py`: `report_agreement`, `transfer_predictions`, `compare_observers` | ✅ | 2026-12-22 |
| TASK-011 | Implement `scoring/results.py`: move `save_run`, `environment_info` unchanged | ✅ | 2026-12-22 |
| TASK-012 | Rewrite `inverted_qualia/__init__.py` as the public API re-exporting all five packages | ✅ | 2026-12-22 |
| TASK-013 | Delete legacy modules: `inverted_qualia/color_spaces.py`, `inverted_qualia/observer.py`, `inverted_qualia/results.py` | ✅ | 2026-12-22 |
| TASK-014 | Docs: write `docs/adr/0002-supervised-categorization.md`, delete `docs/adr/0001-inversion-semantics-and-label-policy.md`, update `GLOSSARY.md` (Observer, Categorizer, Learned categorization, Prototype descriptive, Undetectability criterion) | ✅ | 2026-12-22 |

### Implementation Phase 2

- **GOAL-002**: Pytest suite through the new interfaces; all green on Python 3.14.

| Task | Description | Completed | Date |
|------|-------------|-----------|------|
| TASK-015 | `tests/test_data.py`: loader shapes/columns/families for both datasets; prototype derivation (satfaces medians carry `color_family`) | ✅ | 2026-12-22 |
| TASK-016 | `tests/test_color_spaces.py`: channel reflections keep values in range and coherent; within-family scramble preserves the (coordinate → label) pairing exactly; global scramble destroys it | ✅ | 2026-12-22 |
| TASK-017 | `tests/test_training.py`: split identity across observers with the same seed; prototypes always in train; Trainer lifecycle (predict before fit raises) | ✅ | 2026-12-22 |
| TASK-018 | `tests/test_observers.py`: LDA determinism (two fits, identical predictions); affine equivariance of LDA under `inv_hue` in hsv space (naming agreement ≥ 0.99); within-family + LDA: accuracy parity with plain (&#124;Δ&#124; ≤ 0.05) — the naming-agreement drop vs the twin floor is the training-sample decoupling signature (measured, not gated) | ✅ | 2026-12-22 |
| TASK-019 | `tests/test_scoring.py`: metric-family contents; agreement symmetry; summarize determinism and CI ⊇ mean; save_run round-trip in tmp dir; comparison guards (duplicate names, seed/dataset mismatch) | ✅ | 2026-12-22 |
| TASK-020 | Run full pytest suite green; fix anything surfaced | ✅ | 2026-12-22 |

### Implementation Phase 3

- **GOAL-003**: Experiment scripts re-pointed; rgb smoke passes.

| Task | Description | Completed | Date |
|------|-------------|-----------|------|
| TASK-021 | Update `experiments/run_common.py`: matrix = 3 categorizers × 8 inversions (incl. `shift_hue` at amount 0.5), `build_observers(dataset, seed, only, categorizers)`, `SEED`, `SPACE_COLUMNS` re-export; record inversion parameters in run configs | ✅ | 2026-12-22 |
| TASK-021b | Implement `shift_hue` in `color_spaces/inversions.py` with rotation semantics (h → h + amount mod 1), tests for the rotation math, the amount=0 identity, and the pairing change | ✅ | 2026-12-22 |
| TASK-022 | Update `experiments/run_R1_consistency.py`: `n_iter=1` for deterministic categorizers; config records categorizer; slug includes it | ✅ | 2026-12-22 |
| TASK-023 | Update `experiments/run_R2_crosspred.py`: one plain twin per categorizer (noise floor), transfers within categorizer, config records categorizer | ✅ | 2026-12-22 |
| TASK-024 | Retire `experiments/run_R3_crossspace.py` — cross-space transfer has no object under the single perception space; a perception-space robustness arm (rerunning with `PERCEPTION_SPACE` = rgb/hsv) is optional later | ✅ | 2026-12-22 |
| TASK-025 | rgb smoke: R1 (`--n-iter 3`) + R2 + R3 into a scratch results dir; all outputs valid JSON; commit | ✅ | 2026-12-22 |

### Implementation Phase 4

- **GOAL-004**: Live runs restart on the new core.

| Task | Description | Completed | Date |
|------|-------------|-----------|------|
| TASK-026 | rgb batch: R1 (200 iters stochastic / 1 deterministic), R2, R3 → `results/`, commit | | |
| TASK-027 | satfaces batch: R1 (subsampled 20k, 100 iters), R2 scoped (`--only plain,inv_hue,scramble`); commit | | |
| TASK-028 | Draft the R4 verdict table (accuracy parity + agreement vs floor, per categorizer) into `experiments/live-runs.md` §9 successor; close issue #4 follow-up comment | | |

## 3. Alternatives

- **ALT-001**: Flat stage modules (`data.py`, `observers.py`, ...) — rejected: user chose full packages for structure.
- **ALT-002**: Keep the label-policy axis (relearned vs fixed) — rejected: dissolves under the supervised model; training on the own spectrum with fixed labels is the single policy.
- **ALT-003**: Trainer returns an immutable `TrainedObserver` bundle — rejected: fitted models live on the Observer (user decision); the subject has learned.
- **ALT-004**: Drop the clustering mechanism entirely — rejected: user wants it kept as a comparison variant (`KMeansCategorizer`), which also preserves the bookend-sanity role of the scrambles.
- **ALT-005**: Move the split into the Observer — rejected: the split must be shared across observers; a pure function in `training` makes that guarantee testable.

## 4. Dependencies

- **DEP-001**: scikit-learn (LinearDiscriminantAnalysis, MLPClassifier, KMeans, metrics) — already required by `pyproject.toml`.
- **DEP-002**: numpy, pandas, scikit-image, matplotlib, tqdm, joblib — already installed in `.venv`.
- **DEP-003**: pytest — available via the `test` extra.
- **DEP-004**: Datasets `assets/rgb.txt`, `assets/satfaces.txt`; seed convention `SEED = 20261222`.

## 5. Files

- **FILE-001**: `inverted_qualia/data/__init__.py`, `inverted_qualia/data/loaders.py`, `inverted_qualia/data/prototypes.py` (new)
- **FILE-002**: `inverted_qualia/color_spaces/__init__.py`, `inverted_qualia/color_spaces/spaces.py`, `inverted_qualia/color_spaces/inversions.py` (new)
- **FILE-003**: `inverted_qualia/observers/__init__.py`, `inverted_qualia/observers/categorizers.py`, `inverted_qualia/observers/observer.py` (new)
- **FILE-004**: `inverted_qualia/training/__init__.py`, `inverted_qualia/training/trainer.py` (new)
- **FILE-005**: `inverted_qualia/scoring/__init__.py`, `inverted_qualia/scoring/metrics.py`, `inverted_qualia/scoring/comparison.py`, `inverted_qualia/scoring/results.py` (new)
- **FILE-006**: `inverted_qualia/__init__.py` (rewritten public API)
- **FILE-007**: `inverted_qualia/color_spaces.py`, `inverted_qualia/observer.py`, `inverted_qualia/results.py` (deleted)
- **FILE-008**: `docs/adr/0002-supervised-categorization.md` (new), `docs/adr/0001-inversion-semantics-and-label-policy.md` (deleted), `GLOSSARY.md` (updated)
- **FILE-009**: `tests/test_data.py`, `tests/test_color_spaces.py`, `tests/test_training.py`, `tests/test_observers.py`, `tests/test_scoring.py` (new)
- **FILE-010**: `experiments/run_common.py`, `experiments/run_R1_consistency.py`, `experiments/run_R2_crosspred.py`, `experiments/run_R3_crossspace.py` (updated)

## 6. Testing

- **TEST-001**: Loaders: rgb → 573 rows / 9 families / expected columns; satfaces → 22 families, >100-samples filter applied.
- **TEST-002**: Transforms: `inv_hue/sat/val` keep all nine value columns within range and per-row coherent; `scramble_within_family` preserves the sorted (coordinate, label) pair multiset exactly; `scramble_qualia` changes it.
- **TEST-003**: `split_qualia`: same seed + same stimuli ⇒ identical train/test/eval across observers; prototypes present in train.
- **TEST-004**: Trainer lifecycle: `Observer.name_colors()` before training raises `RuntimeError`; after training, Series indexed by the test stimuli.
- **TEST-005**: `LDACategorizer.deterministic` — two fits produce identical predictions.
- **TEST-006**: Two-space design: the Observers learn in CIELAB only; the hsv equivariance shortcut is retired — the hue-inversion naming gap in CIELAB is measured (reported, not gated), while the exact gates remain the scramble control (≈ chance) and within-family accuracy parity (|Δ| ≤ 0.05).
- **TEST-007**: Within-family + LDA: naming agreement with plain ≥ 0.99 (the pairing is preserved, so the learned categorizer is the same).
- **TEST-008**: Scoring: `report_agreement` symmetric pairs; duplicate-name and transfer guards raise `ValueError`; `summarize_scores` deterministic with CI containing the mean; `save_run` round-trips in a tmp dir with git commit recorded.
- **TEST-009**: Full `pytest` suite green on `.venv` (Python 3.14.6).

## 7. Risks & Assumptions

- **RISK-001**: MLP on the small rgb dataset may overfit or emit convergence warnings — mitigate with `max_iter=400` and document; the consistency distribution captures the run-to-run variance.
- **RISK-002**: The equivariance tests depend on floating-point tolerance — asserted with ≥ 0.99 agreement, not exact equality.
- **RISK-003**: satfaces MLP runtime — the Trainer keeps `train_size` (stratified subsample) for scope control; supervised models are robust to it (the subsample artifact was specific to the unsupervised multiset identity).
- **RISK-004**: Deleting legacy modules can break stale imports in stray notebooks — mitigated by git history and the public-API re-exports.
- **ASSUMPTION-001**: sklearn `LinearDiscriminantAnalysis` / `MLPClassifier` APIs are stable on the installed version (scikit-learn ≥ 1.6).
- **ASSUMPTION-002**: Majority-vote anchoring is an acceptable faithful stand-in for the clustering-era prototype anchoring in `KMeansCategorizer`.

## 8. Related Specifications / Further Reading

- `docs/adr/0002-supervised-categorization.md` (created by TASK-014)
- `GLOSSARY.md` — domain language (Observer, Categorizer, Qualia space, Color family, Undetectability)
- `experiments/live-runs.md` — experiment design, amended methodology notes (§9)
- Issue [#4](https://github.com/maurotoro/inverted_qualia/issues/4) — the undetectability experiment
