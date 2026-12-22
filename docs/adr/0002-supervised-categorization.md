# Supervised categorization replaces clustering as the model of color naming

The Observer's naming model was an unsupervised clustering per Color space
with the labels attached afterwards through Prototypes. We replace it with a
supervised **Categorizer** -- LDA or an MLP -- trained on the Observer's own
experienced coordinates against the fixed, shared Color-family labels: the
subject learns to name their own spectrum, and an Inversion is detectable only
through what that learning produces. The clustering mechanism survives as a
comparison variant (KMeansCategorizer, majority-vote anchoring). The former
label-policy axis ("relearned" vs "fixed") dissolves: training on the own
spectrum with fixed labels was always the intended model. ADR-0001 is retired
(git history keeps it); this ADR supersedes it.

## Considered options

- Clustering + Prototype anchoring (ADR-0001): the live runs exposed its
  failure modes -- anchor flips on overlapping family regions, ±0.15
  run-to-run naming noise between identical Observers, and an equivariance
  artifact where "relearned" Observers were undetectable by the anchoring
  rather than by learning. Kept only as the KMeansCategorizer variant.
- Relearned vs fixed label policies (ADR-0001): dissolved; the new model has
  one policy by construction.

## Consequences

- Space roles are fixed by design: Inversions are expressed on the
  manipulation space (HSV); Observers learn in the perception space
  (CIELAB); rgb is the datasets' storage format. The HSV channel reflections
  are affine in HSV, but their image in CIELAB is a nonlinear warp of the
  perceptual cloud -- the exact equivariance shortcut of the earlier
  per-space design disappears, and the detectability of the channel
  inversions for linear versus nonlinear categorizers in CIELAB becomes the
  central empirical question.
- The global scramble destroys the coordinate-to-label pairing: every
  categorizer learns chance-level naming (verified at exactly chance), so the
  control is detected by construction.
- The within-family scramble preserves the coordinate-to-label pairing over
  the whole dataset, and the Observer's naming accuracy stays at parity with
  the plain Observer (verified on both datasets). It does NOT preserve the
  training sample: the scrambled Observer trains on random within-family
  draws from the family's color pool, decoupled from the train stimuli's own
  colors, so its learned vocabulary drifts at family boundaries (naming
  agreement 0.57-0.70 against a 0.97 different-draw floor and a 1.00
  same-sample floor). Detectable by word comparison, invisible to accuracy:
  the first result of the new model. The "undetectable by construction"
  intuition holds only in the limit where a family's coordinate distribution
  is fully experienced.
- Undetectability is judged by test-accuracy parity with the plain Observer
  plus naming agreement against the population floor (plain Observers with
  different experience draws: 0.97), not against the same-sample twin
  (deterministic categorizers make that floor a trivial 1.00).
- Prototypes are descriptive only: the family's representative color, used
  for plots; they play no role in naming.
