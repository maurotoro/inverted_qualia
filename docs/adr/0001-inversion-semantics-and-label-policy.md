# Inversion semantics: scramble variants and label policy

Modeling an **Inversion** involves two independent choices: what gets scrambled, and whether the **Observer**'s verbal labels stay inherited or are re-learned on top of the scrambled experience. We decided to implement both scramble variants — a global scramble as the detection control, anchored with the plain observer's **Prototypes**, and a within-family scramble as the undetectability candidate, anchored with the observer's own prototypes — and both label branches (fixed and re-learned), reported side by side. The earlier name-only `rand_all` (permuting row names while values and labels stay attached to rows) was ruled out: it leaves the clustering task unchanged and models nothing in the thought experiment.

## Considered options

- Keep plain prototypes for all observers — dropped for the within-family candidate: that observer must train on the values they experience and the labels they assign.
- Re-learned labels only — dropped: the fixed branch measures detectability under inherited naming and is a useful contrast.
- Global scramble only — dropped: without the within-family candidate there is no undetectability case to find.

## Consequences

- Globally scrambled observers are scored against the plain observer's prototypes; their ~chance cluster-label agreement is the expected control result, not a bug.
- The label policy applies to every inversion, so experiments report a fixed-label and a re-learned variant per observer.
