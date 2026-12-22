"""R2: cross-Observer prediction, the undetectability tests (live-runs.md, section 3).

R2a -- behavioral: every Observer names the same test stimuli with its own
learned naming model; all ordered pairs are scored with both metric
families. Undetectable <=> agreement at the noise floor in both families.

R2b -- representational: the plain Observer's fitted naming model is applied
to each inverted Observer's CIELAB coordinates of the same stimuli. The
confusion structure of that readout encodes the Inversion (measured: the hue
reflection reads as a green<->blue swap with red fixed; the half-turn shift
reads as the complement mapping, at chance-level accuracy).

One plain twin per categorizer provides the noise floor.

Examples:
    python experiments/run_R2_crosspred.py --dataset rgb
    python experiments/run_R2_crosspred.py --dataset satfaces \
        --only plain,inv_hue,shift_hue,scramble
"""
import argparse
from pathlib import Path

from inverted_qualia import Observer, Trainer, report_agreement, save_run, transfer_predictions

from run_common import (
    CATEGORIZERS,
    DATASETS,
    INVERSIONS,
    INVERSION_PARAMS,
    SEED,
)

# The scoped satfaces matrix: the key Observers only
SATFACES_ONLY = ["plain", "inv_hue", "shift_hue", "scramble"]


def run_r2(
    dataset: str,
    seed: int,
    results_dir: Path,
    only: list[str] | None,
    categorizers: list[str],
    train_size: int,
) -> None:
    observers = []
    for cat_name in categorizers:
        for inv_name, inversion in INVERSIONS.items():
            observer = Observer(
                DATASETS[dataset],
                inversion=inversion,
                categorizer=CATEGORIZERS[cat_name](),
            )
            if only and not any(pattern in observer.name for pattern in only):
                continue
            Trainer(observer, split_seed=seed, train_size=train_size).fit()
            observers.append(observer)
    names = {o.name for o in observers}
    for cat_name in categorizers:
        plain_name = f"plain:{cat_name}"
        if plain_name not in names:  # the plain Observer anchors every comparison
            plain = Observer(DATASETS[dataset], categorizer=CATEGORIZERS[cat_name]())
            Trainer(plain, split_seed=seed, train_size=train_size).fit()
            observers.append(plain)
    print(f"R2 {dataset}: {len(observers)} observers, train_size={train_size or 'full'}")

    # One plain twin per categorizer: the behavioral noise floor
    twins = []
    for cat_name in categorizers:
        twin = Observer(
            DATASETS[dataset],
            categorizer=CATEGORIZERS[cat_name](),
            alias=f"plain_twin:{cat_name}",
        )
        Trainer(twin, split_seed=seed, train_size=train_size).fit()
        twins.append(twin)

    # R2a -- behavioral agreement between all ordered pairs
    agreement = report_agreement(observers + twins)
    path = save_run(
        results_dir, "R2a",
        {
            "dataset": dataset,
            "split_seed": seed,
            "train_size": train_size,
            "observers": [o.name for o in observers + twins],
            "inversion_params": INVERSION_PARAMS,
        },
        agreement,
        name=f"{dataset}__matrix",
    )
    floor_key = f"plain:{categorizers[0]}|plain_twin:{categorizers[0]}"
    print(f"  saved {path.name}  (floor {floor_key}: "
          f"acc={agreement[floor_key]['accuracy_score']:.3f})")

    # R2b -- the plain model of each categorizer reads every same-kind Observer
    transfers = {}
    for cat_name in categorizers:
        plain = next(o for o in observers if o.name == f"plain:{cat_name}")
        twin = next(t for t in twins if t.name == f"plain_twin:{cat_name}")
        cat_transfers = {"plain_baseline": transfer_predictions(plain, twin)}
        print(f"  [{cat_name}] plain->plain baseline "
              f"acc={cat_transfers['plain_baseline']['accuracy_score']:.3f}")
        for target in observers:
            if target.name == f"plain:{cat_name}":
                continue
            cat_transfers[target.name] = transfer_predictions(plain, target)
            readout = cat_transfers[target.name]
            print(f"    plain:{cat_name} -> {target.name}: "
                  f"acc={readout['accuracy_score']:.3f} v_m={readout['v_measure_score']:.3f}")
        transfers[cat_name] = cat_transfers
    path = save_run(
        results_dir, "R2b",
        {
            "dataset": dataset,
            "split_seed": seed,
            "train_size": train_size,
            "source": "plain",
            "inversion_params": INVERSION_PARAMS,
        },
        transfers,
        name=f"{dataset}__transfers",
    )
    print(f"  saved {path.name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["rgb", "satfaces", "both"], default="rgb")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--only", default=None,
                        help="comma-separated Observer-name substrings; "
                             "satfaces defaults to the key Observers")
    parser.add_argument("--categorizers", default="LDA,MLP,KMeans",
                        help="comma-separated naming-model kinds")
    parser.add_argument("--satfaces-train-size", type=int, default=20000,
                        help="stratified train subsample for satfaces; 0 keeps the full frame")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    datasets = ["rgb", "satfaces"] if args.dataset == "both" else [args.dataset]
    for dataset in datasets:
        only = args.only
        if only is None and dataset == "satfaces":
            only = ",".join(SATFACES_ONLY)
        only = only.split(",") if only else None
        train_size = 0 if dataset == "rgb" else args.satfaces_train_size
        run_r2(dataset, args.seed, Path(args.results_dir), only,
               list(args.categorizers.split(",")), train_size)


if __name__ == "__main__":
    main()
