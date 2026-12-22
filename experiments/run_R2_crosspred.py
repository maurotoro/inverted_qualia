"""R2: cross-Observer prediction, the undetectability tests (live-runs.md, section 3).

R2a -- behavioral: every Observer names the same test stimuli with its own
learned policy; all ordered pairs of label vectors are scored with both
metric families. Undetectable <=> agreement indistinguishable from the
plain<->plain band, in BOTH families.

R2b -- representational: the plain Observer's fitted naming model is applied
to each inverted Observer's coordinates of the same stimuli.

Examples:
    python experiments/run_R2_crosspred.py --dataset rgb
    python experiments/run_R2_crosspred.py --dataset satfaces \
        --only plain,inv_hue,scramble
"""
import argparse
from pathlib import Path

from inverted_qualia import Observer, report_agreement, save_run, transfer_predictions

from run_common import DATASETS, SEED, build_observers, subsample_train

# The scoped satfaces matrix of live-runs.md section 3: the key Observers only
SATFACES_ONLY = ["plain", "inv_hue", "scramble"]


def run_r2(
    dataset: str,
    seed: int,
    results_dir: Path,
    only: list[str] | None,
    train_size: int = 0,
) -> None:
    observers = build_observers(dataset, seed=seed, only=only)
    if train_size:
        for observer in observers:
            subsample_train(observer, train_size, seed=seed)
    names = [o.name for o in observers]
    if "plain" not in names:
        plain_alone = Observer(DATASETS[dataset], split_seed=seed)
        if train_size:
            subsample_train(plain_alone, train_size, seed=seed)
        observers.insert(0, plain_alone)
    print(f"R2 {dataset}: {len(observers)} observers, train_size={train_size or 'full'}")

    # A second plain Observer gives the behavioral noise floor: how much two
    # identical Observers disagree through k-means chance alone. It joins the
    # agreement matrix under its own alias, and serves as the transfer baseline.
    twin = Observer(DATASETS[dataset], split_seed=seed, alias="plain_twin")
    if train_size:
        subsample_train(twin, train_size, seed=seed)

    # R2a -- behavioral agreement between all ordered pairs
    agreement = report_agreement(observers + [twin])
    path = save_run(
        results_dir, "R2a",
        {"dataset": dataset, "split_seed": seed, "observers": [o.name for o in observers]},
        agreement,
        name=f"{dataset}__matrix",
    )
    sample = agreement["hsv"].get("plain|inv_hue", {})
    print(f"  saved {path.name}  (hsv plain|inv_hue: "
          f"acc={sample.get('accuracy_score', float('nan')):.3f})")

    # R2b -- model transfer from the plain Observer to every other one
    plain = next(o for o in observers if o.name == "plain")
    transfers = {}
    transfers["plain_baseline"] = transfer_predictions(plain, twin)
    print(f"  plain->plain baseline acc={transfers['plain_baseline']['hsv']['accuracy_score']:.3f}")
    for target in observers:
        if target.name == "plain":
            continue
        transfers[target.name] = transfer_predictions(plain, target)
        readout = transfers[target.name]["hsv"]
        print(f"  plain->{target.name}: hsv acc={readout['accuracy_score']:.3f} "
              f"v_m={readout['v_measure_score']:.3f}")
    path = save_run(
        results_dir, "R2b",
        {"dataset": dataset, "split_seed": seed, "source": "plain"},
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
        run_r2(dataset, args.seed, Path(args.results_dir), only, train_size)


if __name__ == "__main__":
    main()
