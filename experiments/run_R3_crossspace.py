"""R3: cross-Color-space transfer within one Observer (live-runs.md, section 3).

For each Observer: standardize every Color space with its own train
statistics, fit a 1-nearest-neighbor naming model on the train rows of space
X, predict the test rows from space Y coordinates, and score against the
true Color families. Fills the 3x3 (train space x eval space) transfer
matrix. Exploratory: it probes whether the internal map is coherent across
coordinate systems; no verdict hinges on it.

Examples:
    python experiments/run_R3_crossspace.py --dataset rgb
    python experiments/run_R3_crossspace.py --dataset both --all-observers
"""
import argparse
from pathlib import Path

import sklearn.metrics as metrics
from sklearn.neighbors import KNeighborsClassifier

from inverted_qualia import AGREEMENT_METRICS, Observer, save_run

from run_common import SEED, SPACE_COLUMNS, SPACES, build_observers

# The exploratory Observer set of live-runs.md section 3
R3_OBSERVERS = ("plain", "inv_hue", "scramble_within_family")


def cross_space_matrix(observer: Observer) -> dict:
    """The 3x3 (train space x eval space) transfer matrix of one Observer.

    Every space is standardized with its own train statistics, so the
    transfer compares family structure across coordinate systems rather than
    raw scales.
    """
    scaled_train, scaled_test = {}, {}
    for space in SPACES:
        cols = SPACE_COLUMNS[space]
        train = observer.train.loc[:, cols]
        test = observer.test.loc[:, cols]
        std = train.std().replace(0, 1)
        scaled_train[space] = (train - train.mean()) / std
        scaled_test[space] = (test - train.mean()) / std
    labels_train = observer.train["color_family"].values
    labels_test = observer.test["color_family"].values
    matrix = {}
    for x_space in SPACES:
        classifier = KNeighborsClassifier(n_neighbors=1)
        classifier.fit(scaled_train[x_space].values, labels_train)
        row = {}
        for y_space in SPACES:
            predictions = classifier.predict(scaled_test[y_space].values)
            scores = {}
            for metric in AGREEMENT_METRICS:
                fn = getattr(metrics, metric)
                kwargs = dict(average="weighted") if metric == "f1_score" else {}
                scores[metric] = float(fn(labels_test, predictions, **kwargs))
            row[y_space] = scores
        matrix[x_space] = row
    return matrix


def run_r3(
    dataset: str,
    seed: int,
    results_dir: Path,
    all_observers: bool,
) -> None:
    observers = build_observers(dataset, seed=seed)
    if not all_observers:
        observers = [o for o in observers if o.name in R3_OBSERVERS]
    print(f"R3 {dataset}: {len(observers)} observers")
    tables = {}
    for observer in observers:
        tables[observer.name] = cross_space_matrix(observer)
        diagonal = tables[observer.name]
        print(f"  {observer.name}: rgb->rgb acc={diagonal['rgb']['rgb']['accuracy_score']:.3f}, "
              f"hsv->cie acc={diagonal['hsv']['cie']['accuracy_score']:.3f}")
    config = {
        "dataset": dataset,
        "split_seed": seed,
        "observers": [o.name for o in observers],
    }
    path = save_run(results_dir, "R3", config, tables, name=f"{dataset}__transfer_matrix")
    print(f"  saved {path.name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["rgb", "satfaces", "both"], default="rgb")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--all-observers", action="store_true",
                        help="run the full Observer matrix instead of the exploratory set")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    datasets = ["rgb", "satfaces"] if args.dataset == "both" else [args.dataset]
    for dataset in datasets:
        run_r3(dataset, args.seed, Path(args.results_dir), args.all_observers)


if __name__ == "__main__":
    main()
