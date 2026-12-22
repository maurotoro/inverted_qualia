"""R1: naming-performance distributions per Observer (experiments/live-runs.md, section 3).

Repeats each Observer's training N times and stores the naming scores per
metric, in the perception space (CIELAB). Deterministic categorizers (LDA)
are trained once: their Consistency is exact. The plain Observer's band is
the reference for accuracy parity; the scramble control must sit at chance.

Examples:
    python experiments/run_R1_consistency.py --dataset rgb
    python experiments/run_R1_consistency.py --dataset rgb --n-iter 50
    python experiments/run_R1_consistency.py --dataset both
"""
import argparse
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from tqdm.auto import tqdm

from inverted_qualia import AGREEMENT_METRICS, Observer, Trainer, save_run

from run_common import (
    CATEGORIZERS,
    DATASETS,
    INVERSIONS,
    INVERSION_PARAMS,
    SEED,
)


def _r1_worker(spec: tuple) -> tuple[str, dict, dict]:
    """Build, train n_iter times, and score one Observer; return its run."""
    dataset, inv_name, cat_name, seed, n_iter, train_size = spec
    observer = Observer(
        DATASETS[dataset],
        inversion=INVERSIONS[inv_name],
        categorizer=CATEGORIZERS[cat_name](),
    )
    iterations = 1 if observer.categorizer.deterministic else n_iter
    scores = {metric: [] for metric in AGREEMENT_METRICS}
    for _ in range(iterations):
        Trainer(observer, split_seed=seed, train_size=train_size).fit()
        for metric, value in Trainer(observer).score().items():
            scores[metric].append(value)
    config = {
        "dataset": dataset,
        "observer": observer.name,
        "inversion": inv_name,
        "categorizer": cat_name,
        "split_seed": seed,
        "n_iter": iterations,
        "train_size": train_size,
        "inversion_params": INVERSION_PARAMS,
    }
    return observer.name, config, scores


def run_r1(
    dataset: str,
    n_iter: int,
    train_size: int,
    seed: int,
    results_dir: Path,
    only: list[str] | None,
    categorizers: list[str],
    n_jobs: int,
) -> None:
    specs = [
        (dataset, inv_name, cat_name, seed, n_iter, train_size)
        for cat_name in categorizers
        for inv_name in INVERSIONS
    ]
    if only:
        specs = [
            spec for spec in specs
            if any(pattern in f"{spec[1]}:{spec[2]}" for pattern in only)
        ]
    print(f"R1 {dataset}: {len(specs)} observers")
    results = Parallel(n_jobs=n_jobs, return_as="generator")(
        delayed(_r1_worker)(spec) for spec in tqdm(specs, desc=f"R1 {dataset}")
    )
    for name, config, scores in results:
        slug = f"{dataset}__{name.replace(':', '-')}"
        path = save_run(results_dir, "R1", config, scores, name=slug)
        mean = np.mean(scores["accuracy_score"])
        print(f"  saved {path.name}  (accuracy mean={mean:.3f})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["rgb", "satfaces", "both"], default="rgb")
    parser.add_argument("--n-iter", type=int, default=200,
                        help="iterations for stochastic categorizers on rgb (default 200)")
    parser.add_argument("--satfaces-n-iter", type=int, default=100)
    parser.add_argument("--satfaces-train-size", type=int, default=20000,
                        help="stratified train subsample for satfaces; 0 keeps the full frame")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--only", default=None,
                        help="comma-separated Observer-name substrings, e.g. plain,scramble")
    parser.add_argument("--categorizers", default="LDA,MLP,KMeans",
                        help="comma-separated naming-model kinds")
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    datasets = ["rgb", "satfaces"] if args.dataset == "both" else [args.dataset]
    only = args.only.split(",") if args.only else None
    categorizers = tuple(args.categorizers.split(","))
    for dataset in datasets:
        n_iter = args.n_iter if dataset == "rgb" else args.satfaces_n_iter
        train_size = 0 if dataset == "rgb" else args.satfaces_train_size
        run_r1(dataset, n_iter, train_size, args.seed,
               Path(args.results_dir), only, categorizers, args.n_jobs)


if __name__ == "__main__":
    main()
