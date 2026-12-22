"""R1: Consistency distributions per Observer (experiments/live-runs.md, section 3).

Repeats each Observer's discrimination N times and stores the full score
distribution per Color space and metric. The plain Observer's band is the
reference for every verdict; the scramble control must score ~chance.

Examples:
    python experiments/run_R1_consistency.py --dataset rgb
    python experiments/run_R1_consistency.py --dataset rgb --n-iter 50
    python experiments/run_R1_consistency.py --dataset both
    python experiments/run_R1_consistency.py --dataset satfaces \
        --satfaces-n-iter 100 --satfaces-train-size 20000
"""
import argparse
from pathlib import Path

from inverted_qualia import AGREEMENT_METRICS, save_run

from run_common import SEED, SPACES, build_observers, subsample_train


def run_r1(
    dataset: str,
    n_iter: int,
    train_size: int,
    seed: int,
    results_dir: Path,
    only: list[str] | None,
    n_jobs: int,
) -> None:
    observers = build_observers(dataset, seed=seed, only=only)
    print(f"R1 {dataset}: {len(observers)} observers x {n_iter} iterations")
    for observer in observers:
        if train_size:
            subsample_train(observer, train_size, seed=seed)
        scores = {space: {metric: [] for metric in AGREEMENT_METRICS} for space in SPACES}
        for metric in AGREEMENT_METRICS:
            # One row per iteration, one entry per Color space
            runs = observer.test_classification(
                metric, n_iter=n_iter, n_jobs=n_jobs,
            )
            for per_space in runs:
                for space, value in zip(SPACES, per_space):
                    scores[space][metric].append(float(value))
        config = {
            "dataset": dataset,
            "observer": observer.name,
            "inversion": observer.inv_name or "plain",
            "label_policy": observer.label_policy,
            "discriminator": (
                type(observer.discriminator).__name__
                if observer.discriminator else "default-kmeans"
            ),
            "split_seed": seed,
            "n_iter": n_iter,
            "train_size": len(observer.train),
        }
        slug = f"{dataset}__{observer.name.replace(':', '-')}"
        path = save_run(results_dir, "R1", config, scores, name=slug)
        means = {
            space: round(scores[space]["v_measure_score"][-1], 3) for space in SPACES
        }
        print(f"  saved {path.name}  (last v_measure per space: {means})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["rgb", "satfaces", "both"], default="rgb")
    parser.add_argument("--n-iter", type=int, default=200,
                        help="iterations for rgb (default 200)")
    parser.add_argument("--satfaces-n-iter", type=int, default=100)
    parser.add_argument("--satfaces-train-size", type=int, default=20000,
                        help="0 keeps the full ~176k train frame")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--only", default=None,
                        help="comma-separated Observer-name substrings, e.g. plain,scramble")
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    datasets = ["rgb", "satfaces"] if args.dataset == "both" else [args.dataset]
    only = args.only.split(",") if args.only else None
    for dataset in datasets:
        n_iter = args.n_iter if dataset == "rgb" else args.satfaces_n_iter
        train_size = 0 if dataset == "rgb" else args.satfaces_train_size
        run_r1(dataset, n_iter, train_size, args.seed,
               Path(args.results_dir), only, args.n_jobs)


if __name__ == "__main__":
    main()
