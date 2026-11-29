"""Prepare, cache, fit and visualize the exploratory ERMS/Spindle-to-ARMS transfer."""
import argparse
import json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare", help="Integrate private raw workbooks; clinical High/Low only")
    p.add_argument("--workspace", required=True)
    p.add_argument("--output", required=True)
    p = sub.add_parser("cache-he", help="Mean-pool frozen H-Optimus-1 bags; write missing-asset coverage")
    p.add_argument("--cohort", required=True)
    p.add_argument("--feature-roots", nargs="+", required=True)
    p.add_argument("--reuse-cache", help="Reuse verified pooled vectors, then add new H5 bags")
    p.add_argument("--output", required=True)
    p = sub.add_parser("cache-cpg", help="QC full raw beta universe; never use a fusion-selected table")
    p.add_argument("--cohort", required=True)
    p.add_argument("--beta", required=True)
    p.add_argument("--detection")
    p.add_argument("--output", required=True)
    p = sub.add_parser("fit", help="Source OOF evaluation, final source fit, then unlabeled ARMS scoring")
    p.add_argument("--cache", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--seed", type=int, default=20261129)
    p.add_argument("--top-k", type=int, default=1000)
    p.add_argument("--C", type=float, default=.1, dest="c")
    p = sub.add_parser("plot", help="Unsupervised source-fit UMAP with ARMS transformed and prediction-colored")
    p.add_argument("--output", required=True)
    p.add_argument("--seed", type=int, default=20261129)
    a = parser.parse_args()
    if a.command == "prepare":
        from .cohort import prepare
        print(prepare(a.workspace, a.output).to_string(index=False))
    elif a.command == "cache-he":
        from .features import cache_he
        coverage = cache_he(a.cohort, a.feature_roots, a.output, a.reuse_cache)
        print(coverage.groupby(["role", "clinical_risk", "available"]).size().to_string())
    elif a.command == "cache-cpg":
        from .features import cache_cpg
        cache_cpg(a.cohort, a.beta, a.output, a.detection)
    elif a.command == "fit":
        from .model import fit
        result = fit(a.cache, a.output, a.repeats, a.seed, a.top_k, a.c)
        print(json.dumps({k: result[k] for k in ["source_oof", "arms_performance", "arms_scored", "arms_eligible"]}, indent=2))
    else:
        from .model import plot
        plot(a.output, a.seed)


if __name__ == "__main__":
    main()
