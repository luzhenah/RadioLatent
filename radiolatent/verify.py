"""One-sided Mann–Whitney U verification from extracted cosine scores."""

import csv

import numpy as np
from scipy.stats import mannwhitneyu


def read_scores(path):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = csv.DictReader(stream)
        if "cosine" not in (rows.fieldnames or ()):
            raise ValueError(f"{path} needs a cosine column.")
        scores = np.asarray([float(row["cosine"]) for row in rows], dtype=np.float64)
    if scores.size == 0 or not np.isfinite(scores).all():
        raise ValueError(f"{path} needs at least one finite score and no nonfinite values.")
    return scores


def rank_test(suspect, reference, alpha):
    result = mannwhitneyu(suspect, reference, alternative="greater", method="auto")
    return {
        "suspect_count": len(suspect),
        "reference_count": len(reference),
        "u_statistic": float(result.statistic),
        "p_value": float(result.pvalue),
        "detected": bool(result.pvalue < alpha),
    }


def verify(args):
    suspect = read_scores(args.suspect_scores)
    reference = read_scores(args.reference_scores)
    alpha = args.alpha
    if not 0 < alpha < 1:
        raise ValueError("Set alpha strictly between 0 and 1.")
    if args.queries is None:
        if args.trials != 1 or args.clean_scores is not None:
            raise ValueError("Set --queries for repeated tests or a clean comparison pool.")
        return {"alpha": alpha, **rank_test(suspect, reference, alpha)}

    rng = np.random.default_rng(args.seed)
    n = args.queries
    if n > min(len(suspect), len(reference)):
        raise ValueError("The query count exceeds the available suspect or reference scores.")
    if args.trials == 1 and args.clean_scores is None:
        return {"alpha": alpha, "seed": args.seed, **rank_test(
            rng.choice(suspect, n, replace=False), rng.choice(reference, n, replace=False), alpha
        )}

    clean = reference if args.clean_scores is None else read_scores(args.clean_scores)
    if n > len(clean):
        raise ValueError("The query count exceeds the available clean comparison scores.")
    detections = false_positives = 0
    for _ in range(args.trials):
        ref = rng.choice(reference, n, replace=False)
        detections += rank_test(rng.choice(suspect, n, replace=False), ref, alpha)["detected"]
        clean_ref = rng.choice(reference, n, replace=False)
        false_positives += rank_test(rng.choice(clean, n, replace=False), clean_ref, alpha)["detected"]
    return {
        "alpha": alpha,
        "seed": args.seed,
        "queries_per_group": n,
        "query_sets": args.trials,
        "detection_rate": detections / args.trials,
        "empirical_fpr": false_positives / args.trials,
        "clean_comparison": "independent_pool" if args.clean_scores else "reference_pool_resampling",
    }
