"""Paired bootstrap test: is run A really better than run B, or is the gap within noise?

Both runs are scored on the same examples, so we resample *examples* (with replacement) and
recompute the mean per-example difference A - B each time. The spread of those resampled means
gives a 95% confidence interval. If the interval excludes 0, the difference is significant at 5%.

Each side can be a pattern matching several runs (e.g. 3 seeds). The per-example scores are
then averaged over those runs first, so seed noise is reduced before comparing.

    python -m src.significance T1_teacher_lora_3b S1_sft_1b_lr1.0e-5_s42
    python -m src.significance "S2_kd_*_s*" "S1_sft_*_s*" --by_category
"""
from __future__ import annotations

import argparse
import fnmatch
from pathlib import Path

import numpy as np

from src.common import RESULTS_DIR, read_jsonl


def load_side(pattern: str, split: str, results_dir: Path) -> tuple[list[str], dict]:
    runs = sorted(
        p.name
        for p in results_dir.iterdir()
        if p.is_dir() and fnmatch.fnmatch(p.name, pattern) and (p / f"predictions_{split}.jsonl").exists()
    )
    if not runs:
        raise SystemExit(f"No run in {results_dir} matches {pattern!r} with predictions_{split}.jsonl")
    per_run = [
        {r["id"]: (r["rougeL"], r["category"]) for r in read_jsonl(results_dir / run / f"predictions_{split}.jsonl")}
        for run in runs
    ]
    shared = set.intersection(*(set(d) for d in per_run))
    scores = {i: (float(np.mean([d[i][0] for d in per_run])), per_run[0][i][1]) for i in shared}
    return runs, scores


def paired_bootstrap(diff: np.ndarray, n_boot: int, rng: np.random.Generator) -> tuple[float, float, float]:
    """Returns (95% CI low, 95% CI high, two-sided p-value) for the mean of `diff`."""
    boot = diff[rng.integers(0, len(diff), size=(n_boot, len(diff)))].mean(axis=1)
    low, high = np.percentile(boot, [2.5, 97.5])
    p = min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean()))
    return float(low), float(high), float(p)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_a", help="run name or pattern (quote patterns: \"S1_*_s*\")")
    ap.add_argument("run_b", help="run name or pattern to compare against")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--n_boot", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--by_category", action="store_true", help="also test each Dolly category (small n: wide intervals)")
    ap.add_argument("--results_dir", default=str(RESULTS_DIR))
    args = ap.parse_args()

    results_dir = Path(args.results_dir)
    runs_a, a = load_side(args.run_a, args.split, results_dir)
    runs_b, b = load_side(args.run_b, args.split, results_dir)
    ids = sorted(set(a) & set(b), key=str)
    if len(ids) < len(a) or len(ids) < len(b):
        print(f"WARNING: only {len(ids)} examples are shared by both sides (A has {len(a)}, B has {len(b)}).")

    rng = np.random.default_rng(args.seed)
    print(f"A = {', '.join(runs_a)}")
    print(f"B = {', '.join(runs_b)}")
    print(f"split={args.split} | paired bootstrap over examples, {args.n_boot} resamples\n")
    print(f"{'subset':<24} {'n':>4} {'A':>7} {'B':>7} {'A-B':>7}   {'95% CI':<17} {'p':>6}")

    groups = [("ALL", ids)]
    if args.by_category:
        cats = sorted({a[i][1] for i in ids})
        groups += [(c, [i for i in ids if a[i][1] == c]) for c in cats]
    for name, subset in groups:
        sa = np.array([a[i][0] for i in subset])
        sb = np.array([b[i][0] for i in subset])
        low, high, p = paired_bootstrap(sa - sb, args.n_boot, rng)
        mark = "*" if (low > 0 or high < 0) else " "
        p_text = "<0.001" if p < 0.001 else f"{p:.3f}"
        print(
            f"{name:<24} {len(subset):>4} {sa.mean():7.2f} {sb.mean():7.2f} {sa.mean() - sb.mean():+7.2f}"
            f"   [{low:+6.2f}, {high:+6.2f}] {p_text:>6} {mark}"
        )
    print("\n* = 95% interval excludes 0 (significant at the 5% level).")
    if args.by_category:
        print(
            f"The category rows are {len(groups) - 1} separate tests; expect about 1 in 20 to look "
            "significant by chance, so don't build a claim on a single category."
        )


if __name__ == "__main__":
    main()
