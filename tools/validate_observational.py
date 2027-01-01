"""Reproduce case 07 coverage. Run from the project root with python -m tools.validate_observational."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import doe4all as doe
from doe4all.observational import _ess, _support_mask

SCENARIOS = ("overlap", "hidden", "missing", "no_support")


def replicate(args):
    scenario, seed, n = args
    data = doe.simulate_adoption(n, scenario=scenario, seed=seed, balanced=False)
    # Complete cases identify the original population only under this MCAR generator.
    data = data.dropna(subset=["output"])
    t = data.adopted.to_numpy()
    x = data[["experience"]]
    y = data.output.to_numpy()
    if scenario == "no_support":
        # Known structural assignment, diagnosed before attempting any fit.
        if not _support_mask(t.astype(float), t).any():
            return []
        raise RuntimeError("deterministic adoption unexpectedly has overlap")
    rows = []
    for target in ("ATE", "ATT"):
        fit = doe.ipw_effect(y, x, t, target=target)
        assert _support_mask(fit.scores, t).all()
        rows.append(
            (
                fit.estimate,
                *fit.ci,
                _ess(fit.weights[t == 1]),
                _ess(fit.weights[t == 0]),
            )
        )
    aug = doe.crossfit_aipw(y, x, t, n_folds=2, seed=seed)
    rows.append(
        (aug.estimate, *aug.ci, _ess(aug.weights[t == 1]), _ess(aug.weights[t == 0]))
    )
    pairs = doe.match_nearest(fit.scores, t, caliper=0.02)
    counts = np.bincount(pairs.control_idx, minlength=len(t))
    rows.append(
        (
            (y[pairs.treated_idx] - y[pairs.control_idx]).mean(),
            np.nan,
            np.nan,
            len(pairs),
            _ess(counts),
        )
    )
    return rows


def validate(reps=10000, n=1000, seed=807, workers=1):
    if reps < 2:
        raise ValueError("at least two repetitions required")
    rng = np.random.default_rng(seed)
    summary = []
    for scenario in SCENARIOS:
        tasks = [(scenario, int(s), n) for s in rng.integers(0, 2**63 - 1, reps)]
        if workers > 1:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                runs = list(pool.map(replicate, tasks, chunksize=50))
        else:
            runs = list(map(replicate, tasks))
        valid = np.asarray([r for r in runs if r])
        for i, (method, target) in enumerate(
            [("IPW", "ATE"), ("IPW", "ATT"), ("AIPW", "ATE"), ("matching", "ATT")]
        ):
            truth = (
                4.0 if target == "ATE" else (6.0 if scenario == "no_support" else 5.2)
            )
            row = dict(
                scenario=scenario,
                method=method,
                target=target,
                truth=truth,
                reps=reps,
                estimated=len(valid),
                stopped=reps - len(valid),
            )
            if len(valid):
                est, low, high, ess1, ess0 = valid[:, i].T
                coverage = (
                    ((low <= truth) & (truth <= high)).mean()
                    if method != "matching"
                    else np.nan
                )
                row.update(
                    bias=est.mean() - truth,
                    mc_se_bias=est.std(ddof=1) / np.sqrt(len(est)),
                    coverage=coverage,
                    mc_se_coverage=np.sqrt(coverage * (1 - coverage) / len(est)),
                    ess_treated=ess1.mean(),
                    ess_control=ess0.mean(),
                )
            summary.append(row)
    return pd.DataFrame(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=10000)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    frame = validate(reps=args.reps, workers=args.workers)
    print(frame.to_string(index=False))
    if args.output:
        frame.to_csv(args.output, index=False, float_format="%.8g")
