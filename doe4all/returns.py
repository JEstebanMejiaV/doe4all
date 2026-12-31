"""Investment risk and information value."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from doe4all._validate import check_int
from doe4all.economics import PlanComparison, _nonnegative


def investment_analysis(
    comparison: PlanComparison,
    *,
    prior_benefit: float,
    discount_rate: float = 0,
    implementation_cost: float = 0,
    opportunity_cost: float = 0,
    false_positive_cost: float = 0,
    false_negative_cost: float = 0,
) -> pd.DataFrame:
    """Discount returns and value a binary study signal under a two-state prior.

    A positive signal is a significant improvement. Use the simulated null
    and one non-null scenario at a time. Gross margins arrive at period end.
    All costs are present values. Extra error penalties must exclude forgone
    margins already reflected in the decision. EVSI optimizes rollout after
    either signal and excludes study and delay costs. Expected NPV follows
    the predeclared policy of rolling out on positive signals only.
    """
    if _nonnegative("prior_benefit", prior_benefit) > 1:
        raise ValueError("prior_benefit cannot exceed one")
    for k, v in (
        ("discount_rate", discount_rate),
        ("implementation_cost", implementation_cost),
        ("opportunity_cost", opportunity_cost),
        ("false_positive_cost", false_positive_cost),
        ("false_negative_cost", false_negative_cost),
    ):
        _nonnegative(k, v)
    benefit = comparison.assumptions["benefit"]
    sims = comparison.simulations
    if not benefit or sims.empty:
        raise ValueError("supply UnitBenefit and simulate affordable plans")
    if not float(benefit["horizon"]).is_integer():
        raise ValueError("horizon must be whole periods")
    periods = check_int("horizon", int(benefit["horizon"]), 1)
    cash = benefit["margin_per_unit"] * benefit["volume"]
    pv = cash * (
        periods
        if not discount_rate
        else -math.expm1(-periods * math.log1p(discount_rate)) / discount_rate
    )
    prior = prior_benefit
    # State order is real improvement, null. Entries are payoffs before research.
    adopt = np.array(
        [pv - implementation_cost, -implementation_cost - false_positive_cost]
    )
    hold = np.array([-false_negative_cost, 0.0])
    weights = np.array([prior, 1 - prior])
    baseline = max(weights @ adopt, weights @ hold)
    perfect = weights @ np.maximum(adopt, hold)
    rows = []
    for n, group in sims.groupby("runs"):
        null = group.loc[group.scenario == "null", "positive_rate"].item()
        for r in group[group.scenario != "null"].itertuples():
            signal = np.array([r.positive_rate, null])
            if not np.isfinite(signal).all():
                raise ValueError(f"undefined signal rate for {n} runs in {r.scenario}")
            yes = weights * signal
            no = weights * (1 - signal)
            study = r.total_cost + opportunity_cost
            expected = yes @ adopt + no @ hold - study
            investment = study + yes.sum() * implementation_cost
            evsi = max(yes @ adopt, yes @ hold) + max(no @ adopt, no @ hold) - baseline
            positive_npv = yes @ (adopt > study) + no @ (hold > study)
            upfront = (
                investment + yes[1] * false_positive_cost + no[0] * false_negative_cost
            )
            flow = yes[0] * cash
            payback = math.inf
            if upfront == 0:
                payback = 0.0
            elif expected >= 0 and flow > 0:
                if discount_rate:
                    payback = -math.log1p(-upfront * discount_rate / flow) / math.log1p(
                        discount_rate
                    )
                else:
                    payback = upfront / flow
            rows.append(
                dict(
                    runs=n,
                    scenario=r.scenario,
                    prior_benefit=prior,
                    discount_rate=discount_rate,
                    discounted_benefit=pv,
                    study_cost=r.total_cost,
                    opportunity_cost=opportunity_cost,
                    expected_implementation_cost=yes.sum() * implementation_cost,
                    expected_false_positive_cost=yes[1] * false_positive_cost,
                    expected_false_negative_cost=no[0] * false_negative_cost,
                    expected_npv=expected,
                    roi=expected / investment if investment else np.nan,
                    payback_periods=payback,
                    probability_positive_npv=positive_npv,
                    value_without_study=baseline,
                    evsi=max(0.0, evsi),
                    evpi=perfect - baseline,
                    net_value_of_information=evsi - study,
                    adopt_if_positive=bool(yes @ adopt > yes @ hold),
                    adopt_if_negative=bool(no @ adopt > no @ hold),
                )
            )
    return pd.DataFrame(rows)
