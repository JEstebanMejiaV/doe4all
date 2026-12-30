"""Everyday experiments in plain English.

``doe4all.personal`` lets you plan a small experiment, record what happened and
get an answer without statistical vocabulary. A complete example, comparing two
ways of making coffee (the planning and analysis functions arrive in later
releases of this module)::

    import doe4all.personal as me

    plan = me.plan_comparison(["French press", "drip"], times=5, seed=1)
    print(plan)                      # instructions, then the run sheet

    plan.record([7, 6, 8, 5, 7, 6, 5, 8, 6, 7])   # in run sheet order
    verdict = plan.analyze(goal="higher")
    print(verdict)                   # answer, confidence, small table
    verdict.details                  # the technical side, if you are curious
"""

from __future__ import annotations

from doe4all.personal.plans import (
    Plan,
    load_plan,
    plan_before_after,
    plan_combinations,
    plan_comparison,
)
from doe4all.personal.sizing import Suggestion, how_many_trials

# Later tasks add: analyze_results, Verdict (here and in doe4all/__init__.py).
__all__ = [
    "Plan",
    "Suggestion",
    "how_many_trials",
    "load_plan",
    "plan_before_after",
    "plan_combinations",
    "plan_comparison",
]
