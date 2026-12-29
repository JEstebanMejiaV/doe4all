"""doe4all: design and analysis of experiments and observational studies."""

from doe4all.analysis import anova_oneway, factorial_effects
from doe4all.design import (
    box_behnken,
    central_composite,
    fractional_factorial,
    full_factorial,
    latin_square,
    randomize,
    randomized_block,
)
from doe4all.observational import (
    ate_ipw,
    balance_table,
    match_nearest,
    propensity_scores,
    standardized_mean_difference,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "anova_oneway",
    "ate_ipw",
    "balance_table",
    "box_behnken",
    "central_composite",
    "factorial_effects",
    "fractional_factorial",
    "full_factorial",
    "latin_square",
    "match_nearest",
    "propensity_scores",
    "randomize",
    "randomized_block",
    "standardized_mean_difference",
]
