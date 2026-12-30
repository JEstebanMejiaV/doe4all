"""Easy-to-use functions for small everyday experiments.

Give the module ordinary lists and dictionaries. It returns a short answer in
plain English, so you can compare ideas without learning statistical terms.

Example:

    >>> from doe4all.personal import compare_options
    >>> answer = compare_options(
    ...     {"coffee": [7, 8, 6, 7], "tea": [5, 6, 5, 6]}
    ... )
    >>> "coffee" in answer
    True

For more advanced workflows, the implementation modules remain available for
internal use, but they are deliberately not part of this beginner-facing API.
"""

from __future__ import annotations

from .simple import (
    compare_before_after,
    compare_options,
    compare_settings,
    how_many_trials,
)

__all__ = [
    "compare_before_after",
    "compare_options",
    "compare_settings",
    "how_many_trials",
]
