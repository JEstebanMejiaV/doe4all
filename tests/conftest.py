"""Test configuration.

Hypothesis profiles:

* ``dev`` (default): 25 examples per property, for a fast local loop.
* ``ci``: 100 examples per property. Select it with ``HYPOTHESIS_PROFILE=ci``.

Slow tests carry ``@pytest.mark.slow`` and are skipped unless ``--runslow`` is
given or the ``RUN_SLOW`` environment variable is set (CI does both).
"""

import os

import pytest
from hypothesis import HealthCheck, settings

_COMMON = dict(
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)
settings.register_profile("dev", max_examples=25, **_COMMON)
settings.register_profile("ci", max_examples=100, **_COMMON)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "dev"))


def pytest_addoption(parser):
    parser.addoption(
        "--runslow", action="store_true", default=False, help="run tests marked slow"
    )


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: slow test, run with --runslow or in CI")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--runslow") or os.environ.get("RUN_SLOW"):
        return
    skip = pytest.mark.skip(reason="slow test; use --runslow or set RUN_SLOW=1")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)
