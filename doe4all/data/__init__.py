"""Small, documented datasets used by examples and report tests.

Every case carries its table metadata instead of hiding provenance in a
notebook.  ``load_case`` returns a copy of the table, while ``case_study``
returns the complete :class:`CaseStudy` record.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CaseStudy:
    """A reproducible table plus dictionary, provenance and expected result."""

    name: str
    domain: str
    description: str
    data: pd.DataFrame
    dictionary: pd.DataFrame
    response: str
    factors: tuple[str, ...]
    units: Mapping[str, str]
    provenance: str
    license: str
    expected_result: str
    simulated: bool
    seed: int | None = None
    source_url: str | None = None

    @property
    def metadata(self) -> dict[str, Any]:
        """JSON-friendly metadata without copying the observation table."""
        return {
            "name": self.name,
            "domain": self.domain,
            "description": self.description,
            "response": self.response,
            "factors": list(self.factors),
            "units": dict(self.units),
            "provenance": self.provenance,
            "license": self.license,
            "expected_result": self.expected_result,
            "simulated": self.simulated,
            "seed": self.seed,
            "source_url": self.source_url,
            "n_rows": len(self.data),
        }

    def table(self) -> pd.DataFrame:
        """Return an editable copy of the case table."""
        return self.data.copy()

    def data_dictionary(self) -> pd.DataFrame:
        """Return the column dictionary."""
        return self.dictionary.copy()

    def to_dict(self) -> dict[str, Any]:
        """Return metadata and the dictionary for catalogs and reports."""
        payload = dict(self.metadata)
        payload["dictionary"] = self.dictionary.to_dict(orient="records")
        return payload


def _process() -> CaseStudy:
    rng = np.random.default_rng(1)
    rows: list[dict[str, Any]] = []
    means = {(150, 10): 50.0, (180, 10): 58.0, (150, 20): 62.0, (180, 20): 54.0}
    order = 0
    # The order is a documented pseudo-random run order generated with seed 7.
    for temperature, pressure in [
        (150, 10),
        (180, 10),
        (180, 20),
        (150, 20),
        (150, 20),
        (180, 10),
        (150, 10),
        (180, 20),
        (180, 20),
        (150, 10),
        (150, 20),
        (180, 10),
    ]:
        order += 1
        replicate = (
            sum(
                1
                for row in rows
                if row["temperature"] == temperature and row["pressure"] == pressure
            )
            + 1
        )
        rows.append(
            {
                "run": order,
                "part": order,
                "temperature": temperature,
                "pressure": pressure,
                "replicate": replicate,
                "strength": means[(temperature, pressure)] + float(rng.normal()),
            }
        )
    table = pd.DataFrame(rows)
    dictionary = pd.DataFrame(
        [
            ("run", "execution order", "randomized order", "index", "integer"),
            (
                "part",
                "experimental unit",
                "independent molded part",
                "identifier",
                "integer",
            ),
            ("temperature", "factor", "molding temperature", "°C", "integer"),
            ("pressure", "factor", "molding pressure", "bar", "integer"),
            (
                "replicate",
                "design metadata",
                "replicate within cell",
                "count",
                "integer",
            ),
            ("strength", "response", "part strength", "MPa", "float"),
        ],
        columns=["column", "role", "description", "units", "dtype"],
    )
    return CaseStudy(
        name="process",
        domain="process",
        description="Two-factor molding experiment with 12 independent parts.",
        data=table,
        dictionary=dictionary,
        response="strength",
        factors=("temperature", "pressure"),
        units={"temperature": "°C", "pressure": "bar", "strength": "MPa"},
        provenance="Simulated from fixed cell means and Gaussian measurement noise.",
        license="MIT, generated example data",
        expected_result="The temperature effect averages near zero, but the interaction is about +8 MPa at low pressure and -8 MPa at high pressure.",
        simulated=True,
        seed=1,
    )


def _field() -> CaseStudy:
    rng = np.random.default_rng(13)
    rows = []
    for block in range(1, 5):
        for treatment, effect in (("standard", 0.0), ("new", 7.0)):
            rows.append(
                {
                    "plot": f"{block}-{treatment}",
                    "block": block,
                    "treatment": treatment,
                    "rain_mm": [420, 510, 460, 550][block - 1],
                    "yield_kg": 80 + block * 2 + effect + float(rng.normal(scale=2.0)),
                }
            )
    table = pd.DataFrame(rows)
    dictionary = pd.DataFrame(
        [
            (
                "plot",
                "experimental unit",
                "field plot identifier",
                "identifier",
                "string",
            ),
            ("block", "block", "field block", "identifier", "integer"),
            ("treatment", "factor", "fertilizer program", "category", "string"),
            ("rain_mm", "covariate", "rainfall during the trial", "mm", "float"),
            ("yield_kg", "response", "harvest mass", "kg", "float"),
        ],
        columns=["column", "role", "description", "units", "dtype"],
    )
    return CaseStudy(
        name="field",
        domain="field",
        description="Blocked field trial with eight simulated plots.",
        data=table,
        dictionary=dictionary,
        response="yield_kg",
        factors=("treatment",),
        units={"rain_mm": "mm", "yield_kg": "kg"},
        provenance="Simulated blocked field observations with seed 13.",
        license="MIT, generated example data",
        expected_result="The new fertilizer has a positive yield effect of roughly 7 kg after accounting for blocks.",
        simulated=True,
        seed=13,
    )


def _digital_product() -> CaseStudy:
    rng = np.random.default_rng(21)
    rows = []
    for user in range(1, 25):
        variant = "new" if user % 2 else "control"
        converted = bool(rng.random() < (0.28 if variant == "new" else 0.20))
        rows.append(
            {
                "user": user,
                "variant": variant,
                "device": "mobile" if user % 3 else "desktop",
                "converted": converted,
            }
        )
    table = pd.DataFrame(rows)
    dictionary = pd.DataFrame(
        [
            (
                "user",
                "experimental unit",
                "anonymous user identifier",
                "identifier",
                "integer",
            ),
            ("variant", "factor", "product experience", "category", "string"),
            (
                "device",
                "stratification",
                "device family at assignment",
                "category",
                "string",
            ),
            (
                "converted",
                "response",
                "purchase within seven days",
                "yes/no",
                "boolean",
            ),
        ],
        columns=["column", "role", "description", "units", "dtype"],
    )
    return CaseStudy(
        name="digital_product",
        domain="digital product",
        description="Binary conversion experiment for a product-page change.",
        data=table,
        dictionary=dictionary,
        response="converted",
        factors=("variant",),
        units={"converted": "proportion"},
        provenance="Simulated product experiment with a preserved random seed.",
        license="MIT, generated example data",
        expected_result="The example is for testing the complete binary workflow; it is not evidence about a deployed product.",
        simulated=True,
        seed=21,
    )


def _iris_real() -> CaseStudy:
    # A public, authorized subset of Fisher's Iris data.  Values are the first
    # twelve rows of the UCI/R dataset and are included to exercise a real-data
    # import without adding scikit-learn as a runtime dependency.
    table = pd.DataFrame(
        [
            (5.1, 3.5, 1.4, 0.2, "setosa"),
            (4.9, 3.0, 1.4, 0.2, "setosa"),
            (4.7, 3.2, 1.3, 0.2, "setosa"),
            (4.6, 3.1, 1.5, 0.2, "setosa"),
            (5.0, 3.6, 1.4, 0.2, "setosa"),
            (5.4, 3.9, 1.7, 0.4, "setosa"),
            (4.6, 3.4, 1.4, 0.3, "setosa"),
            (5.0, 3.4, 1.5, 0.2, "setosa"),
            (4.4, 2.9, 1.4, 0.2, "setosa"),
            (4.9, 3.1, 1.5, 0.1, "setosa"),
            (5.4, 3.7, 1.5, 0.2, "setosa"),
            (4.8, 3.4, 1.6, 0.2, "setosa"),
        ],
        columns=[
            "sepal_length",
            "sepal_width",
            "petal_length",
            "petal_width",
            "species",
        ],
    )
    dictionary = pd.DataFrame(
        [
            (
                column,
                "measurement" if column != "species" else "response",
                column.replace("_", " "),
                "cm" if column != "species" else "category",
                str(table[column].dtype),
            )
            for column in table.columns
        ],
        columns=["column", "role", "description", "units", "dtype"],
    )
    return CaseStudy(
        name="iris_real",
        domain="authorized real data",
        description="Public Fisher Iris observations, included as a small real-data verification case.",
        data=table,
        dictionary=dictionary,
        response="species",
        factors=("sepal_length", "sepal_width", "petal_length", "petal_width"),
        units={
            "sepal_length": "cm",
            "sepal_width": "cm",
            "petal_length": "cm",
            "petal_width": "cm",
        },
        provenance="UCI Machine Learning Repository, Iris dataset, public subset.",
        license="CC BY 4.0",
        expected_result="All rows in this subset are setosa; use it to verify provenance and import handling, not to estimate species differences.",
        simulated=False,
        source_url="https://archive.ics.uci.edu/dataset/53/iris",
    )


_CASES = {
    case.name: case for case in (_process(), _field(), _digital_product(), _iris_real())
}


def list_cases() -> tuple[str, ...]:
    """List the available process, field, product and real-data cases."""
    return tuple(_CASES)


def case_study(name: str) -> CaseStudy:
    """Return a complete case record by name."""
    try:
        return _CASES[str(name)]
    except KeyError as exc:
        raise KeyError(f"unknown case {name!r}; choose from {list_cases()}") from exc


def load_case(name: str) -> pd.DataFrame:
    """Load a copy of one documented case table."""
    return case_study(name).table()


def case_metadata(name: str) -> dict[str, Any]:
    """Return provenance, license, units, seed and expected result."""
    return case_study(name).metadata


def case_dictionary(name: str) -> pd.DataFrame:
    """Return the data dictionary for a documented case."""
    return case_study(name).data_dictionary()


def cases() -> dict[str, CaseStudy]:
    """Return the catalog of case records."""
    return dict(_CASES)


__all__ = [
    "CaseStudy",
    "list_cases",
    "case_study",
    "load_case",
    "case_metadata",
    "case_dictionary",
    "cases",
]
