import pandas as pd
import pytest

from doe4all.sequential import BayesianResult, bayesian_decision


@pytest.fixture
def conversion_data():
    return pd.DataFrame(
        {
            "unit_id": [1, 2, 3, 4, 5, 6],
            "variant": ["control", "control", "new", "new", "new", "new"],
            "converted": [0, 1, 1, 1, 0, 1],
        }
    )


def test_calibration_metadata_is_retained_and_controls_scope(conversion_data):
    calibration = {
        "calibrated": True,
        "simulation_id": "simulation-v2",
        "jointly_calibrated": True,
    }

    result = bayesian_decision(
        conversion_data,
        response="converted",
        variant="variant",
        control="control",
        priors={"control": (1, 1), "new": (1, 1)},
        threshold=0.05,
        unit="unit_id",
        stopping_rule="posterior_probability",
        calibration_id="simulation-v2",
        calibration_result=calibration,
    )

    assert isinstance(result, BayesianResult)
    assert result.status == "confirmatory"
    assert result.calibration_status == "calibrated"
    assert result.calibration_result == calibration
    assert result.stopping_error_controlled
    assert result.stopping_metadata == {
        "rule": "posterior_probability",
        "calibration_id": "simulation-v2",
        "calibration_result": calibration,
        "calibration_status": "calibrated",
        "error_controlled": True,
        "scope_status": "confirmatory",
    }
    serialized = result.to_dict()
    assert serialized["calibration_result"] == calibration
    assert serialized["calibration_status"] == "calibrated"
    assert serialized["stopping_metadata"]["error_controlled"] is True


def test_negative_calibration_metadata_forces_exploratory_scope(conversion_data):
    result = bayesian_decision(
        conversion_data,
        response="converted",
        variant="variant",
        control="control",
        priors={"control": (1, 1), "new": (1, 1)},
        threshold=0.05,
        unit="unit_id",
        stopping_rule="posterior_probability",
        calibration_id="stale-calibration-id",
        calibration_result={"calibrated": False, "status": "failed"},
    )

    assert result.status == "exploratory"
    assert not result.error_controlled
    assert not result.stopping_error_controlled
    assert result.calibration_status == "uncalibrated"
    assert any("not been calibrated" in reason for reason in result.exploratory_reasons)

    with pytest.raises(ValueError, match="not been calibrated"):
        bayesian_decision(
            conversion_data,
            response="converted",
            variant="variant",
            control="control",
            priors={"control": (1, 1), "new": (1, 1)},
            threshold=0.05,
            unit="unit_id",
            stopping_rule="posterior_probability",
            calibration_id="stale-calibration-id",
            calibration_result={"calibrated": False},
            allow_exploratory=False,
        )


def test_multiple_variant_stopping_requires_joint_calibration(conversion_data):
    data = pd.concat(
        [
            conversion_data,
            pd.DataFrame(
                {
                    "unit_id": [7, 8],
                    "variant": ["other", "other"],
                    "converted": [0, 1],
                }
            ),
        ],
        ignore_index=True,
    )

    result = bayesian_decision(
        data,
        response="converted",
        variant="variant",
        control="control",
        priors={"control": (1, 1), "new": (1, 1), "other": (1, 1)},
        threshold=0.05,
        unit="unit_id",
        stopping_rule="posterior_probability",
        calibration_id="single-contrast-v1",
        calibration_result={"calibrated": True},
    )

    assert result.status == "exploratory"
    assert not result.stopping_error_controlled
    assert any("jointly calibrated" in reason for reason in result.exploratory_reasons)
