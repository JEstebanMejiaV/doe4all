"""Contracts for the public Professional documentation route."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "professional.md"
LIMITATIONS = ROOT / "docs" / "limitations.md"
MKDOCS = ROOT / "mkdocs.yml"


def test_professional_guide_documents_the_complete_review_path() -> None:
    text = DOC.read_text(encoding="utf-8")
    required_sections = (
        "## Audience",
        "## Inputs",
        "## Outputs",
        "## Assumptions and unit definitions",
        "## Limitations",
        "## Next step",
        "`StudySpec`",
        "`diagnose_experiment`",
        "doe.audit_fit",
        "doe.build_report",
        "doe.cross_validate_by_unit",
        "missing_experimental_unit",
        "randomized_by",
    )
    assert all(section in text for section in required_sections)
    assert "does not infer randomization from row order" in text
    assert "new independent units" in text


def test_limitations_page_holds_the_full_randomization_unit_statement() -> None:
    limitations = LIMITATIONS.read_text(encoding="utf-8")
    flat = " ".join(limitations.split())
    assert "## Units and randomization" in limitations
    assert (
        "does not infer randomization, independence or an experimental unit from row "
        "order, a row number or a unique run number"
    ) in flat
    assert "The **experimental unit** is the smallest unit" in flat
    assert "The **assignment unit** is the unit at which a factor was assigned" in flat
    assert "`randomized_by`" in limitations
    assert "Repeated readings are not independent replicates" in flat
    assert "A missing experimental unit is a data-quality blocker" in flat

    professional = DOC.read_text(encoding="utf-8")
    assert "(limitations.md#units-and-randomization)" in professional
    assert "(limitations.md)" in professional


def test_professional_guide_is_in_the_professional_navigation() -> None:
    navigation = MKDOCS.read_text(encoding="utf-8")
    assert "- End-to-end workflow: professional.md" in navigation
