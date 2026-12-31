import doe4all as doe


def test_diagnosis_exports_are_available():
    public_names = (
        "AuditReport",
        "DiagnosticIssue",
        "DesignHypothesis",
        "DesignRecognition",
        "ExperimentAudit",
        "FitAuditReport",
        "audit_experiment",
        "audit_fit",
        "compare_models_by_unit",
        "compare_plan_execution",
        "diagnose_design",
        "experiment_audit",
        "recognize_design",
        "sensitivity_analysis",
        "simulate_process_diagnostics",
        "DecisionRule",
        "ExperimentDiagnosis",
        "InterpretationClaim",
        "InterpretationResult",
        "conclusion",
        "diagnose",
        "diagnose_experiment",
        "interpret",
        "interpret_analysis",
        "interpret_model",
    )
    assert all(hasattr(doe, name) for name in public_names)
