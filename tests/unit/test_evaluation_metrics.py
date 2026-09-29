import json
from pathlib import Path

import pytest
from PIL import Image

from src.evaluation.metrics import (
    calculate_recall_at_k,
    evaluate,
    load_findings,
    load_ground_truth_ids,
    review_budget_curve,
    save_text_report,
)
from src.evaluation.plots import plot_review_budget_curve

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures/qa_engine"
FINDINGS_PATH = FIXTURES / "sample_final_findings.json"
GROUND_TRUTH_PATH = FIXTURES / "sample_error_ground_truth.json"


def test_recall_at_k_uses_rank_order_and_unique_ids():
    findings = [
        {"injected_error_id": "ERR_A"},
        {"injected_error_id": "ERR_A"},
        {"injected_error_id": "NOT_IN_GROUND_TRUTH"},
        {"injected_error_id": "ERR_B"},
    ]
    ground_truth_ids = {"ERR_A", "ERR_B", "ERR_C"}

    assert calculate_recall_at_k(findings, ground_truth_ids, 1) == pytest.approx(1 / 3)
    assert calculate_recall_at_k(findings, ground_truth_ids, 3) == pytest.approx(1 / 3)
    assert calculate_recall_at_k(findings, ground_truth_ids, 100) == pytest.approx(2 / 3)


def test_review_budget_curve_is_cumulative():
    findings = [
        {"injected_error_id": None},
        {"injected_error_id": "ERR_A"},
        {"injected_error_id": "ERR_B"},
    ]

    points = review_budget_curve(findings, {"ERR_A", "ERR_B"})

    assert [point.budget for point in points] == [0, 1, 2, 3]
    assert [point.retrieved_errors for point in points] == [0, 0, 1, 2]
    assert [point.recall for point in points] == [0.0, 0.0, 0.5, 1.0]


def test_fixture_contract_and_evaluation_result():
    findings = load_findings(FINDINGS_PATH)
    ground_truth_ids = load_ground_truth_ids(GROUND_TRUTH_PATH)

    result = evaluate(findings, ground_truth_ids, budget=4)

    assert result.total_findings == 7
    assert result.total_ground_truth_errors == 4
    assert result.retrieved_at_budget == 4
    assert result.recall_at_budget == 1.0
    assert result.maximum_recall == 1.0


def test_duplicate_ground_truth_ids_are_rejected(tmp_path):
    path = tmp_path / "ground_truth.json"
    path.write_text(
        json.dumps(
            {
                "errors": [
                    {"injected_error_id": "ERR_A"},
                    {"injected_error_id": "ERR_A"},
                ]
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="bị trùng"):
        load_ground_truth_ids(path)


def test_report_and_plot_are_created(tmp_path):
    findings = load_findings(FINDINGS_PATH)
    ground_truth_ids = load_ground_truth_ids(GROUND_TRUTH_PATH)
    result = evaluate(findings, ground_truth_ids, budget=4)

    report_path = save_text_report(
        result,
        tmp_path / "evaluation_report.txt",
        FINDINGS_PATH,
        GROUND_TRUTH_PATH,
    )
    plot_path = plot_review_budget_curve(
        result.curve,
        tmp_path / "budget_curve.png",
        highlight_budget=4,
    )

    assert "Recall@4" in report_path.read_text(encoding="utf-8")
    with Image.open(plot_path) as image:
        assert image.format == "PNG"
        assert image.width > 1000
        assert image.height > 600
