import json
from pathlib import Path

import pytest
from matplotlib import pyplot as plt
from matplotlib.figure import Figure
from PIL import Image

from src.evaluation.metrics import (
    BudgetPoint,
    calculate_metrics_at_k,
    calculate_recall_at_k,
    evaluate,
    load_findings,
    load_ground_truth_ids,
    review_budget_curve,
    save_text_report,
    select_budget_point,
)
from src.evaluation.plots import (
    plot_confusion_matrices,
    plot_review_budget_curve,
)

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


def test_precision_recall_and_confusion_matrix_at_k_include_missing_errors():
    findings = [
        {"injected_error_id": "ERR_A"},
        {"injected_error_id": None},
        {"injected_error_id": "ERR_B"},
        {"injected_error_id": None},
    ]
    ground_truth_ids = {"ERR_A", "ERR_B", "ERR_MISSING"}

    metrics = calculate_metrics_at_k(findings, ground_truth_ids, k=2)

    assert metrics.reviewed_findings == 2
    assert metrics.true_positive == 1
    assert metrics.false_positive == 1
    assert metrics.false_negative == 2
    assert metrics.true_negative == 1
    assert metrics.precision == 0.5
    assert metrics.recall == pytest.approx(1 / 3)


def test_metrics_at_k_reject_empty_ground_truth():
    with pytest.raises(ValueError, match="ground_truth_ids không được rỗng"):
        calculate_metrics_at_k([], set(), k=100)


def test_metrics_at_k_accepts_empty_findings():
    metrics = calculate_metrics_at_k([], {"ERR_A", "ERR_B"}, k=100)

    assert metrics.reviewed_findings == 0
    assert metrics.true_positive == 0
    assert metrics.false_positive == 0
    assert metrics.false_negative == 2
    assert metrics.true_negative == 0
    assert metrics.precision == 0.0
    assert metrics.recall == 0.0


def test_fixture_contract_and_evaluation_result():
    findings = load_findings(FINDINGS_PATH)
    ground_truth_ids = load_ground_truth_ids(GROUND_TRUTH_PATH)

    result = evaluate(findings, ground_truth_ids, budget=4)

    assert result.total_findings == 7
    assert result.total_ground_truth_errors == 4
    assert result.retrieved_at_budget == 4
    assert result.recall_at_budget == 1.0
    assert result.maximum_recall == 1.0


def test_empty_findings_return_zero_recall_without_index_error():
    result = evaluate([], {"ERR_A", "ERR_B"}, budget=100)

    assert result.reviewed_findings == 0
    assert result.retrieved_at_budget == 0
    assert result.recall_at_budget == 0.0
    assert result.maximum_recall == 0.0
    assert result.curve == (BudgetPoint(budget=0, retrieved_errors=0, recall=0.0),)


def test_select_budget_point_supports_sparse_unordered_curves():
    points = [
        BudgetPoint(budget=80, retrieved_errors=3, recall=0.75),
        BudgetPoint(budget=0, retrieved_errors=0, recall=0.0),
        BudgetPoint(budget=25, retrieved_errors=1, recall=0.25),
    ]

    assert select_budget_point(points, 50).budget == 25
    assert select_budget_point(points, 100).budget == 80
    assert select_budget_point(points, 0).budget == 0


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
    cutoff_metrics = (
        calculate_metrics_at_k(findings, ground_truth_ids, 2),
        calculate_metrics_at_k(findings, ground_truth_ids, 4),
    )

    report_path = save_text_report(
        result,
        tmp_path / "evaluation_report.txt",
        FINDINGS_PATH,
        GROUND_TRUTH_PATH,
        cutoff_metrics,
    )
    plot_path = plot_review_budget_curve(
        result.curve,
        tmp_path / "budget_curve.png",
        highlight_budget=4,
    )
    confusion_path = plot_confusion_matrices(
        cutoff_metrics,
        tmp_path / "confusion_matrix.png",
    )

    assert "Recall@4" in report_path.read_text(encoding="utf-8")
    assert "Precision" in report_path.read_text(encoding="utf-8")
    with Image.open(plot_path) as image:
        assert image.format == "PNG"
        assert image.width > 1000
        assert image.height > 600
    with Image.open(confusion_path) as image:
        assert image.format == "PNG"
        assert image.width > 1500
        assert image.height > 600


def test_confusion_matrix_closes_figure_when_save_fails(tmp_path, monkeypatch):
    metrics = calculate_metrics_at_k(
        [{"injected_error_id": "ERR_A"}],
        {"ERR_A"},
        k=1,
    )
    figures_before = set(plt.get_fignums())

    def fail_to_save(*args, **kwargs):
        raise RuntimeError("simulated save failure")

    monkeypatch.setattr(Figure, "savefig", fail_to_save)

    with pytest.raises(RuntimeError, match="simulated save failure"):
        plot_confusion_matrices([metrics], tmp_path / "confusion_matrix.png")

    assert set(plt.get_fignums()) == figures_before
