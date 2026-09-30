"""Compute Recall@K and the review-budget curve from static JSON files.

The order of ``findings`` in ``final_findings.json`` is treated as the ranking.
An injected error is retrieved when a finding's ``injected_error_id`` matches an
ID in ``error_ground_truth.json``. Repeated IDs count at most once.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FINDINGS_PATH = PROJECT_ROOT / "data/qa_results/final_findings.json"
DEFAULT_GROUND_TRUTH_PATH = PROJECT_ROOT / "data/error_injected/error_ground_truth.json"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "eval/results/evaluation_report.txt"
DEFAULT_PLOT_PATH = PROJECT_ROOT / "eval/results/budget_curve.png"
DEFAULT_CONFUSION_PLOT_PATH = PROJECT_ROOT / "eval/results/confusion_matrix.png"


@dataclass(frozen=True)
class BudgetPoint:
    """Recall reached after reviewing ``budget`` ranked findings."""

    budget: int
    retrieved_errors: int
    recall: float


@dataclass(frozen=True)
class EvaluationResult:
    """Summary metrics and curve data for one ranked findings file."""

    requested_budget: int
    reviewed_findings: int
    total_findings: int
    total_ground_truth_errors: int
    retrieved_at_budget: int
    recall_at_budget: float
    total_retrieved_errors: int
    maximum_recall: float
    curve: tuple[BudgetPoint, ...]


@dataclass(frozen=True)
class CutoffMetrics:
    """Binary ranking metrics when the first ``k`` findings are reviewed."""

    requested_k: int
    reviewed_findings: int
    true_positive: int
    false_positive: int
    false_negative: int
    true_negative: int
    precision: float
    recall: float


def _read_json(path: str | Path) -> Any:
    json_path = Path(path)
    if not json_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy file: {json_path}")

    try:
        return json.loads(json_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"JSON không hợp lệ: {json_path}: {exc}") from exc


def load_findings(path: str | Path) -> list[dict[str, Any]]:
    """Load the ranked findings list from a pipeline output or a raw list."""

    payload = _read_json(path)
    findings = payload.get("findings") if isinstance(payload, dict) else payload

    if not isinstance(findings, list):
        raise ValueError("final_findings.json phải chứa danh sách 'findings'.")
    if any(not isinstance(finding, dict) for finding in findings):
        raise ValueError("Mỗi finding phải là một JSON object.")

    return findings


def load_ground_truth_ids(path: str | Path) -> set[str]:
    """Load and validate unique injected error IDs from ground truth."""

    payload = _read_json(path)
    errors = payload.get("errors") if isinstance(payload, dict) else payload

    if not isinstance(errors, list):
        raise ValueError("error_ground_truth.json phải chứa danh sách 'errors'.")

    ids: list[str] = []
    for index, error in enumerate(errors):
        if not isinstance(error, dict):
            raise ValueError(f"Ground-truth error tại index {index} không phải JSON object.")

        error_id = error.get("injected_error_id")
        if not isinstance(error_id, str) or not error_id.strip():
            raise ValueError(f"Ground-truth error tại index {index} thiếu injected_error_id hợp lệ.")
        ids.append(error_id)

    if not ids:
        raise ValueError("Ground truth không chứa injected_error_id nào.")
    if len(ids) != len(set(ids)):
        raise ValueError("Ground truth chứa injected_error_id bị trùng.")

    return set(ids)


def _matched_error_id(finding: dict[str, Any], ground_truth_ids: set[str]) -> str | None:
    error_id = finding.get("injected_error_id")
    if isinstance(error_id, str) and error_id in ground_truth_ids:
        return error_id
    return None


def calculate_recall_at_k(
    findings: Sequence[dict[str, Any]],
    ground_truth_ids: set[str],
    k: int = 100,
) -> float:
    """Return unique ground-truth errors retrieved in the first ``k`` findings."""

    if k <= 0:
        raise ValueError("k phải lớn hơn 0.")
    if not ground_truth_ids:
        raise ValueError("ground_truth_ids không được rỗng.")

    retrieved = {
        error_id for finding in findings[:k] if (error_id := _matched_error_id(finding, ground_truth_ids)) is not None
    }
    return len(retrieved) / len(ground_truth_ids)


def calculate_metrics_at_k(
    findings: Sequence[dict[str, Any]],
    ground_truth_ids: set[str],
    k: int,
) -> CutoffMetrics:
    """Calculate Precision, Recall and a binary confusion matrix at ``k``.

    Reviewing a top-K finding is the positive prediction. Each unique injected
    error is one actual positive. Ground-truth errors that have no finding are
    retained as false negatives so this recall matches :func:`calculate_recall_at_k`.

    ``ground_truth_ids`` must be non-empty because Recall is undefined when
    there are no actual positive examples. An empty findings list is valid and
    produces zero Precision and zero Recall.

    Raises:
        ValueError: If ``k`` is not positive or ``ground_truth_ids`` is empty.
    """

    if k <= 0:
        raise ValueError("k phải lớn hơn 0.")
    if not ground_truth_ids:
        raise ValueError("ground_truth_ids không được rỗng.")

    reviewed = min(k, len(findings))
    retrieved_at_k = {
        error_id
        for finding in findings[:reviewed]
        if (error_id := _matched_error_id(finding, ground_truth_ids)) is not None
    }
    retrieved_overall = {
        error_id for finding in findings if (error_id := _matched_error_id(finding, ground_truth_ids)) is not None
    }

    true_positive = len(retrieved_at_k)
    false_positive = reviewed - true_positive
    false_negative = len(ground_truth_ids) - true_positive
    total_negative_findings = len(findings) - len(retrieved_overall)
    true_negative = total_negative_findings - false_positive

    if true_negative < 0:
        raise ValueError("Không thể tạo confusion matrix nhất quán từ findings.")

    return CutoffMetrics(
        requested_k=k,
        reviewed_findings=reviewed,
        true_positive=true_positive,
        false_positive=false_positive,
        false_negative=false_negative,
        true_negative=true_negative,
        precision=true_positive / reviewed if reviewed else 0.0,
        recall=true_positive / len(ground_truth_ids),
    )


def review_budget_curve(
    findings: Sequence[dict[str, Any]],
    ground_truth_ids: set[str],
    max_budget: int | None = None,
) -> list[BudgetPoint]:
    """Build cumulative recall at every review budget from zero onward."""

    if not ground_truth_ids:
        raise ValueError("ground_truth_ids không được rỗng.")
    if max_budget is not None and max_budget < 0:
        raise ValueError("max_budget không được âm.")

    limit = len(findings) if max_budget is None else min(max_budget, len(findings))
    total_errors = len(ground_truth_ids)
    retrieved: set[str] = set()
    points = [BudgetPoint(budget=0, retrieved_errors=0, recall=0.0)]

    for budget, finding in enumerate(findings[:limit], start=1):
        error_id = _matched_error_id(finding, ground_truth_ids)
        if error_id is not None:
            retrieved.add(error_id)
        points.append(
            BudgetPoint(
                budget=budget,
                retrieved_errors=len(retrieved),
                recall=len(retrieved) / total_errors,
            )
        )

    return points


def select_budget_point(
    points: Sequence[BudgetPoint],
    budget: int,
) -> BudgetPoint:
    """Select the greatest available curve point at or below ``budget``.

    Curves produced by :func:`review_budget_curve` contain every integer budget,
    but accepting sparse or unordered points keeps consumers independent from
    that implementation detail.
    """

    if not points:
        raise ValueError("Review Budget Curve cần ít nhất một điểm.")
    if budget < 0:
        raise ValueError("budget không được âm.")

    eligible = [point for point in points if point.budget <= budget]
    if eligible:
        return max(eligible, key=lambda point: point.budget)

    return min(points, key=lambda point: point.budget)


def evaluate(
    findings: Sequence[dict[str, Any]],
    ground_truth_ids: set[str],
    budget: int = 100,
) -> EvaluationResult:
    """Calculate Recall@budget plus the complete review-budget curve."""

    if budget <= 0:
        raise ValueError("budget phải lớn hơn 0.")

    curve = review_budget_curve(findings, ground_truth_ids)
    reviewed = min(budget, len(findings))
    point = select_budget_point(curve, reviewed)
    last_point = max(curve, key=lambda curve_point: curve_point.budget)

    return EvaluationResult(
        requested_budget=budget,
        reviewed_findings=reviewed,
        total_findings=len(findings),
        total_ground_truth_errors=len(ground_truth_ids),
        retrieved_at_budget=point.retrieved_errors,
        recall_at_budget=point.recall,
        total_retrieved_errors=last_point.retrieved_errors,
        maximum_recall=last_point.recall,
        curve=tuple(curve),
    )


def format_text_report(
    result: EvaluationResult,
    findings_path: str | Path,
    ground_truth_path: str | Path,
    cutoff_metrics: Sequence[CutoffMetrics] = (),
) -> str:
    """Format a deterministic plain-text evaluation report."""

    missing_errors = result.total_ground_truth_errors - result.total_retrieved_errors
    lines = [
        "LABEL GUARDIAN — EVALUATION REPORT",
        "=" * 36,
        f"Findings file          : {Path(findings_path)}",
        f"Ground-truth file      : {Path(ground_truth_path)}",
        f"Total findings         : {result.total_findings}",
        f"Ground-truth errors     : {result.total_ground_truth_errors}",
        "",
        f"Review budget          : {result.requested_budget}",
        f"Actually reviewed       : {result.reviewed_findings}",
        f"Errors retrieved @ {result.requested_budget:<3}: {result.retrieved_at_budget}",
        f"Recall@{result.requested_budget:<3}              : {result.recall_at_budget:.6f} "
        f"({result.recall_at_budget:.2%})",
        "",
        f"Errors retrieved overall: {result.total_retrieved_errors}",
        f"Errors not retrieved     : {missing_errors}",
        f"Maximum recall           : {result.maximum_recall:.6f} ({result.maximum_recall:.2%})",
        "",
    ]

    if cutoff_metrics:
        lines.extend(
            [
                "PRECISION, RECALL & CONFUSION MATRIX",
                "=" * 36,
            ]
        )
        for metrics in cutoff_metrics:
            lines.extend(
                [
                    f"K={metrics.requested_k}",
                    f"  Reviewed  : {metrics.reviewed_findings}",
                    f"  Precision : {metrics.precision:.6f} ({metrics.precision:.2%})",
                    f"  Recall    : {metrics.recall:.6f} ({metrics.recall:.2%})",
                    f"  TP={metrics.true_positive}  FP={metrics.false_positive}  "
                    f"FN={metrics.false_negative}  TN={metrics.true_negative}",
                    "",
                ]
            )

    return "\n".join(lines)


def save_text_report(
    result: EvaluationResult,
    output_path: str | Path,
    findings_path: str | Path,
    ground_truth_path: str | Path,
    cutoff_metrics: Sequence[CutoffMetrics] = (),
) -> Path:
    """Write the report atomically and return its path."""

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        format_text_report(result, findings_path, ground_truth_path, cutoff_metrics),
        encoding="utf-8",
    )
    temporary_path.replace(path)
    return path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Tính Recall@K và vẽ Review Budget Curve.",
    )
    parser.add_argument("--findings", type=Path, default=DEFAULT_FINDINGS_PATH)
    parser.add_argument("--ground-truth", type=Path, default=DEFAULT_GROUND_TRUTH_PATH)
    parser.add_argument("--budget", type=int, default=100)
    parser.add_argument("--cutoffs", type=int, nargs="+", default=[100, 500])
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--plot", type=Path, default=DEFAULT_PLOT_PATH)
    parser.add_argument(
        "--confusion-plot",
        type=Path,
        default=DEFAULT_CONFUSION_PLOT_PATH,
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    findings = load_findings(args.findings)
    ground_truth_ids = load_ground_truth_ids(args.ground_truth)
    result = evaluate(findings, ground_truth_ids, args.budget)
    cutoff_metrics = tuple(calculate_metrics_at_k(findings, ground_truth_ids, cutoff) for cutoff in args.cutoffs)

    report_path = save_text_report(
        result,
        args.report,
        args.findings,
        args.ground_truth,
        cutoff_metrics,
    )

    from src.evaluation.plots import (
        plot_confusion_matrices,
        plot_review_budget_curve,
    )

    plot_path = plot_review_budget_curve(
        result.curve,
        args.plot,
        highlight_budget=args.budget,
    )
    confusion_plot_path = plot_confusion_matrices(
        cutoff_metrics,
        args.confusion_plot,
    )

    for metrics in cutoff_metrics:
        print(
            f"K={metrics.requested_k}: Precision={metrics.precision:.2%}, "
            f"Recall={metrics.recall:.2%}, TP={metrics.true_positive}, "
            f"FP={metrics.false_positive}, FN={metrics.false_negative}, "
            f"TN={metrics.true_negative}"
        )
    print(f"Report          : {report_path}")
    print(f"Budget plot     : {plot_path}")
    print(f"Confusion matrix: {confusion_plot_path}")


if __name__ == "__main__":
    main()
