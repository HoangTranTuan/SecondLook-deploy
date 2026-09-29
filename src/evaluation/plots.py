"""Plot the cumulative recall obtained at each review budget."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from src.evaluation.metrics import (
    BudgetPoint,
    CutoffMetrics,
    select_budget_point,
)


def plot_review_budget_curve(
    points: Sequence[BudgetPoint],
    output_path: str | Path,
    *,
    highlight_budget: int = 100,
) -> Path:
    """Save a PNG showing recall as the number of reviewed findings grows."""

    if not points:
        raise ValueError("Review Budget Curve cần ít nhất một điểm.")

    budgets = [point.budget for point in points]
    recalls_percent = [point.recall * 100 for point in points]
    highlighted = select_budget_point(points, max(highlight_budget, 0))

    figure, axis = plt.subplots(figsize=(11, 7), dpi=160)
    axis.plot(
        budgets,
        recalls_percent,
        color="#24684b",
        linewidth=2.4,
        label="Cumulative recall",
    )
    axis.scatter(
        [highlighted.budget],
        [highlighted.recall * 100],
        color="#d95f3b",
        edgecolor="white",
        linewidth=1.2,
        s=70,
        zorder=3,
        label=f"Recall@{highlighted.budget} = {highlighted.recall:.2%}",
    )

    axis.annotate(
        f"{highlighted.retrieved_errors} errors\n{highlighted.recall:.2%}",
        xy=(highlighted.budget, highlighted.recall * 100),
        xycoords="data",
        xytext=(0.16, 0.13),
        textcoords="axes fraction",
        fontsize=9,
        color="#5f2f20",
        horizontalalignment="center",
        verticalalignment="center",
        bbox={
            "boxstyle": "round,pad=0.45",
            "facecolor": "white",
            "edgecolor": "#d9b4a8",
            "alpha": 0.96,
        },
        arrowprops={
            "arrowstyle": "->",
            "color": "#8c4c38",
            "connectionstyle": "arc3,rad=0.12",
        },
    )
    axis.set_title("Label Guardian — Review Budget Curve", fontsize=16, pad=14)
    axis.set_xlabel("Review budget (number of ranked findings inspected)")
    axis.set_ylabel("Recall of injected errors (%)")
    axis.set_xlim(left=0)
    axis.set_ylim(0, 100)
    axis.grid(True, color="#dce5df", linewidth=0.8, alpha=0.9)
    axis.legend(loc="lower right")

    figure.tight_layout()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    figure.savefig(temporary_path, format="png", bbox_inches="tight")
    plt.close(figure)
    temporary_path.replace(path)
    return path


def plot_confusion_matrices(
    metrics_by_cutoff: Sequence[CutoffMetrics],
    output_path: str | Path,
) -> Path:
    """Save row-normalized binary confusion matrices for review cutoffs."""

    if not metrics_by_cutoff:
        raise ValueError("Cần ít nhất một cutoff để vẽ confusion matrix.")

    figure, axes = plt.subplots(
        1,
        len(metrics_by_cutoff),
        figsize=(6.2 * len(metrics_by_cutoff), 5.6),
        dpi=160,
        squeeze=False,
    )
    axes_list = list(axes[0])
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")

    try:
        for axis, metrics in zip(axes_list, metrics_by_cutoff):
            counts = [
                [metrics.true_negative, metrics.false_positive],
                [metrics.false_negative, metrics.true_positive],
            ]
            row_totals = [sum(row) for row in counts]
            normalized = [
                [value / row_total if row_total else 0.0 for value in row]
                for row, row_total in zip(counts, row_totals)
            ]

            axis.imshow(normalized, cmap="Blues", vmin=0.0, vmax=1.0)
            axis.set_title(
                f"K={metrics.requested_k}\nPrecision={metrics.precision:.2%}  Recall={metrics.recall:.2%}",
                fontsize=12,
                pad=12,
            )
            axis.set_xticks([0, 1], labels=["Outside Top-K", "Inside Top-K"])
            axis.set_yticks([0, 1], labels=["Not injected", "Injected error"])
            axis.set_xlabel("Review decision")
            axis.set_ylabel("Ground truth")

            terms = [["TN", "FP"], ["FN", "TP"]]
            for row_index in range(2):
                for column_index in range(2):
                    proportion = normalized[row_index][column_index]
                    text_color = "white" if proportion >= 0.55 else "#173c2d"
                    axis.text(
                        column_index,
                        row_index,
                        f"{terms[row_index][column_index]}\n{counts[row_index][column_index]:,}\n"
                        f"{proportion:.2%} of row",
                        horizontalalignment="center",
                        verticalalignment="center",
                        color=text_color,
                        fontsize=11,
                        fontweight="bold",
                    )

        figure.suptitle(
            "Label Guardian — Confusion Matrix by Review Budget",
            fontsize=16,
            y=0.99,
        )
        figure.text(
            0.5,
            0.015,
            "Positive prediction = finding is selected inside Top-K",
            horizontalalignment="center",
            fontsize=9,
            color="#52665d",
        )
        figure.tight_layout(rect=(0, 0.05, 1, 0.94))
        figure.savefig(temporary_path, format="png", bbox_inches="tight")
    finally:
        plt.close(figure)

    temporary_path.replace(path)
    return path
