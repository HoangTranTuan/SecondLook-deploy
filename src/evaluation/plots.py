"""Plot the cumulative recall obtained at each review budget."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from src.evaluation.metrics import BudgetPoint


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
    highlighted_index = min(max(highlight_budget, 0), len(points) - 1)
    highlighted = points[highlighted_index]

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
        label=f"Recall@{highlight_budget} = {highlighted.recall:.2%}",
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
