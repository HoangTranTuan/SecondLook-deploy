"""
T-011: Calibration & Noisy-OR Aggregation.

Luồng:
    matched_objects.json -> raw score (scoring.py) -> calibration từng module
    -> Noisy-OR -> xếp hạng -> final_findings.json

injected_error_id được gắn SAU khi đã chấm điểm, chỉ để đo Recall; Error Ground
Truth không bao giờ được dùng khi tính điểm.

Chạy:
    python -m src.qa_engine.aggregation \
        --matched data/qa_results/matched_objects.json \
        --ground-truth data/error_injected/error_ground_truth.json \
        --output data/qa_results/final_findings.json
"""

import argparse
import json
import math
from pathlib import Path

from src.qa_engine.scoring import (
    MODULES,
    box_iou,
    load_matched_objects,
    module_error_type,
    score_object,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MATCHED_PATH = PROJECT_ROOT / "data/qa_results/matched_objects.json"
DEFAULT_GROUND_TRUTH_PATH = PROJECT_ROOT / "data/error_injected/error_ground_truth.json"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data/qa_results/final_findings.json"

# Sigmoid calibration p = 1 / (1 + exp(-(slope * raw + intercept))).
# Giá trị mặc định chọn tay; thay bằng fit_calibration() trên tập val khi có dữ liệu.
#   geometry : raw = 1 - IoU, điểm giữa ở IoU ~ 0.75.
#   class    : raw = 0 khi nhãn trùng, ~1 khi khác nhãn.
#   existence: raw = confidence của model (missing) hoặc 1.0 (spurious).
DEFAULT_CALIBRATION = {
    "geometry": {"slope": 20.0, "intercept": -5.0},
    "class": {"slope": 8.0, "intercept": -4.0},
    "existence": {"slope": 4.0, "intercept": -1.0},
}

GROUND_TRUTH_IOU_THRESHOLD = 0.5
SCORE_DIGITS = 6

# Box xuất hiện trong nhãn đã chèn lỗi (hoặc box bị xóa với missing_box).
GROUND_TRUTH_BOX_KEYS = {
    "box_perturbation": "perturbed_box",
    "class_mutation": "mutated_box",
    "spurious_box": "injected_box",
    "missing_box": "removed_box",
}


def sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))

    exp_value = math.exp(value)
    return exp_value / (1.0 + exp_value)


def calibrate(raw_score: float, params: dict) -> float:
    return sigmoid(params["slope"] * raw_score + params["intercept"])


def fit_platt(
    raw_scores: list[float],
    labels: list[int],
    iterations: int = 2000,
    learning_rate: float = 0.5,
) -> dict:
    """
    Fit Platt scaling (logistic regression 1 biến) bằng gradient descent.

    labels: 1 nếu vật thể thực sự có lỗi, 0 nếu sạch.
    """

    if len(raw_scores) != len(labels):
        raise ValueError("raw_scores và labels phải cùng độ dài")

    if len(set(labels)) < 2:
        raise ValueError("Cần cả mẫu lỗi và mẫu sạch để fit calibration")

    slope = 1.0
    intercept = 0.0
    n = len(raw_scores)

    for _ in range(iterations):
        grad_slope = 0.0
        grad_intercept = 0.0

        for raw_score, label in zip(raw_scores, labels, strict=True):
            error = sigmoid(slope * raw_score + intercept) - label
            grad_slope += error * raw_score
            grad_intercept += error

        slope -= learning_rate * grad_slope / n
        intercept -= learning_rate * grad_intercept / n

    return {"slope": slope, "intercept": intercept}


def fit_calibration(samples: dict[str, tuple[list[float], list[int]]]) -> dict:
    """
    samples: {module: (raw_scores, labels)}. Module không có mẫu giữ tham số mặc định.
    """

    calibration = {module: dict(params) for module, params in DEFAULT_CALIBRATION.items()}

    for module, (raw_scores, labels) in samples.items():
        calibration[module] = fit_platt(raw_scores, labels)

    return calibration


def noisy_or(probabilities: list[float]) -> float:
    """P(có lỗi) = 1 - Π(1 - p_i), giả định các module độc lập."""

    product = 1.0

    for probability in probabilities:
        product *= 1.0 - probability

    return 1.0 - product


def aggregate_object(obj: dict, calibration: dict | None = None) -> dict:
    calibration = calibration or DEFAULT_CALIBRATION
    module_results = score_object(obj)

    module_scores = {}
    abstained_modules = []
    best_module = None
    best_probability = -1.0

    for module in MODULES:
        result = module_results[module]

        if result["raw_score"] is None:
            abstained_modules.append(module)
            module_scores[module] = {
                "raw_score": None,
                "calibrated_score": None,
                "abstain_reason": result["abstain_reason"],
            }
            continue

        probability = calibrate(result["raw_score"], calibration[module])
        module_scores[module] = {
            "raw_score": round(result["raw_score"], SCORE_DIGITS),
            "calibrated_score": round(probability, SCORE_DIGITS),
            "abstain_reason": None,
        }

        if probability > best_probability:
            best_module = module
            best_probability = probability

    probabilities = [
        score["calibrated_score"] for score in module_scores.values() if score["calibrated_score"] is not None
    ]

    return {
        "sequence_id": obj["sequence_id"],
        "frame_id": obj["frame_id"],
        "object_id": obj["object_id"],
        "error_type": (module_error_type(best_module, module_results[best_module]) if best_module else None),
        "aggregate_score": round(noisy_or(probabilities), SCORE_DIGITS),
        "injected_error_id": None,
        "abstained_modules": abstained_modules,
        "original_box": obj["original_box"],
        "suggestion_box": obj["reference_box"],
        "details": {
            "is_matched": obj["is_matched"],
            "original_class": obj["original_class"],
            "reference_class": obj["reference_class"],
            "dominant_module": best_module,
            "module_scores": module_scores,
            "association": obj.get("details") or {},
        },
    }


def rank_findings(findings: list[dict]) -> list[dict]:
    ranked = sorted(
        findings,
        key=lambda finding: (
            -finding["aggregate_score"],
            str(finding["sequence_id"]),
            str(finding["frame_id"]),
            str(finding["object_id"]),
        ),
    )

    for rank, finding in enumerate(ranked, start=1):
        finding["details"]["rank"] = rank

    return ranked


def load_error_ground_truth(path: str | Path) -> list[dict]:
    path = Path(path)

    with path.open(encoding="utf-8") as f:
        payload = json.load(f)

    return payload["errors"] if isinstance(payload, dict) else payload


def _ground_truth_box(error: dict) -> list | None:
    key = GROUND_TRUTH_BOX_KEYS.get(error.get("error_type"))
    box = (error.get("error_log") or {}).get(key) if key else None

    return box.get("bbox") if isinstance(box, dict) else None


def attach_injected_error_ids(
    findings: list[dict],
    ground_truth_errors: list[dict],
    iou_threshold: float = GROUND_TRUTH_IOU_THRESHOLD,
) -> list[dict]:
    """
    Gắn injected_error_id cho findings đã xếp hạng.

    Ưu tiên khớp (frame_id, object_id); nếu không có thì khớp box cùng frame với
    IoU >= iou_threshold (cần cho missing_box, vì object_id của box bị xóa không
    xuất hiện trong nhãn). Mỗi lỗi chỉ gắn cho finding có hạng cao nhất.
    """

    errors_by_frame: dict[str, list[dict]] = {}
    for error in ground_truth_errors:
        errors_by_frame.setdefault(str(error["frame_id"]), []).append(error)

    used_error_ids = set()

    for finding in findings:
        candidates = [
            error
            for error in errors_by_frame.get(str(finding["frame_id"]), [])
            if error["injected_error_id"] not in used_error_ids
        ]

        match = next(
            (error for error in candidates if str(error.get("object_id")) == str(finding["object_id"])),
            None,
        )

        if match is None:
            finding_box = finding["original_box"] or finding["suggestion_box"]
            best_iou = iou_threshold

            for error in candidates:
                error_box = _ground_truth_box(error)
                if error_box is None:
                    continue

                iou = box_iou(finding_box, error_box)
                if iou >= best_iou:
                    match = error
                    best_iou = iou

        if match is not None:
            finding["injected_error_id"] = match["injected_error_id"]
            used_error_ids.add(match["injected_error_id"])

    return findings


def build_final_findings(
    matched_objects: list[dict],
    ground_truth_errors: list[dict] | None = None,
    calibration: dict | None = None,
) -> list[dict]:
    findings = [aggregate_object(obj, calibration) for obj in matched_objects]
    findings = rank_findings(findings)

    if ground_truth_errors is not None:
        attach_injected_error_ids(findings, ground_truth_errors)

    return findings


def save_final_findings(
    findings: list[dict],
    output_path: str | Path,
    calibration: dict | None = None,
    sources: dict | None = None,
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "calibration": calibration or DEFAULT_CALIBRATION,
        "sources": sources or {},
        "total_findings": len(findings),
        "findings": findings,
    }

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")

    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Chấm điểm và xếp hạng matched objects.")
    parser.add_argument("--matched", type=Path, default=DEFAULT_MATCHED_PATH)
    parser.add_argument("--ground-truth", type=Path, default=DEFAULT_GROUND_TRUTH_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args()

    matched_objects = load_matched_objects(args.matched)

    ground_truth_errors = None
    if args.ground_truth.exists():
        ground_truth_errors = load_error_ground_truth(args.ground_truth)
    else:
        print(f"WARN: không có {args.ground_truth}, injected_error_id sẽ để null.")

    findings = build_final_findings(matched_objects, ground_truth_errors)
    output_path = save_final_findings(
        findings,
        args.output,
        sources={
            "matched_objects": str(args.matched),
            "error_ground_truth": str(args.ground_truth) if ground_truth_errors is not None else None,
        },
    )

    linked = sum(1 for finding in findings if finding["injected_error_id"])

    print("=== QA ENGINE: SCORING & AGGREGATION ===")
    print(f"Matched objects  : {len(matched_objects)}")
    print(f"Findings         : {len(findings)}")
    print(f"Linked GT errors : {linked}")
    print(f"Saved            : {output_path}")


if __name__ == "__main__":
    main()
