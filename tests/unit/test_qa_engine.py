"""Unit tests cho QA Engine: raw score (T-009) và calibration/Noisy-OR (T-011)."""

import json
from pathlib import Path

import pytest

from src.qa_engine import aggregation as agg
from src.qa_engine import scoring

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "qa_engine"
MATCHED_PATH = FIXTURES / "sample_matched_objects.json"
GROUND_TRUTH_PATH = FIXTURES / "sample_error_ground_truth.json"

FINAL_FINDING_FIELDS = {
    "sequence_id",
    "frame_id",
    "object_id",
    "error_type",
    "aggregate_score",
    "injected_error_id",
    "abstained_modules",
    "original_box",
    "suggestion_box",
    "details",
}


def _matched(**overrides) -> dict:
    obj = {
        "sequence_id": None,
        "frame_id": "000001",
        "object_id": "obj_0",
        "original_box": [0, 0, 10, 10],
        "original_class": "Car",
        "reference_box": [0, 0, 10, 10],
        "reference_class": "Car",
        "is_matched": True,
        "details": {},
    }
    obj.update(overrides)
    return obj


def _findings() -> list[dict]:
    return agg.build_final_findings(
        scoring.load_matched_objects(MATCHED_PATH),
        agg.load_error_ground_truth(GROUND_TRUTH_PATH),
    )


def _by_key(findings: list[dict]) -> dict:
    return {(f["frame_id"], f["object_id"]): f for f in findings}


# --- Loader ---------------------------------------------------------------


def test_load_matched_objects_accepts_wrapped_payload(tmp_path):
    path = tmp_path / "matched_objects.json"
    path.write_text(json.dumps({"objects": [_matched()]}), encoding="utf-8")

    assert scoring.load_matched_objects(path) == [_matched()]


def test_load_matched_objects_rejects_missing_field(tmp_path):
    obj = _matched()
    del obj["is_matched"]
    path = tmp_path / "matched_objects.json"
    path.write_text(json.dumps([obj]), encoding="utf-8")

    with pytest.raises(ValueError, match="is_matched"):
        scoring.load_matched_objects(path)


@pytest.mark.parametrize(
    "overrides",
    [
        {"reference_box": None},
        {"is_matched": False},
        {"original_box": [10, 10, 5, 5]},
        {"is_matched": "yes"},
    ],
)
def test_validate_matched_object_rejects_inconsistent_records(overrides):
    with pytest.raises(ValueError):
        scoring.validate_matched_object(_matched(**overrides))


# --- T-009 Raw score ------------------------------------------------------


def test_box_iou():
    assert scoring.box_iou([0, 0, 10, 10], [0, 0, 10, 10]) == pytest.approx(1.0)
    assert scoring.box_iou([0, 0, 10, 10], [5, 0, 15, 10]) == pytest.approx(50 / 150)
    assert scoring.box_iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0


def test_matched_object_scores_geometry_and_class_but_abstains_existence():
    result = scoring.score_object(_matched(reference_box=[5, 0, 15, 10]))

    assert result["geometry"]["raw_score"] == pytest.approx(1 - 50 / 150)
    assert result["class"]["raw_score"] == 0.0
    assert result["existence"] == {"raw_score": None, "abstain_reason": "matched"}


def test_class_score_uses_reference_confidence():
    result = scoring.score_class(_matched(reference_class="Van", details={"reference_confidence": 0.7}))

    assert result["raw_score"] == pytest.approx(0.7)


def test_unmatched_reference_is_missing_box():
    obj = _matched(is_matched=False, original_box=None, original_class=None, details={"reference_confidence": 0.6})
    result = scoring.score_object(obj)

    assert result["geometry"]["abstain_reason"] == "unmatched"
    assert result["class"]["abstain_reason"] == "unmatched"
    assert result["existence"]["raw_score"] == pytest.approx(0.6)
    assert result["existence"]["error_type"] == scoring.MISSING_BOX


def test_unmatched_original_is_spurious_box():
    obj = _matched(is_matched=False, reference_box=None, reference_class=None)

    assert scoring.score_existence(obj)["error_type"] == scoring.SPURIOUS_BOX


# --- T-011 Calibration & Noisy-OR ------------------------------------------


def test_noisy_or():
    assert agg.noisy_or([]) == 0.0
    assert agg.noisy_or([0.0, 0.0]) == 0.0
    assert agg.noisy_or([0.5, 0.5]) == pytest.approx(0.75)
    assert agg.noisy_or([1.0, 0.2]) == pytest.approx(1.0)


def test_calibration_is_monotonic_and_bounded():
    for params in agg.DEFAULT_CALIBRATION.values():
        scores = [agg.calibrate(raw, params) for raw in (0.0, 0.25, 0.5, 1.0)]
        assert scores == sorted(scores)
        assert all(0.0 < score < 1.0 for score in scores)


def test_fit_platt_separates_classes():
    params = agg.fit_platt([0.0, 0.1, 0.2, 0.8, 0.9, 1.0], [0, 0, 0, 1, 1, 1])

    assert agg.calibrate(0.05, params) < 0.5 < agg.calibrate(0.95, params)


def test_fit_platt_requires_both_labels():
    with pytest.raises(ValueError):
        agg.fit_platt([0.1, 0.2], [1, 1])


def test_aggregate_ignores_abstained_modules():
    obj = _matched(is_matched=False, reference_box=None, reference_class=None)
    finding = agg.aggregate_object(obj)
    existence = finding["details"]["module_scores"]["existence"]["calibrated_score"]

    assert finding["abstained_modules"] == ["geometry", "class"]
    assert finding["aggregate_score"] == pytest.approx(existence)
    assert finding["error_type"] == scoring.SPURIOUS_BOX
    assert finding["suggestion_box"] is None


# --- final_findings.json ---------------------------------------------------


def test_final_findings_contract_and_ranking():
    findings = _findings()
    scores = [f["aggregate_score"] for f in findings]

    assert all(set(f) == FINAL_FINDING_FIELDS for f in findings)
    assert scores == sorted(scores, reverse=True)
    assert [f["details"]["rank"] for f in findings] == list(range(1, len(findings) + 1))


def test_injected_errors_rank_above_clean_objects():
    findings = _findings()
    top_ids = {f["injected_error_id"] for f in findings[:4]}

    assert top_ids == {
        "ERR_000007_BOX_PERTURBATION",
        "ERR_000014_CLASS_MUTATION",
        "ERR_000026_SPURIOUS_BOX",
        "ERR_000029_MISSING_BOX",
    }


def test_error_types_follow_injector_taxonomy():
    findings = _by_key(_findings())

    assert findings[("000007", "obj_1")]["error_type"] == "box_perturbation"
    assert findings[("000014", "obj_2")]["error_type"] == "class_mutation"
    assert findings[("000026", "spurious_3")]["error_type"] == "spurious_box"
    assert findings[("000029", "reference_only:ref_0")]["error_type"] == "missing_box"


def test_missing_box_links_ground_truth_by_iou():
    finding = _by_key(_findings())[("000029", "reference_only:ref_0")]

    assert finding["injected_error_id"] == "ERR_000029_MISSING_BOX"
    assert finding["original_box"] is None
    assert finding["suggestion_box"] == [700, 180, 790, 250]


def test_ground_truth_error_links_only_once():
    errors = agg.load_error_ground_truth(GROUND_TRUTH_PATH)
    findings = [
        agg.aggregate_object(_matched(frame_id="000007", object_id="obj_1", original_box=[120, 115, 220, 215])),
        agg.aggregate_object(_matched(frame_id="000007", object_id="obj_9", original_box=[120, 115, 220, 215])),
    ]

    agg.attach_injected_error_ids(findings, errors)

    assert [f["injected_error_id"] for f in findings] == ["ERR_000007_BOX_PERTURBATION", None]


def test_scoring_does_not_depend_on_ground_truth():
    matched = scoring.load_matched_objects(MATCHED_PATH)
    with_gt = agg.build_final_findings(matched, agg.load_error_ground_truth(GROUND_TRUTH_PATH))
    without_gt = agg.build_final_findings(matched)

    assert [(f["object_id"], f["aggregate_score"]) for f in with_gt] == [
        (f["object_id"], f["aggregate_score"]) for f in without_gt
    ]
    assert all(f["injected_error_id"] is None for f in without_gt)


def test_save_final_findings_is_deterministic(tmp_path):
    first = agg.save_final_findings(_findings(), tmp_path / "a" / "final_findings.json")
    second = agg.save_final_findings(_findings(), tmp_path / "b" / "final_findings.json")
    payload = json.loads(first.read_text(encoding="utf-8"))

    assert first.read_bytes() == second.read_bytes()
    assert payload["total_findings"] == len(payload["findings"]) == 7
