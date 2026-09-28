"""Tích hợp injector -> nhãn chèn lỗi -> association -> scoring/aggregation (không cần YOLO thật)."""

import copy
import json

import pytest

from src.core.config import AppConfig
from src.injector import main_injector as mi
from src.qa_engine import aggregation as agg
from src.qa_engine import scoring
from src.qa_engine.association import associate_objects
from src.qa_engine.yolo_runner import apply_injected_labels

IMAGE_SHAPE = (375, 1242)
CLASS_NAMES = {0: "Car", 1: "Van"}
BOXES = [[100, 150, 220, 250], [500, 160, 620, 260], [900, 170, 1020, 270]]


def _config(output_dir) -> AppConfig:
    return AppConfig.model_validate(
        {
            "dataset": {
                "name": "SYNTHETIC_KITTI",
                "clean_split_dir": "unused-in-unit-tests",
                "split": "train",
                "class_names": {},
            },
            "injector_settings": {
                "global_seed": 42,
                "injection_ratio": 0.5,
                "noise_level": "heavy",
                "noise_levels": {"light": 5, "medium": 15, "heavy": 30},
                "class_confusion": {"0": ["1"], "1": ["0"]},
                "output_dir": str(output_dir),
            },
            "model_versions": {"reference_detector": "test-detector", "injector": "test-injector"},
        }
    )


def _clean_dataset(size: int = 8) -> dict[str, dict]:
    dataset = {}

    for frame in range(size):
        frame_id = f"{frame:06d}"
        dataset[frame_id] = {
            "image_path": f"/synthetic/{frame_id}.jpg",
            "image_shape": IMAGE_SHAPE,
            "objects": [
                {
                    "object_id": f"obj_{index}",
                    "class": str(index % 2),
                    "class_id": index % 2,
                    "bbox": list(box),
                }
                for index, box in enumerate(BOXES)
            ],
        }

    return dataset


def _named(dataset: dict[str, dict]) -> dict[str, dict]:
    """Giống yolo_runner: load_split_data trả tên class theo class_names."""
    named = copy.deepcopy(dataset)
    for sample in named.values():
        for obj in sample["objects"]:
            obj["class"] = CLASS_NAMES[obj["class_id"]]
    return named


def _perfect_references(clean_sample: dict) -> list[dict]:
    """YOLO giả định: thấy đúng nhãn sạch."""
    return [
        {
            "object_id": f"ref_{index}",
            "class": CLASS_NAMES[obj["class_id"]],
            "bbox": [float(value) for value in obj["bbox"]],
            "confidence": 0.9,
        }
        for index, obj in enumerate(clean_sample["objects"])
    ]


@pytest.fixture
def injected(tmp_path):
    clean = _clean_dataset()
    config = _config(tmp_path / "error_injected")
    records = mi.build_error_ground_truth_records(clean, config)
    ground_truth_path = mi.save_error_ground_truth(records, config)

    dataset = _named(clean)
    injected_frames = apply_injected_labels(dataset, ground_truth_path, CLASS_NAMES, "train")

    return clean, dataset, ground_truth_path, records, injected_frames


def test_apply_injected_labels_replaces_only_injected_frames(injected):
    clean, dataset, _, records, injected_frames = injected
    injected_ids = {record["frame_id"] for record in records}

    assert injected_frames == len(records) == 4
    for frame_id, sample in dataset.items():
        if frame_id not in injected_ids:
            assert [obj["bbox"] for obj in sample["objects"]] == [obj["bbox"] for obj in clean[frame_id]["objects"]]


def test_injected_objects_are_ready_for_association(injected):
    _, dataset, _, _, _ = injected

    for sample in dataset.values():
        ids = [obj["object_id"] for obj in sample["objects"]]
        assert len(ids) == len(set(ids))
        assert all(obj["class"] in CLASS_NAMES.values() for obj in sample["objects"])


def test_spurious_box_gets_ground_truth_object_id(injected):
    _, dataset, _, records, _ = injected
    spurious = next(record for record in records if record["error_type"] == "spurious_box")

    assert spurious["object_id"] in {obj["object_id"] for obj in dataset[spurious["frame_id"]]["objects"]}


def test_class_mutation_uses_mutated_class_name(injected):
    _, dataset, _, records, _ = injected
    record = next(record for record in records if record["error_type"] == "class_mutation")
    mutated = record["error_log"]["mutated_box"]
    obj = next(obj for obj in dataset[record["frame_id"]]["objects"] if obj["object_id"] == record["object_id"])

    assert obj["class"] == CLASS_NAMES[int(mutated["class"])]


def test_apply_injected_labels_rejects_other_split(injected, tmp_path):
    clean, _, ground_truth_path, _, _ = injected

    with pytest.raises(ValueError, match="split"):
        apply_injected_labels(_named(clean), ground_truth_path, CLASS_NAMES, "val")


def test_apply_injected_labels_dedupes_colliding_object_ids(tmp_path):
    # Mọi box trùng object_id (kể cả trùng với ID sinh ra) vẫn kết thúc và ra ID duy nhất.
    boxes = [{"object_id": "obj_0", "class": "Car", "bbox": list(BOXES[0])} for _ in range(4)]
    boxes.append({"object_id": "injected_1:obj_0", "class": "Van", "bbox": list(BOXES[1])})
    ground_truth_path = tmp_path / "error_ground_truth.json"
    ground_truth_path.write_text(
        json.dumps({"split": "train", "errors": [{"frame_id": "000000", "modified_boxes": boxes}]}),
        encoding="utf-8",
    )
    dataset = _named(_clean_dataset(size=1))

    apply_injected_labels(dataset, ground_truth_path, CLASS_NAMES, "train")

    ids = [obj["object_id"] for obj in dataset["000000"]["objects"]]
    assert len(ids) == len(set(ids)) == len(boxes)


def test_apply_injected_labels_requires_ground_truth_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        apply_injected_labels({}, tmp_path / "missing.json", CLASS_NAMES, "train")


def test_pipeline_ranks_every_injected_error_first(injected, tmp_path):
    clean, dataset, ground_truth_path, records, _ = injected

    matched = []
    for frame_id, sample in sorted(dataset.items()):
        matched.extend(
            associate_objects(
                original_objects=sample["objects"],
                reference_objects=_perfect_references(clean[frame_id]),
                frame_id=frame_id,
            )
        )

    matched_path = tmp_path / "matched_objects.json"
    matched_path.write_text(json.dumps(matched), encoding="utf-8")

    findings = agg.build_final_findings(
        scoring.load_matched_objects(matched_path),
        agg.load_error_ground_truth(ground_truth_path),
    )
    expected = {record["injected_error_id"]: record["error_type"] for record in records}
    top = findings[: len(expected)]

    assert {finding["injected_error_id"]: finding["error_type"] for finding in top} == expected
    assert all(finding["injected_error_id"] is None for finding in findings[len(expected) :])
