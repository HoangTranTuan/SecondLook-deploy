"""Unit tests for the production Data Harness and Main Injector contract."""

import hashlib
import json
from copy import deepcopy

import pytest
import yaml
from PIL import Image
from pydantic import ValidationError

from src.core.config import AppConfig, load_config
from src.data_harness.label_loader import load_split_data
from src.injector import main_injector as mi

IMAGE_SHAPE = (100, 200)
RECORD_FIELDS = {
    "image_id",
    "frame_id",
    "object_id",
    "error_type",
    "injected_error_id",
    "seed",
    "local_seed",
    "image_shape",
    "error_log",
    "original_boxes",
    "modified_boxes",
}


def _config_dict(output_dir) -> dict:
    return {
        "dataset": {
            "name": "SYNTHETIC_KITTI",
            "clean_split_dir": "unused-in-unit-tests",
            "split": "train",
            "class_names": {},
        },
        "injector_settings": {
            "global_seed": 42,
            "injection_ratio": 0.5,
            "noise_level": "medium",
            "noise_levels": {"light": 5, "medium": 15, "heavy": 30},
            "class_confusion": {"0": ["1"], "1": ["0"]},
            "output_dir": str(output_dir),
        },
        "model_versions": {
            "reference_detector": "test-detector",
            "injector": "test-injector",
        },
    }


def _config(output_dir) -> AppConfig:
    return AppConfig.model_validate(_config_dict(output_dir))


def _sample(image_id: str, class_name: str = "0") -> dict:
    return {
        "image_path": f"/synthetic/{image_id}.jpg",
        "image_shape": IMAGE_SHAPE,
        "objects": [
            {
                "object_id": f"{image_id}_obj_0",
                "class": class_name,
                "class_id": int(class_name),
                "bbox": [20, 20, 60, 70],
                "bbox_yolo": [0.2, 0.45, 0.2, 0.5],
            }
        ],
    }


def _synthetic_data(size: int = 12) -> dict[str, dict]:
    data = {
        f"{index:06d}": _sample(
            f"{index:06d}",
            str(index % 2),
        )
        for index in reversed(range(size))
    }
    data["000003"]["objects"] = []
    return data


def _sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_load_config_returns_validated_app_config(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(_config_dict(tmp_path / "output")),
        encoding="utf-8",
    )

    config = load_config(config_path)

    assert isinstance(config, AppConfig)
    assert config.dataset.split == "train"
    assert config.injector_settings.global_seed == 42
    assert config.injector_settings.active_noise_pixels == 15


def test_repository_config_matches_the_production_schema():
    config = load_config()

    assert isinstance(config, AppConfig)
    assert config.dataset.images_dir.name == "images"
    assert config.dataset.labels_dir.name == "labels"


def test_load_config_rejects_invalid_values_and_unknown_fields(tmp_path):
    raw_config = _config_dict(tmp_path / "output")
    raw_config["injector_settings"]["injection_ratio"] = 1.1
    raw_config["injector_settings"]["images_dir"] = "legacy-output"
    config_path = tmp_path / "invalid.yaml"
    config_path.write_text(
        yaml.safe_dump(raw_config),
        encoding="utf-8",
    )

    with pytest.raises(ValidationError):
        load_config(config_path)


def test_label_loader_owns_yolo_conversion_and_class_mapping(tmp_path):
    images_dir = tmp_path / "train" / "images"
    labels_dir = tmp_path / "train" / "labels"
    images_dir.mkdir(parents=True)
    labels_dir.mkdir(parents=True)
    stem = "000015_png.rf.synthetic"
    Image.new("RGB", (200, 100)).save(images_dir / f"{stem}.jpg")
    (labels_dir / f"{stem}.txt").write_text(
        "\n2 0.5 0.5 0.2 0.4\n",
        encoding="utf-8",
    )

    data = load_split_data(
        images_dir,
        labels_dir,
        class_names={2: "Car"},
    )

    assert data["000015"]["image_shape"] == IMAGE_SHAPE
    assert data["000015"]["objects"] == [
        {
            "object_id": "obj_0",
            "class": "Car",
            "class_id": 2,
            "bbox_yolo": [0.5, 0.5, 0.2, 0.4],
            "bbox": [80, 30, 120, 70],
        }
    ]


def test_deterministic_seed_is_stable_and_input_specific():
    seed = mi.deterministic_seed(42, "000015", "missing_box")

    assert seed == mi.deterministic_seed(42, "000015", "missing_box")
    assert seed != mi.deterministic_seed(42, "000016", "missing_box")
    assert seed != mi.deterministic_seed(42, "000015", "spurious_box")


def test_select_images_is_deterministic_uses_ratio_and_skips_empty_frames():
    data = _synthetic_data(size=10)

    first = mi.select_images(data, injection_ratio=0.5, global_seed=42)
    second = mi.select_images(data, injection_ratio=0.5, global_seed=42)

    assert first == second
    assert len(first) == 5
    assert "000003" not in first
    assert first == sorted(first)


def test_select_images_rejects_an_unachievable_ratio():
    data = _synthetic_data(size=4)
    data["000000"]["objects"] = []
    data["000001"]["objects"] = []

    with pytest.raises(RuntimeError, match="Không đủ ảnh có object"):
        mi.select_images(data, injection_ratio=1.0, global_seed=42)


def test_collect_dataset_classes_is_unique_and_sorted():
    data = _synthetic_data(size=5)
    data["000004"]["objects"].append(
        {
            "object_id": "extra",
            "class": "2",
            "class_id": 2,
            "bbox": [80, 10, 100, 40],
        }
    )

    assert mi.collect_dataset_classes(data) == ["0", "1", "2"]


@pytest.mark.parametrize("error_type", mi.ERROR_TYPES)
def test_inject_one_supports_every_production_error_type(error_type):
    sample = _sample("000015")
    original = deepcopy(sample)

    record = mi.inject_one(
        image_id="000015",
        sample=sample,
        error_type=error_type,
        global_seed=42,
        noise_level=15,
        classes=["0", "1"],
        class_confusion={"0": ["1"]},
    )

    assert RECORD_FIELDS <= record.keys()
    assert record["image_id"] == record["frame_id"] == "000015"
    assert record["error_type"] == error_type
    assert record["injected_error_id"] == f"ERR_000015_{error_type.upper()}"
    assert record["seed"] == 42
    assert record["local_seed"] == mi.deterministic_seed(42, "000015", error_type)
    assert record["image_shape"] == list(IMAGE_SHAPE)
    assert record["error_log"]["error_type"] == error_type
    assert record["error_log"]["injected_error_id"] == record["injected_error_id"]
    assert record["original_boxes"] != record["modified_boxes"]
    assert sample == original


def test_class_mutation_updates_mapped_class_id():
    sample = _sample("000015")
    sample["objects"][0]["class"] = "Car"

    record = mi.inject_one(
        image_id="000015",
        sample=sample,
        error_type="class_mutation",
        global_seed=42,
        noise_level=15,
        classes=["Car", "Van"],
        class_confusion={"Car": ["Van"]},
        class_ids={"Car": 0, "Van": 1},
    )

    assert record["modified_boxes"][0]["class"] == "Van"
    assert record["modified_boxes"][0]["class_id"] == 1


def test_save_error_ground_truth_uses_config_and_writes_stable_json(tmp_path):
    records = mi.build_error_ground_truth_records(
        _synthetic_data(),
        _config(tmp_path / "first"),
    )
    first_path = mi.save_error_ground_truth(
        records,
        _config(tmp_path / "first"),
    )
    second_path = mi.save_error_ground_truth(
        records,
        _config(tmp_path / "second"),
    )
    payload = json.loads(first_path.read_text(encoding="utf-8"))

    assert first_path == tmp_path / "first" / "error_ground_truth.json"
    assert _sha256(first_path) == _sha256(second_path)
    assert payload["dataset"] == "SYNTHETIC_KITTI"
    assert payload["split"] == "train"
    assert payload["global_seed"] == 42
    assert payload["injection_ratio"] == 0.5
    assert payload["noise_level"] == "medium"
    assert payload["noise_pixels"] == 15
    assert payload["injector_version"] == "test-injector"
    assert payload["model_versions"] == {
        "injector": "test-injector",
        "reference_detector": "test-detector",
    }
    assert payload["total_errors"] == len(records)
    assert payload["errors"] == records


def test_synthetic_pipeline_is_reproducible(tmp_path):
    data = _synthetic_data()
    first_config = _config(tmp_path / "run-a")
    second_config = _config(tmp_path / "run-b")

    first_records = mi.build_error_ground_truth_records(data, first_config)
    second_records = mi.build_error_ground_truth_records(data, second_config)
    first_path = mi.save_error_ground_truth(first_records, first_config)
    second_path = mi.save_error_ground_truth(second_records, second_config)

    assert first_records == second_records
    assert _sha256(first_path) == _sha256(second_path)
