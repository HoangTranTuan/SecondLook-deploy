"""
Unit tests for annotator.json export functionality.
"""

import json
from pathlib import Path
import pytest

from src.injector.annotator_exporter import (
    build_annotator_labels,
    generate_annotator_data,
    export_annotator_json,
    KITTI_CLASSES,
)


def test_build_annotator_labels_basic():
    split_data = {
        "000001": {
            "objects": [
                {"object_id": "obj_0", "class": "0", "class_id": 0, "bbox": [10, 20, 50, 60]},
                {"object_id": "obj_1", "class": "Pedestrian", "class_id": 3, "bbox": [100, 120, 140, 200]},
            ]
        }
    }
    labels = build_annotator_labels(split_data)
    assert len(labels) == 2
    
    # Check first label structure
    l0 = labels[0]
    assert l0["frame_id"] == "000001"
    assert l0["object_id"] == "obj_0"
    assert "box" in l0
    assert l0["box"]["object_id"] == "obj_0"
    assert l0["box"]["class"] == "Car"
    assert l0["box"]["bbox"] == [10, 20, 50, 60]

    # Check second label
    l1 = labels[1]
    assert l1["frame_id"] == "000001"
    assert l1["object_id"] == "obj_1"
    assert l1["box"]["class"] == "Pedestrian"


def test_build_annotator_labels_with_injected():
    split_data = {
        "000001": {
            "objects": [
                {"object_id": "obj_0", "class": "0", "class_id": 0, "bbox": [10, 20, 50, 60]}
            ]
        }
    }
    injected_map = {
        "000001": [
            {"object_id": "obj_0", "class": "Truck", "class_id": 2, "bbox": [10, 20, 50, 60]}
        ]
    }
    labels = build_annotator_labels(split_data, injected_map=injected_map)
    assert len(labels) == 1
    assert labels[0]["box"]["class"] == "Truck"
    assert labels[0]["box"]["class_id"] == 2


def test_export_annotator_json(tmp_path):
    out_file = tmp_path / "annotator.json"
    result = export_annotator_json(out_file)
    assert result.exists()
    assert result.stat().st_size > 0

    with open(result, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert "dataset" in data
    assert "labels" in data
    assert isinstance(data["labels"], list)
    assert len(data["labels"]) > 0

    sample = data["labels"][0]
    assert "frame_id" in sample
    assert "object_id" in sample
    assert "box" in sample
    assert "object_id" in sample["box"]
    assert "class" in sample["box"]
