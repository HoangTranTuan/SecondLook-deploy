"""Unit test cho 2 kịch bản của Hùng: spurious_box và missing_box.

Yêu cầu Gate Tuần 1: chạy 2 lần cùng seed phải ra cùng checksum.
"""

import copy
import hashlib
import json
import random

import pytest

from src.injector import inject_missing_box, inject_spurious_box
from src.injector.spurious_box import KITTI_CLASSES, MAX_BOX_FRAC, MIN_BOX_SIZE

IMAGE_SHAPE = (375, 1242)  # KITTI chuẩn (height, width)


@pytest.fixture
def boxes():
    return [
        {"class": "Car", "bbox": [100, 150, 200, 250]},
        {"class": "Pedestrian", "bbox": [300, 100, 340, 220]},
        {"class": "Cyclist", "bbox": [500, 120, 560, 240]},
    ]


def _checksum(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


# ---------------------------------------------------------------- spurious_box


class TestSpuriousBox:
    def test_adds_exactly_one_box(self, boxes):
        modified, log = inject_spurious_box(boxes, IMAGE_SHAPE, rng=random.Random(42))
        assert len(modified) == len(boxes) + 1
        assert modified[:-1] == boxes
        assert log["error_type"] == "spurious_box"
        assert log["index"] == len(boxes)
        assert modified[-1] == log["injected_box"]

    def test_does_not_mutate_input(self, boxes):
        snapshot = copy.deepcopy(boxes)
        inject_spurious_box(boxes, IMAGE_SHAPE, rng=random.Random(1))
        assert boxes == snapshot

    @pytest.mark.parametrize("seed", range(50))
    def test_box_inside_image_and_valid(self, boxes, seed):
        h, w = IMAGE_SHAPE
        _, log = inject_spurious_box(boxes, IMAGE_SHAPE, rng=random.Random(seed))
        x1, y1, x2, y2 = log["injected_box"]["bbox"]
        assert 0 <= x1 < x2 < w
        assert 0 <= y1 < y2 < h
        assert MIN_BOX_SIZE <= x2 - x1 <= int(w * MAX_BOX_FRAC)
        assert MIN_BOX_SIZE <= y2 - y1 <= int(h * MAX_BOX_FRAC)

    def test_class_prefers_present_classes(self, boxes):
        present = {b["class"] for b in boxes}
        for seed in range(30):
            _, log = inject_spurious_box(boxes, IMAGE_SHAPE, rng=random.Random(seed))
            assert log["injected_box"]["class"] in present

    def test_empty_frame_uses_kitti_taxonomy(self):
        modified, log = inject_spurious_box([], IMAGE_SHAPE, rng=random.Random(0))
        assert len(modified) == 1
        assert log["injected_box"]["class"] in KITTI_CLASSES
        assert log["index"] == 0

    def test_custom_classes_override_taxonomy(self):
        """Label Roboflow chỉ có id "0".."6": truyền taxonomy vào thì không được sinh tên KITTI."""
        numeric = [{"class": "3", "bbox": [10, 10, 50, 50]}]
        _, log = inject_spurious_box(numeric, IMAGE_SHAPE, rng=random.Random(0), classes=["0", "3", "5"])
        assert log["injected_box"]["class"] == "3"  # ưu tiên class có trong frame
        _, log = inject_spurious_box([], IMAGE_SHAPE, rng=random.Random(0), classes=["0", "3", "5"])
        assert log["injected_box"]["class"] in {"0", "3", "5"}

    def test_custom_error_id(self, boxes):
        _, log = inject_spurious_box(boxes, IMAGE_SHAPE, rng=random.Random(0), error_id="ERR_007")
        assert log["injected_error_id"] == "ERR_007"

    def test_default_error_id_format(self, boxes):
        _, log = inject_spurious_box(boxes, IMAGE_SHAPE, rng=random.Random(0))
        assert log["injected_error_id"] == "ERR_SPURIOUS_0003"

    def test_image_too_small_raises(self, boxes):
        with pytest.raises(ValueError):
            inject_spurious_box(boxes, (MIN_BOX_SIZE, 100))

    def test_global_random_fallback(self, boxes):
        random.seed(123)
        a, _ = inject_spurious_box(boxes, IMAGE_SHAPE)
        random.seed(123)
        b, _ = inject_spurious_box(boxes, IMAGE_SHAPE)
        assert a == b

    def test_reproducible_same_seed_same_checksum(self, boxes):
        run1 = inject_spurious_box(boxes, IMAGE_SHAPE, rng=random.Random(42))
        run2 = inject_spurious_box(boxes, IMAGE_SHAPE, rng=random.Random(42))
        assert _checksum(run1) == _checksum(run2)

    def test_different_seed_different_output(self, boxes):
        _, a = inject_spurious_box(boxes, IMAGE_SHAPE, rng=random.Random(1))
        _, b = inject_spurious_box(boxes, IMAGE_SHAPE, rng=random.Random(2))
        assert a["injected_box"] != b["injected_box"]


# ----------------------------------------------------------------- missing_box


class TestMissingBox:
    def test_removes_exactly_one_box(self, boxes):
        modified, log = inject_missing_box(boxes, rng=random.Random(42))
        assert len(modified) == len(boxes) - 1
        assert log["error_type"] == "missing_box"
        assert log["removed_box"] == boxes[log["index"]]
        assert log["removed_box"] not in modified
        # Các hộp còn lại giữ nguyên thứ tự.
        expected = boxes[: log["index"]] + boxes[log["index"] + 1 :]
        assert modified == expected

    def test_does_not_mutate_input(self, boxes):
        snapshot = copy.deepcopy(boxes)
        inject_missing_box(boxes, rng=random.Random(1))
        assert boxes == snapshot

    def test_single_box_becomes_empty(self):
        modified, log = inject_missing_box([{"class": "Car", "bbox": [0, 0, 10, 10]}], rng=random.Random(0))
        assert modified == []
        assert log["index"] == 0

    def test_empty_input_raises(self):
        with pytest.raises(ValueError):
            inject_missing_box([])

    def test_custom_error_id(self, boxes):
        _, log = inject_missing_box(boxes, rng=random.Random(0), error_id="ERR_009")
        assert log["injected_error_id"] == "ERR_009"

    def test_default_error_id_format(self, boxes):
        _, log = inject_missing_box(boxes, rng=random.Random(0))
        assert log["injected_error_id"] == f"ERR_MISSING_{log['index']:04d}"

    def test_all_indices_reachable(self, boxes):
        seen = {inject_missing_box(boxes, rng=random.Random(s))[1]["index"] for s in range(50)}
        assert seen == set(range(len(boxes)))

    def test_global_random_fallback(self, boxes):
        random.seed(123)
        a, _ = inject_missing_box(boxes)
        random.seed(123)
        b, _ = inject_missing_box(boxes)
        assert a == b

    def test_reproducible_same_seed_same_checksum(self, boxes):
        run1 = inject_missing_box(boxes, rng=random.Random(42))
        run2 = inject_missing_box(boxes, rng=random.Random(42))
        assert _checksum(run1) == _checksum(run2)


# ------------------------------------------------------------ pipeline checksum


def test_pipeline_two_runs_same_seed_same_checksum(boxes):
    """Mô phỏng cách main_injector gọi: 1 rng dùng chung cho nhiều frame."""

    def run(seed: int):
        rng = random.Random(seed)
        out = []
        for i in range(20):
            frame = copy.deepcopy(boxes)
            if i % 2 == 0:
                out.append(inject_spurious_box(frame, IMAGE_SHAPE, rng=rng))
            else:
                out.append(inject_missing_box(frame, rng=rng))
        return out

    assert _checksum(run(42)) == _checksum(run(42))
    assert _checksum(run(42)) != _checksum(run(43))
