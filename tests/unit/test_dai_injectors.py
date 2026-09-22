"""Unit tests cho Box perturbation và Class mutation."""

import copy
import random

import pytest

from src.injector import inject_box_perturbation, inject_class_mutation
from src.injector.class_mutation import KITTI_CLASS_CONFUSION

IMAGE_SHAPE = (375, 1242)


@pytest.fixture
def boxes():
    return [
        {"class": "Car", "bbox": [100, 150, 200, 250], "object_id": "obj_0", "class_id": 0},
        {"class": "Pedestrian", "bbox": [0, 0, 40, 100], "object_id": "obj_1", "class_id": 1},
        {"class": "Cyclist", "bbox": [1180, 300, 1241, 374], "object_id": "obj_2", "class_id": 2},
    ]


class TestBoxPerturbation:
    @pytest.mark.parametrize("seed", range(50))
    def test_moves_exactly_one_box_inside_image(self, boxes, seed):
        modified, log = inject_box_perturbation(
            boxes, 30, image_shape=IMAGE_SHAPE, rng=random.Random(seed)
        )
        assert sum(a != b for a, b in zip(modified, boxes)) == 1
        assert modified[log["index"]] == log["perturbed_box"]
        x1, y1, x2, y2 = log["perturbed_box"]["bbox"]
        assert 0 <= x1 < x2 < IMAGE_SHAPE[1]
        assert 0 <= y1 < y2 < IMAGE_SHAPE[0]
        dx, dy = log["offset"]
        assert (dx, dy) != (0, 0)
        assert abs(dx) <= 30 and abs(dy) <= 30

    def test_preserves_size_metadata_and_input(self, boxes):
        snapshot = copy.deepcopy(boxes)
        modified, log = inject_box_perturbation(
            boxes, 15, image_shape=IMAGE_SHAPE, rng=random.Random(42)
        )
        old = log["original_box"]
        new = log["perturbed_box"]
        assert old["bbox"][2] - old["bbox"][0] == new["bbox"][2] - new["bbox"][0]
        assert old["bbox"][3] - old["bbox"][1] == new["bbox"][3] - new["bbox"][1]
        assert new["object_id"] == old["object_id"]
        assert new["class_id"] == old["class_id"]
        assert boxes == snapshot
        assert modified is not boxes

    def test_seed_and_custom_error_id_are_reproducible(self, boxes):
        a = inject_box_perturbation(
            boxes, 15, image_shape=IMAGE_SHAPE, rng=random.Random(7), error_id="ERR_007"
        )
        b = inject_box_perturbation(
            boxes, 15, image_shape=IMAGE_SHAPE, rng=random.Random(7), error_id="ERR_007"
        )
        assert a == b
        assert a[1]["injected_error_id"] == "ERR_007"

    def test_global_random_fallback(self, boxes):
        random.seed(123)
        a = inject_box_perturbation(boxes, 5, image_shape=IMAGE_SHAPE)
        random.seed(123)
        b = inject_box_perturbation(boxes, 5, image_shape=IMAGE_SHAPE)
        assert a == b

    @pytest.mark.parametrize(
        ("input_boxes", "noise", "shape"),
        [([], 5, IMAGE_SHAPE), ([{"class": "Car", "bbox": [0, 0, 1, 1]}], 0, IMAGE_SHAPE),
         ([{"class": "Car", "bbox": [0, 0, 1, 1]}], 5, None),
         ([{"class": "Car", "bbox": [0, 0, 99, 99]}], 5, (100, 100)),
         ([{"class": "Car", "bbox": [1, 2, 3]}], 5, IMAGE_SHAPE)],
    )
    def test_invalid_input_raises(self, input_boxes, noise, shape):
        with pytest.raises(ValueError):
            inject_box_perturbation(input_boxes, noise, image_shape=shape, rng=random.Random(0))


class TestClassMutation:
    @pytest.mark.parametrize("seed", range(30))
    def test_mutates_exactly_one_class_using_kitti_confusion(self, boxes, seed):
        modified, log = inject_class_mutation(boxes, rng=random.Random(seed))
        assert sum(a != b for a, b in zip(modified, boxes)) == 1
        assert log["mutated_class"] in KITTI_CLASS_CONFUSION[log["original_class"]]
        assert log["mutated_class"] != log["original_class"]
        assert log["mutated_box"]["bbox"] == log["original_box"]["bbox"]
        assert log["mutated_box"]["object_id"] == log["original_box"]["object_id"]

    def test_custom_confusion_does_not_mutate_input(self, boxes):
        car_only = [boxes[0]]
        snapshot = copy.deepcopy(car_only)
        modified, log = inject_class_mutation(
            car_only, {"Car": ["Van"]}, rng=random.Random(0), error_id="ERR_009"
        )
        assert log["original_class"] == "Car"
        assert log["mutated_class"] == "Van"
        assert log["injected_error_id"] == "ERR_009"
        assert modified[0]["class"] == "Van"
        assert car_only == snapshot

    def test_numeric_roboflow_labels_update_class_id(self):
        boxes = [{"class": "0", "class_id": 0, "bbox": [0, 0, 10, 10]}]
        modified, log = inject_class_mutation(boxes, rng=random.Random(0))
        assert modified[0]["class"] in {"1", "2"}
        assert modified[0]["class_id"] == int(modified[0]["class"])
        assert log["mutated_box"] == modified[0]

    def test_seed_is_reproducible(self, boxes):
        assert inject_class_mutation(boxes, rng=random.Random(42)) == inject_class_mutation(
            boxes, rng=random.Random(42)
        )

    def test_global_random_fallback(self, boxes):
        random.seed(123)
        a = inject_class_mutation(boxes)
        random.seed(123)
        b = inject_class_mutation(boxes)
        assert a == b

    @pytest.mark.parametrize(
        ("input_boxes", "confusion"),
        [([], None), ([{"class": "unknown", "bbox": [0, 0, 10, 10]}], None),
         ([{"class": "Car", "bbox": [0, 0, 10, 10]}], []),
         ([{"class": "Car", "bbox": [0, 0, 10, 10]}], {"Car": ["Car"]})],
    )
    def test_invalid_or_unusable_input_raises(self, input_boxes, confusion):
        with pytest.raises(ValueError):
            inject_class_mutation(input_boxes, confusion, rng=random.Random(0))
