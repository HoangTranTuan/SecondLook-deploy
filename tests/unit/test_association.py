"""Association: ưu tiên số cặp hợp lệ trước, sau đó mới tối đa tổng IoU."""

import itertools
import random

import pytest

from src.qa_engine.association import associate_objects, box_iou

IOU_THRESHOLD = 0.3


def _objects(boxes: list[list[float]], prefix: str) -> list[dict]:
    return [
        {"object_id": f"{prefix}_{index}", "class": "Car", "bbox": box, "confidence": 0.9}
        for index, box in enumerate(boxes)
    ]


def _pairs(records: list[dict]) -> list[tuple[str, str]]:
    return [
        (record["object_id"], record["details"]["reference_object_id"])
        for record in records
        if record["is_matched"]
    ]


def _brute_force_best(original: list[list[float]], reference: list[list[float]]) -> tuple[int, float]:
    """(số cặp, tổng IoU) tốt nhất theo thứ tự từ điển, duyệt mọi phép gán."""
    best = (0, 0.0)
    slots = list(range(len(reference))) + [None] * len(original)

    for assignment in set(itertools.permutations(slots, len(original))):
        count, total = 0, 0.0
        for i, j in enumerate(assignment):
            if j is None:
                continue
            iou = box_iou(original[i], reference[j])
            if iou >= IOU_THRESHOLD:
                count += 1
                total += iou
        best = max(best, (count, round(total, 9)))

    return best


def _random_box(rng: random.Random) -> list[float]:
    # Box dồn trong vùng nhỏ để chồng lấn dày đặc, giống hàng xe đỗ.
    x1, y1 = rng.uniform(0, 60), rng.uniform(0, 60)
    return [x1, y1, x1 + rng.uniform(20, 50), y1 + rng.uniform(20, 50)]


def test_more_matches_beat_higher_total_iou():
    # Tham lam sẽ ghép o_0-r_0 (IoU cao) và bỏ o_1; đúng là o_0-r_1, o_1-r_0.
    original = [[0, 0, 100, 100], [60, 0, 160, 100]]
    reference = [[10, 0, 110, 100], [-50, 0, 50, 100]]

    records = associate_objects(
        _objects(original, "o"), _objects(reference, "r"), frame_id="000000", iou_threshold=IOU_THRESHOLD
    )

    assert sorted(_pairs(records)) == [("o_0", "r_1"), ("o_1", "r_0")]


@pytest.mark.parametrize("seed", range(200))
def test_dense_scenes_match_brute_force_optimum(seed):
    rng = random.Random(seed)
    original = [_random_box(rng) for _ in range(rng.randint(1, 5))]
    reference = [_random_box(rng) for _ in range(rng.randint(1, 5))]

    records = associate_objects(
        _objects(original, "o"), _objects(reference, "r"), frame_id="000000", iou_threshold=IOU_THRESHOLD
    )
    matched = [record for record in records if record["is_matched"]]
    result = (len(matched), round(sum(record["details"]["iou"] for record in matched), 9))

    assert result == _brute_force_best(original, reference)
