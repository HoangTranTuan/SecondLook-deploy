"""T-008: Ghép annotation và YOLO prediction bằng linear assignment."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


def box_iou(box_a: list[float], box_b: list[float]) -> float:
    """Tính IoU với tọa độ pixel [x1, y1, x2, y2]."""
    a = np.asarray(box_a, dtype=float)
    b = np.asarray(box_b, dtype=float)

    for box in (a, b):
        if box.shape != (4,) or not np.isfinite(box).all():
            raise ValueError(f"Bounding box không hợp lệ: {box}")
        if box[2] <= box[0] or box[3] <= box[1]:
            raise ValueError(f"Bounding box phải có diện tích dương: {box}")

    left = max(a[0], b[0])
    top = max(a[1], b[1])
    right = min(a[2], b[2])
    bottom = min(a[3], b[3])

    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - intersection

    return float(intersection / union)


def associate_objects(
    original_objects: list[dict],
    reference_objects: list[dict],
    *,
    frame_id: str,
    sequence_id: str | None = None,
    iou_threshold: float = 0.3,
) -> list[dict]:
    """
    Ghép một-một theo vị trí.

    Mỗi object đầu vào:
        {
            "object_id": "...",
            "class": "Car",
            "bbox": [x1, y1, x2, y2],
            "confidence": 0.95,  # chỉ cần ở reference
        }

    Ưu tiên số cặp hợp lệ lớn nhất, sau đó tối đa tổng IoU.
    Cặp dưới ngưỡng bị loại ngay trong bài toán assignment.
    """
    if not 0.0 < iou_threshold <= 1.0:
        raise ValueError("iou_threshold phải thuộc khoảng (0, 1].")

    for objects in (original_objects, reference_objects):
        ids = [str(obj["object_id"]) for obj in objects]
        if len(ids) != len(set(ids)):
            raise ValueError("object_id bị trùng trong cùng một frame.")

        for obj in objects:
            box_iou(obj["bbox"], obj["bbox"])
            if not isinstance(obj["class"], str):
                raise ValueError("Tên class phải là chuỗi.")

    n_original = len(original_objects)
    n_reference = len(reference_objects)

    ious = np.zeros((n_original, n_reference), dtype=float)

    for i, original in enumerate(original_objects):
        for j, reference in enumerate(reference_objects):
            ious[i, j] = box_iou(original["bbox"], reference["bbox"])

    matches: dict[int, int] = {}

    if n_original and n_reference:
        # Các cột giả cho phép annotation không ghép với prediction nào.
        # Bonus bảo đảm ưu tiên số cặp hợp lệ trước tổng IoU.
        bonus = min(n_original, n_reference) + 1.0
        scores = np.zeros(
            (n_original, n_reference + n_original),
            dtype=float,
        )

        valid = ious >= iou_threshold
        scores[:, :n_reference] = np.where(valid, bonus + ious, -bonus)

        rows, cols = linear_sum_assignment(-scores)

        for row, col in zip(rows.tolist(), cols.tolist()):
            if col < n_reference and valid[row, col]:
                matches[row] = col

    output: list[dict] = []

    for i, original in enumerate(original_objects):
        reference_index = matches.get(i)
        reference = (
            reference_objects[reference_index]
            if reference_index is not None
            else None
        )

        output.append(
            {
                "sequence_id": sequence_id,
                "frame_id": str(frame_id),
                "object_id": str(original["object_id"]),
                "original_box": [
                    float(value) for value in original["bbox"]
                ],
                "original_class": original["class"],
                "reference_box": (
                    [float(value) for value in reference["bbox"]]
                    if reference is not None
                    else None
                ),
                "reference_class": (
                    reference["class"] if reference is not None else None
                ),
                "is_matched": reference is not None,
                "details": {
                    "status": (
                        "matched"
                        if reference is not None
                        else "unmatched_original"
                    ),
                    "iou": (
                        float(ious[i, reference_index])
                        if reference_index is not None
                        else None
                    ),
                    "reference_object_id": (
                        str(reference["object_id"])
                        if reference is not None
                        else None
                    ),
                    "reference_confidence": (
                        reference.get("confidence")
                        if reference is not None
                        else None
                    ),
                    "class_agreement": (
                        original["class"] == reference["class"]
                        if reference is not None
                        else None
                    ),
                },
            }
        )

    used_references = set(matches.values())
    used_ids = {item["object_id"] for item in output}

    for j, reference in enumerate(reference_objects):
        if j in used_references:
            continue

        # Prediction không có annotation vẫn cần một ID riêng.
        object_id = f"reference_only:{reference['object_id']}"
        while object_id in used_ids:
            object_id = f"reference_only:{object_id}"
        used_ids.add(object_id)

        output.append(
            {
                "sequence_id": sequence_id,
                "frame_id": str(frame_id),
                "object_id": object_id,
                "original_box": None,
                "original_class": None,
                "reference_box": [
                    float(value) for value in reference["bbox"]
                ],
                "reference_class": reference["class"],
                "is_matched": False,
                "details": {
                    "status": "unmatched_reference",
                    "iou": None,
                    "reference_object_id": str(reference["object_id"]),
                    "reference_confidence": reference.get("confidence"),
                    "class_agreement": None,
                },
            }
        )

    return output
