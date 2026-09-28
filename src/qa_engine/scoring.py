"""
T-009: Raw Score cho 3 module lõi.

Đầu vào là file matched_objects.json (do luồng association sinh ra). Module này
chỉ giao tiếp qua file, không import code của yolo_runner/association.

Box dùng định dạng pixel [x1, y1, x2, y2], giống data_harness.label_loader.

Ba module:
    geometry  : 1 - IoU(original_box, reference_box), chỉ chấm cặp đã ghép.
    class     : nhãn gốc khác nhãn tham chiếu, chỉ chấm cặp đã ghép.
    existence : vật thể không ghép được -> thiếu box (missing) hoặc thừa box (spurious).
"""

import json
from pathlib import Path

REQUIRED_FIELDS = (
    "sequence_id",
    "frame_id",
    "object_id",
    "original_box",
    "original_class",
    "reference_box",
    "reference_class",
    "is_matched",
)

MODULES = ("geometry", "class", "existence")

# Tên loại lỗi trùng với taxonomy của injector để đối chiếu Error Ground Truth.
MODULE_ERROR_TYPES = {
    "geometry": "box_perturbation",
    "class": "class_mutation",
}
MISSING_BOX = "missing_box"
SPURIOUS_BOX = "spurious_box"


def _validate_box(box, field: str, where: str) -> None:
    if box is None:
        return

    if not isinstance(box, list | tuple) or len(box) != 4:
        raise ValueError(f"{where}: {field} phải là [x1, y1, x2, y2], nhận {box!r}")

    x1, y1, x2, y2 = box
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"{where}: {field} có kích thước không hợp lệ {box!r}")


def validate_matched_object(obj: dict, position: int = 0) -> None:
    where = f"matched_objects[{position}]"

    missing = [field for field in REQUIRED_FIELDS if field not in obj]
    if missing:
        raise ValueError(f"{where}: thiếu trường {missing}")

    if not isinstance(obj["is_matched"], bool):
        raise ValueError(f"{where}: is_matched phải là bool")

    _validate_box(obj["original_box"], "original_box", where)
    _validate_box(obj["reference_box"], "reference_box", where)

    has_original = obj["original_box"] is not None
    has_reference = obj["reference_box"] is not None

    if obj["is_matched"] and not (has_original and has_reference):
        raise ValueError(f"{where}: cặp đã ghép phải có cả original_box và reference_box")

    if not obj["is_matched"] and has_original == has_reference:
        raise ValueError(f"{where}: vật thể chưa ghép phải có đúng một trong original_box/reference_box")


def load_matched_objects(path: str | Path) -> list[dict]:
    """
    Đọc matched_objects.json.

    Chấp nhận list object ở gốc, hoặc object có khóa "objects" / "matched_objects".
    """

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy matched_objects: {path}")

    with path.open(encoding="utf-8") as f:
        payload = json.load(f)

    if isinstance(payload, dict):
        objects = payload.get("objects", payload.get("matched_objects"))
    else:
        objects = payload

    if not isinstance(objects, list):
        raise ValueError(f"{path}: không tìm thấy danh sách matched objects")

    for position, obj in enumerate(objects):
        validate_matched_object(obj, position)

    return objects


def box_iou(box_a: list[float], box_b: list[float]) -> float:
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])

    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - intersection

    if union <= 0:
        return 0.0

    return intersection / union


def _reference_confidence(obj: dict) -> float | None:
    confidence = (obj.get("details") or {}).get("reference_confidence")

    if confidence is None:
        return None

    return min(1.0, max(0.0, float(confidence)))


def _result(raw_score: float | None = None, abstain_reason: str | None = None) -> dict:
    return {"raw_score": raw_score, "abstain_reason": abstain_reason}


def score_geometry(obj: dict) -> dict:
    if not obj["is_matched"]:
        return _result(abstain_reason="unmatched")

    return _result(raw_score=1.0 - box_iou(obj["original_box"], obj["reference_box"]))


def score_class(obj: dict) -> dict:
    if not obj["is_matched"]:
        return _result(abstain_reason="unmatched")

    if obj["original_class"] is None or obj["reference_class"] is None:
        return _result(abstain_reason="missing_class")

    if str(obj["original_class"]) == str(obj["reference_class"]):
        return _result(raw_score=0.0)

    # Model tham chiếu càng tự tin thì bất đồng nhãn càng đáng nghi.
    confidence = _reference_confidence(obj)
    return _result(raw_score=1.0 if confidence is None else confidence)


def score_existence(obj: dict) -> dict:
    if obj["is_matched"]:
        return _result(abstain_reason="matched")

    if obj["original_box"] is None:
        # Model thấy vật thể nhưng nhãn gốc không có -> nghi thiếu box.
        confidence = _reference_confidence(obj)
        result = _result(raw_score=1.0 if confidence is None else confidence)
        result["error_type"] = MISSING_BOX
        return result

    # Nhãn gốc có box nhưng model không thấy -> nghi thừa box.
    result = _result(raw_score=1.0)
    result["error_type"] = SPURIOUS_BOX
    return result


SCORERS = {
    "geometry": score_geometry,
    "class": score_class,
    "existence": score_existence,
}


def score_object(obj: dict) -> dict[str, dict]:
    """
    Trả về kết quả từng module:

        {"geometry": {"raw_score": 0.12, "abstain_reason": None}, ...}

    raw_score là None khi module không chấm (abstain).
    """

    return {module: SCORERS[module](obj) for module in MODULES}


def module_error_type(module: str, module_result: dict) -> str:
    return module_result.get("error_type") or MODULE_ERROR_TYPES[module]
