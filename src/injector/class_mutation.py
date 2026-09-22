"""Kịch bản Class mutation: tráo nhãn theo taxonomy KITTI 2D."""

import copy
import random

KITTI_CLASS_CONFUSION = {
    "Car": ["Van", "Truck"],
    "Van": ["Car", "Truck"],
    "Truck": ["Van", "Car"],
    "Pedestrian": ["Person_sitting", "Cyclist"],
    "Person_sitting": ["Pedestrian"],
    "Cyclist": ["Pedestrian"],
    "Tram": ["Truck"],
    "Misc": ["Car"],
    # Bản Roboflow trong Drive làm mất tên class và chỉ giữ id 0..6.
    # Thứ tự này theo taxonomy KITTI ở trên (bỏ Misc/id 7).
    "0": ["1", "2"],
    "1": ["0", "2"],
    "2": ["1", "0"],
    "3": ["4", "5"],
    "4": ["3"],
    "5": ["3"],
    "6": ["2"],
}


def inject_class_mutation(
    original_boxes: list,
    class_confusion: dict | None = None,
    rng: random.Random | None = None,
    error_id: str | None = None,
    class_ids: dict[str, int] | None = None,
) -> tuple:
    """Đổi class của một hộp sang class dễ nhầm hợp lệ trong taxonomy.

    Chỉ các hộp có ít nhất một nhãn thay thế khác nhãn gốc mới được chọn.
    Toạ độ và metadata khác của hộp được giữ nguyên.
    """
    if not original_boxes:
        raise ValueError("original_boxes rỗng, không thể tráo nhãn")
    if class_confusion is not None and not isinstance(class_confusion, dict):
        raise ValueError("class_confusion phải là dict")

    # Cho phép config chỉ override một phần taxonomy; các class còn lại vẫn
    # dùng luật KITTI mặc định thay vì làm cả pipeline dừng giữa chừng.
    confusion = {**KITTI_CLASS_CONFUSION, **(class_confusion or {})}
    eligible: list[tuple[int, list]] = []
    for index, box in enumerate(original_boxes):
        source = box.get("class")
        candidates = [candidate for candidate in confusion.get(source, []) if candidate != source]
        if candidates:
            eligible.append((index, candidates))

    if not eligible:
        raise ValueError("không có hộp nào có class nằm trong class_confusion")

    rng = rng if rng is not None else random
    index, candidates = rng.choice(eligible)
    modified_boxes = copy.deepcopy(original_boxes)
    original = copy.deepcopy(modified_boxes[index])
    mutated = copy.deepcopy(original)
    mutated["class"] = rng.choice(candidates)
    if "class_id" in mutated:
        if class_ids and mutated["class"] in class_ids:
            mutated["class_id"] = class_ids[mutated["class"]]
        elif str(mutated["class"]).isdigit():
            mutated["class_id"] = int(mutated["class"])
    modified_boxes[index] = mutated

    error_log = {
        "error_type": "class_mutation",
        "injected_error_id": error_id or f"ERR_CLASS_MUTATION_{index:04d}",
        "index": index,
        "original_class": original["class"],
        "mutated_class": mutated["class"],
        "original_box": original,
        "mutated_box": mutated,
    }
    return modified_boxes, error_log
