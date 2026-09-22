"""Kịch bản Missing box: xoá ngẫu nhiên 1 hộp gốc khỏi danh sách nhãn."""

import copy
import random


def inject_missing_box(
    original_boxes: list,
    rng: random.Random | None = None,
    error_id: str | None = None,
) -> tuple:
    """Xoá ngẫu nhiên 1 hộp trong ``original_boxes``.

    INPUT:
      - original_boxes: [{'class': 'Car', 'bbox': [100, 150, 200, 250]}, ...]
      - rng: ``random.Random`` đã seed (Hưởng truyền từ config để tái lập).
             Nếu None thì dùng module ``random`` toàn cục.
      - error_id: mã lỗi do main_injector cấp; None thì tự sinh.

    OUTPUT:
      - modified_boxes: danh sách bị xoá đi 1 hộp
      - error_log: thông tin hộp vừa bị xoá (kèm vị trí gốc để đối chiếu)

    Raises:
      ValueError: nếu ``original_boxes`` rỗng (không có gì để xoá).
    """
    if not original_boxes:
        raise ValueError("original_boxes rỗng, không thể xoá hộp")

    rng = rng if rng is not None else random

    modified_boxes = copy.deepcopy(original_boxes)
    index = rng.randrange(len(modified_boxes))
    removed = modified_boxes.pop(index)

    error_log = {
        "error_type": "missing_box",
        "injected_error_id": error_id or f"ERR_MISSING_{index:04d}",
        "index": index,
        "removed_box": removed,
    }
    return modified_boxes, error_log
