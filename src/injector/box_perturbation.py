"""Kịch bản Box perturbation: dịch ngẫu nhiên một bounding box trong ảnh."""

import copy
import random


def inject_box_perturbation(
    original_boxes: list,
    noise_level: int,
    image_shape: tuple | None = None,
    rng: random.Random | None = None,
    error_id: str | None = None,
) -> tuple:
    """Dịch một hộp tối đa ``noise_level`` pixel mà không làm hộp ra ngoài ảnh.

    ``image_shape`` có dạng ``(height, width)``. Tham số này là bắt buộc trong
    pipeline thật; giá trị ``None`` chỉ được giữ để báo lỗi rõ ràng cho caller cũ.
    Kích thước hộp và mọi metadata (``object_id``, ``class_id``...) được bảo toàn.
    """
    if not original_boxes:
        raise ValueError("original_boxes rỗng, không thể dịch hộp")
    if not isinstance(noise_level, int) or isinstance(noise_level, bool) or noise_level <= 0:
        raise ValueError("noise_level phải là số nguyên dương")
    if image_shape is None or len(image_shape) != 2:
        raise ValueError("image_shape phải có dạng (height, width)")

    height, width = int(image_shape[0]), int(image_shape[1])
    if height <= 0 or width <= 0:
        raise ValueError("image_shape phải có chiều cao và chiều rộng dương")

    rng = rng if rng is not None else random
    modified_boxes = copy.deepcopy(original_boxes)
    index = rng.randrange(len(modified_boxes))
    original = copy.deepcopy(modified_boxes[index])

    bbox = original.get("bbox")
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise ValueError("bbox phải có dạng [x1, y1, x2, y2]")
    x1, y1, x2, y2 = map(int, bbox)
    if not (0 <= x1 < x2 < width and 0 <= y1 < y2 < height):
        raise ValueError(f"bbox {bbox} không hợp lệ với image_shape {image_shape}")

    min_dx = max(-noise_level, -x1)
    max_dx = min(noise_level, width - 1 - x2)
    min_dy = max(-noise_level, -y1)
    max_dy = min(noise_level, height - 1 - y2)
    x_count = max_dx - min_dx + 1
    y_count = max_dy - min_dy + 1
    total = x_count * y_count

    # (0, 0) luôn thuộc miền dịch. Chọn đều trong tất cả phương án còn lại
    # mà không tạo danh sách O(noise_level^2).
    if total <= 1:
        raise ValueError("bbox phủ toàn ảnh nên không thể dịch chuyển")
    zero_flat_index = (-min_dy) * x_count + (-min_dx)
    choice = rng.randrange(total - 1)
    if choice >= zero_flat_index:
        choice += 1
    dy = min_dy + choice // x_count
    dx = min_dx + choice % x_count

    perturbed = copy.deepcopy(original)
    perturbed["bbox"] = [x1 + dx, y1 + dy, x2 + dx, y2 + dy]
    modified_boxes[index] = perturbed

    error_log = {
        "error_type": "box_perturbation",
        "injected_error_id": error_id or f"ERR_BOX_PERTURBATION_{index:04d}",
        "index": index,
        "original_box": original,
        "perturbed_box": perturbed,
        "offset": [dx, dy],
        "noise_level": noise_level,
        "image_shape": [height, width],
    }
    return modified_boxes, error_log
