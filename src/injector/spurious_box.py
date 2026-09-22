"""Kịch bản Spurious box: chèn 1 hộp rác ngẫu nhiên vào danh sách nhãn.

Hộp rác nằm hoàn toàn trong khung ảnh và có class lấy từ taxonomy KITTI
(ưu tiên các class đang có trong frame để hộp rác trông "hợp lý").
"""

import copy
import random

# Taxonomy chuẩn KITTI 2D (không tính DontCare).
KITTI_CLASSES = ["Car", "Van", "Truck", "Pedestrian", "Person_sitting", "Cyclist", "Tram", "Misc"]

# Hộp rác nhỏ hơn mức này (pixel) coi như vô nghĩa.
MIN_BOX_SIZE = 8
# Hộp rác không quá tỉ lệ này của chiều ảnh, tránh sinh hộp "phủ cả ảnh" quá lộ.
MAX_BOX_FRAC = 0.4


def inject_spurious_box(
    original_boxes: list,
    image_shape: tuple,
    rng: random.Random | None = None,
    error_id: str | None = None,
    classes: list | None = None,
) -> tuple:
    """Thêm 1 hộp rác ngẫu nhiên vào ``original_boxes``.

    INPUT:
      - original_boxes: [{'class': 'Car', 'bbox': [100, 150, 200, 250]}, ...]
      - image_shape: (height, width) để biết giới hạn sinh hộp rác
      - rng: ``random.Random`` đã seed (Hưởng truyền từ config để tái lập).
             Nếu None thì dùng module ``random`` toàn cục.
      - error_id: mã lỗi do main_injector cấp; None thì tự sinh.
      - classes: taxonomy dùng để chọn class hộp rác; None thì dùng ``KITTI_CLASSES``.
                 Label Roboflow chỉ có id "0".."6" nên main_injector truyền vào từ config.

    OUTPUT:
      - modified_boxes: danh sách được cộng thêm 1 hộp rác ngẫu nhiên (cuối list)
      - error_log: thông tin hộp rác vừa sinh
    """
    height, width = int(image_shape[0]), int(image_shape[1])
    if height <= MIN_BOX_SIZE or width <= MIN_BOX_SIZE:
        raise ValueError(f"image_shape {image_shape} quá nhỏ để sinh hộp rác")

    rng = rng if rng is not None else random

    # Sinh toạ độ [x1, y1, x2, y2] nằm trong ảnh, kích thước trong [MIN_BOX_SIZE, MAX_BOX_FRAC * chiều ảnh].
    max_w = max(MIN_BOX_SIZE, int(width * MAX_BOX_FRAC))
    max_h = max(MIN_BOX_SIZE, int(height * MAX_BOX_FRAC))
    x1 = rng.randint(0, width - MIN_BOX_SIZE - 1)
    y1 = rng.randint(0, height - MIN_BOX_SIZE - 1)
    x2 = rng.randint(x1 + MIN_BOX_SIZE, min(width - 1, x1 + max_w))
    y2 = rng.randint(y1 + MIN_BOX_SIZE, min(height - 1, y1 + max_h))

    # Ưu tiên class có sẵn trong frame; frame trống thì lấy toàn bộ taxonomy.
    taxonomy = list(classes) if classes else KITTI_CLASSES
    present = sorted({b["class"] for b in original_boxes if b.get("class") in taxonomy})
    cls = rng.choice(present or taxonomy)

    spurious = {"class": cls, "bbox": [x1, y1, x2, y2]}
    modified_boxes = copy.deepcopy(original_boxes)
    modified_boxes.append(spurious)
    index = len(modified_boxes) - 1

    error_log = {
        "error_type": "spurious_box",
        "injected_error_id": error_id or f"ERR_SPURIOUS_{index:04d}",
        "index": index,
        "injected_box": spurious,
        "image_shape": [height, width],
    }
    return modified_boxes, error_log
