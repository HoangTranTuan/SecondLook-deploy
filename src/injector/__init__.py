"""Bộ chèn lỗi giả lập (Injector) cho Label Guardian.

Mỗi kịch bản là một hàm thuần, nhận ``original_boxes`` và trả về
``(modified_boxes, error_log)``. Input KHÔNG bị mutate.

Định dạng box: ``{"class": "Car", "bbox": [x1, y1, x2, y2]}``.
"""

from src.injector.missing_box import inject_missing_box
from src.injector.spurious_box import inject_spurious_box

__all__ = ["inject_missing_box", "inject_spurious_box"]
