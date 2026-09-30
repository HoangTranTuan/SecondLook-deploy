"""Bộ chèn lỗi giả lập (Injector) cho Label Guardian.

Mỗi kịch bản là một hàm thuần, nhận ``original_boxes`` và trả về
``(modified_boxes, error_log)``. Input KHÔNG bị mutate.

Định dạng box: ``{"class": "Car", "bbox": [x1, y1, x2, y2]}``.
"""

from src.injector.annotator_exporter import (
    build_annotator_labels,
    export_annotator_json,
    generate_annotator_data,
)
from src.injector.box_perturbation import inject_box_perturbation
from src.injector.class_mutation import inject_class_mutation
from src.injector.missing_box import inject_missing_box
from src.injector.spurious_box import inject_spurious_box

__all__ = [
    "inject_box_perturbation",
    "inject_class_mutation",
    "inject_missing_box",
    "inject_spurious_box",
    "build_annotator_labels",
    "generate_annotator_data",
    "export_annotator_json",
]
