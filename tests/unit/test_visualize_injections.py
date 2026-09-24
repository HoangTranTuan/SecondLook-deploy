from PIL import Image

from scripts.visualize_injections import get_affected_index, render_comparison


def test_get_affected_index_returns_none_when_index_is_missing() -> None:
    assert get_affected_index({"error_log": {}}) is None


def test_get_affected_index_accepts_numeric_string() -> None:
    assert get_affected_index({"error_log": {"index": "2"}}) == 2


def test_render_comparison_handles_missing_affected_index() -> None:
    source = Image.new("RGB", (100, 60), "white")
    box = {"object_id": "obj_0", "class": "Car", "bbox": [10, 10, 30, 30]}
    record = {
        "image_id": "000001",
        "error_type": "box_perturbation",
        "error_log": {"offset": [5, 0]},
        "original_boxes": [box],
        "modified_boxes": [{**box, "bbox": [15, 10, 35, 30]}],
    }

    comparison = render_comparison(source, record)

    assert comparison.size == (212, 182)
