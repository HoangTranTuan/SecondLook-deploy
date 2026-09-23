"""Render side-by-side comparisons for injected KITTI annotations."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from src.core.config import AppConfig, load_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]

AFFECTED_COLOR = "#ef4444"
TEXT_COLOR = "#ffffff"
HEADER_COLOR = "#111827"
CLASS_COLORS = {
    "0": "#16a34a",
    "Car": "#16a34a",
    "1": "#2563eb",
    "Van": "#2563eb",
    "2": "#d97706",
    "Truck": "#d97706",
    "3": "#9333ea",
    "Pedestrian": "#9333ea",
    "4": "#0f766e",
    "Person_sitting": "#0f766e",
    "5": "#db2777",
    "Cyclist": "#db2777",
    "6": "#4d7c0f",
    "Tram": "#4d7c0f",
    "7": "#c2410c",
    "Misc": "#c2410c",
}
FALLBACK_CLASS_COLORS = tuple(dict.fromkeys(CLASS_COLORS.values()))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Vẽ box gốc và box sau inject cạnh nhau.",
    )
    parser.add_argument(
        "--ground-truth",
        type=Path,
        default=PROJECT_ROOT / "data/error_injected/error_ground_truth.json",
        help="File error_ground_truth.json do main_injector sinh ra.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "data/error_injected/visualizations",
        help="Thư mục lưu ảnh so sánh.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Số record đầu tiên cần vẽ (mặc định: 5).",
    )
    return parser.parse_args()


def load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", size)
    except OSError:
        return ImageFont.load_default()


def find_image(config: AppConfig, image_id: str) -> Path:
    candidates = sorted(config.dataset.images_dir.glob(f"{image_id}_*"))
    candidates = [
        path
        for path in candidates
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]
    if not candidates:
        raise FileNotFoundError(
            f"Không tìm thấy ảnh {image_id} trong {config.dataset.images_dir}",
        )
    return candidates[0]


def label_for(box: dict[str, Any], index: int) -> str:
    class_name = str(box.get("class", "?"))
    object_id = str(box.get("object_id", f"obj_{index}"))
    return f"{object_id}: {class_name}"


def color_for_class(class_name: Any) -> str:
    """Return a stable color so the same class always has the same color."""
    key = str(class_name)
    if key in CLASS_COLORS:
        return CLASS_COLORS[key]

    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return FALLBACK_CLASS_COLORS[digest[0] % len(FALLBACK_CLASS_COLORS)]


def get_affected_index(record: dict[str, Any]) -> int | None:
    """Return a valid affected index, or ``None`` for incomplete records."""
    error_log = record.get("error_log")
    if not isinstance(error_log, dict):
        return None

    raw_index = error_log.get("index")
    if isinstance(raw_index, bool):
        return None

    try:
        index = int(raw_index)
    except (TypeError, ValueError):
        return None

    return index if index >= 0 else None


def draw_boxes(
    image: Image.Image,
    boxes: list[dict[str, Any]],
    *,
    affected_index: int | None,
) -> Image.Image:
    rendered = image.copy()
    draw = ImageDraw.Draw(rendered)
    font = load_font(16)

    for index, box in enumerate(boxes):
        bbox = box.get("bbox")
        if not isinstance(bbox, list) or len(bbox) != 4:
            continue

        color = (
            AFFECTED_COLOR
            if index == affected_index
            else color_for_class(box.get("class", "?"))
        )
        xy = tuple(int(value) for value in bbox)
        draw.rectangle(xy, outline=color, width=4)

        label = label_for(box, index)
        text_bbox = draw.textbbox((xy[0], xy[1]), label, font=font)
        text_width = text_bbox[2] - text_bbox[0]
        text_height = text_bbox[3] - text_bbox[1]
        label_top = max(0, xy[1] - text_height - 6)
        draw.rectangle(
            (xy[0], label_top, xy[0] + text_width + 8, label_top + text_height + 6),
            fill=color,
        )
        draw.text(
            (xy[0] + 4, label_top + 2),
            label,
            fill=TEXT_COLOR,
            font=font,
        )

    return rendered


def error_summary(record: dict[str, Any]) -> str:
    log = record["error_log"]
    error_type = record["error_type"]

    if error_type == "box_perturbation":
        dx, dy = log["offset"]
        return f"box_perturbation: offset=({dx}, {dy}) px"
    if error_type == "class_mutation":
        return f"class_mutation: {log['original_class']} -> {log['mutated_class']}"
    if error_type == "spurious_box":
        return f"spurious_box: added class={log['injected_box'].get('class', '?')}"
    if error_type == "missing_box":
        return f"missing_box: removed class={log['removed_box'].get('class', '?')}"
    return error_type


def render_comparison(image: Image.Image, record: dict[str, Any]) -> Image.Image:
    error_type = record["error_type"]
    affected_index = get_affected_index(record)

    original_affected = None if error_type == "spurious_box" else affected_index
    modified_affected = None if error_type == "missing_box" else affected_index

    original = draw_boxes(
        image,
        record["original_boxes"],
        affected_index=original_affected,
    )
    modified = draw_boxes(
        image,
        record["modified_boxes"],
        affected_index=modified_affected,
    )

    gap = 12
    header_height = 78
    footer_height = 44
    canvas = Image.new(
        "RGB",
        (original.width * 2 + gap, header_height + original.height + footer_height),
        HEADER_COLOR,
    )
    canvas.paste(original, (0, header_height))
    canvas.paste(modified, (original.width + gap, header_height))

    draw = ImageDraw.Draw(canvas)
    heading_font = load_font(24)
    detail_font = load_font(18)
    image_id = record["image_id"]

    draw.text((16, 10), f"ORIGINAL - image {image_id}", fill=TEXT_COLOR, font=heading_font)
    draw.text(
        (original.width + gap + 16, 10),
        f"AFTER INJECTION - {error_type}",
        fill=TEXT_COLOR,
        font=heading_font,
    )
    draw.text(
        (16, 46),
        f"boxes: {len(record['original_boxes'])}",
        fill=TEXT_COLOR,
        font=detail_font,
    )
    draw.text(
        (original.width + gap + 16, 46),
        f"boxes: {len(record['modified_boxes'])}",
        fill=TEXT_COLOR,
        font=detail_font,
    )
    draw.text(
        (16, header_height + original.height + 12),
        f"Highlighted change - {error_summary(record)}",
        fill=AFFECTED_COLOR,
        font=detail_font,
    )
    return canvas


def main() -> None:
    args = parse_args()
    if args.limit <= 0:
        raise ValueError("--limit phải lớn hơn 0")

    config = load_config()
    ground_truth_path = args.ground_truth.resolve()
    output_dir = args.output_dir.resolve()

    with ground_truth_path.open(encoding="utf-8") as file:
        payload = json.load(file)

    records = payload.get("errors", [])[: args.limit]
    if not records:
        raise ValueError(f"Không có error record trong {ground_truth_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    output_paths: list[Path] = []

    for position, record in enumerate(records, start=1):
        image_path = find_image(config, record["image_id"])
        with Image.open(image_path) as source:
            comparison = render_comparison(source.convert("RGB"), record)

        output_path = output_dir / (
            f"{position:02d}_{record['image_id']}_{record['error_type']}.jpg"
        )
        comparison.save(output_path, quality=95)
        output_paths.append(output_path)

    print(f"Rendered {len(output_paths)} comparison images:")
    for output_path in output_paths:
        print(f"- {output_path}")


if __name__ == "__main__":
    main()
