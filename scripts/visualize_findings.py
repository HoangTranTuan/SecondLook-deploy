"""Vẽ top findings của QA Engine.

Mặc định mỗi ảnh chỉ vẽ object đang bị báo lỗi (đỏ = nhãn gốc, xanh = YOLO);
header ghi số nhãn gốc / box YOLO / cặp ghép của cả frame. Thêm --context để
vẽ mờ mọi object khác trong frame khi cần soi kỹ.

Chạy:
    python -m scripts.visualize_findings \
        --findings data/qa_results/trial_20260928/final_findings.json \
        --limit 10 [--context]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from scripts.visualize_injections import find_image
from src.core.config import load_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]

ORIGINAL_COLOR = (239, 68, 68)  # đỏ: nhãn gốc
REFERENCE_COLOR = (34, 197, 94)  # xanh: box YOLO
CONTEXT_ALPHA = 190
TEXT_COLOR = "#ffffff"
HEADER_COLOR = "#111827"
MUTED_TEXT_COLOR = "#9ca3af"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Vẽ top findings của QA Engine.",
    )
    parser.add_argument(
        "--findings",
        type=Path,
        default=PROJECT_ROOT / "data/qa_results/final_findings.json",
        help="File final_findings.json do aggregation sinh ra.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Thư mục lưu ảnh (mặc định: top_findings_focus/ hoặc top_findings_context/ cạnh file findings).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=10,
        help="Số finding có điểm cao nhất cần vẽ (mặc định: 10).",
    )
    parser.add_argument(
        "--context",
        action="store_true",
        help="Vẽ mờ mọi nhãn gốc và box YOLO khác trong frame.",
    )
    return parser.parse_args()


# Font có dấu tiếng Việt (Linux, macOS, Windows); font mặc định của Pillow không có.
FONT_CANDIDATES = (
    "DejaVuSans-Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
    "arialbd.ttf",
)


def load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for font in FONT_CANDIDATES:
        try:
            return ImageFont.truetype(font, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def frame_summary(frame_findings: list[dict[str, Any]]) -> dict[str, int]:
    return {
        "original": sum(1 for item in frame_findings if item["original_box"]),
        "reference": sum(1 for item in frame_findings if item["suggestion_box"]),
        "matched": sum(1 for item in frame_findings if item["details"]["is_matched"]),
    }


def draw_box(
    draw: ImageDraw.ImageDraw,
    box: list[float] | None,
    color: tuple[int, int, int],
    *,
    width: int,
    alpha: int = 255,
) -> None:
    if box is None:
        return
    draw.rectangle(tuple(int(value) for value in box), outline=(*color, alpha), width=width)


def draw_tag(
    draw: ImageDraw.ImageDraw,
    box: list[float],
    text: str,
    color: tuple[int, int, int],
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
    *,
    below: bool = False,
) -> None:
    x1, y1, _, y2 = (int(value) for value in box)
    text_bbox = draw.textbbox((0, 0), text, font=font)
    text_width = text_bbox[2] - text_bbox[0]
    text_height = text_bbox[3] - text_bbox[1]
    top = y2 + 2 if below else max(0, y1 - text_height - 8)
    draw.rectangle((x1, top, x1 + text_width + 8, top + text_height + 6), fill=(*color, 230))
    draw.text((x1 + 4, top + 1), text, fill=TEXT_COLOR, font=font)


def render_finding(
    image: Image.Image,
    finding: dict[str, Any],
    frame_findings: list[dict[str, Any]],
    *,
    context: bool = False,
) -> Image.Image:
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    tag_font = load_font(15)

    # Ngữ cảnh: mọi object khác trong frame, nét mảnh và mờ.
    for other in frame_findings if context else []:
        if other is finding:
            continue
        draw_box(draw, other["original_box"], ORIGINAL_COLOR, width=2, alpha=CONTEXT_ALPHA)
        draw_box(draw, other["suggestion_box"], REFERENCE_COLOR, width=2, alpha=CONTEXT_ALPHA)

    # Finding đang xét: nét đậm, có nhãn class.
    details = finding["details"]
    draw_box(draw, finding["original_box"], ORIGINAL_COLOR, width=4)
    draw_box(draw, finding["suggestion_box"], REFERENCE_COLOR, width=4)
    if finding["original_box"]:
        draw_tag(draw, finding["original_box"], f"gốc: {details['original_class']}", ORIGINAL_COLOR, tag_font)
    if finding["suggestion_box"]:
        draw_tag(
            draw,
            finding["suggestion_box"],
            f"YOLO: {details['reference_class']}",
            REFERENCE_COLOR,
            tag_font,
            below=True,
        )

    rendered = Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")

    header_height = 84
    canvas = Image.new("RGB", (rendered.width, header_height + rendered.height), HEADER_COLOR)
    canvas.paste(rendered, (0, header_height))

    header = ImageDraw.Draw(canvas)
    heading_font = load_font(22)
    detail_font = load_font(16)
    summary = frame_summary(frame_findings)
    ground_truth = finding["injected_error_id"] or "-"
    iou = details["association"].get("iou")
    iou_text = f"  IoU={iou:.2f}" if iou is not None else ""

    header.text(
        (12, 8),
        f"#{details['rank']}  frame {finding['frame_id']}  {finding['object_id']}  "
        f"{finding['error_type']}  score={finding['aggregate_score']:.3f}",
        fill=TEXT_COLOR,
        font=heading_font,
    )
    header.text(
        (12, 38),
        f"{details['original_class']} -> {details['reference_class']}{iou_text}  GT={ground_truth}",
        fill=TEXT_COLOR,
        font=detail_font,
    )
    header.text(
        (12, 60),
        f"Frame: {summary['original']} nhãn gốc, {summary['reference']} box YOLO, "
        f"{summary['matched']} cặp ghép" + ("  |  nét mờ = object khác trong frame" if context else ""),
        fill=MUTED_TEXT_COLOR,
        font=detail_font,
    )
    return canvas


def build_grid(tiles: list[Image.Image], columns: int = 2, gap: int = 8) -> Image.Image:
    tile_width = max(tile.width for tile in tiles)
    tile_height = max(tile.height for tile in tiles)
    rows = (len(tiles) + columns - 1) // columns
    grid = Image.new(
        "RGB",
        (columns * tile_width + (columns - 1) * gap, rows * tile_height + (rows - 1) * gap),
        "#ffffff",
    )
    for index, tile in enumerate(tiles):
        row, column = divmod(index, columns)
        grid.paste(tile, (column * (tile_width + gap), row * (tile_height + gap)))
    return grid


def main() -> None:
    args = parse_args()
    if args.limit <= 0:
        raise ValueError("--limit phải lớn hơn 0")

    config = load_config()
    findings_path = args.findings.resolve()
    default_dir = "top_findings_context" if args.context else "top_findings_focus"
    output_dir = (args.output_dir or findings_path.parent / default_dir).resolve()

    with findings_path.open(encoding="utf-8") as file:
        findings = json.load(file)["findings"]

    if not findings:
        raise ValueError(f"Không có finding trong {findings_path}")

    findings_by_frame: dict[str, list[dict[str, Any]]] = {}
    for finding in findings:
        findings_by_frame.setdefault(str(finding["frame_id"]), []).append(finding)

    output_dir.mkdir(parents=True, exist_ok=True)
    tiles: list[Image.Image] = []

    for position, finding in enumerate(findings[: args.limit], start=1):
        frame_id = str(finding["frame_id"])
        with Image.open(find_image(config, frame_id)) as source:
            tile = render_finding(
                source.convert("RGB"),
                finding,
                findings_by_frame[frame_id],
                context=args.context,
            )

        output_path = output_dir / f"{position:02d}_{frame_id}_{finding['error_type']}.jpg"
        tile.save(output_path, quality=95)
        tiles.append(tile)

    grid_path = output_dir.with_suffix(".jpg")
    build_grid(tiles).save(grid_path, quality=90)

    print(f"Rendered {len(tiles)} findings -> {output_dir}")
    print(f"Grid: {grid_path}")


if __name__ == "__main__":
    main()
