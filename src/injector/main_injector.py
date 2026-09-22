"""Chạy 4 kịch bản chèn lỗi, sinh Error Ground Truth và ảnh minh hoạ.

Cách chạy (từ thư mục gốc repo):

    python -m src.injector.main_injector                 # dùng KITTI nếu có, không thì frame demo
    python -m src.injector.main_injector --num-frames 5  # giới hạn số frame
    python -m src.injector.main_injector --demo          # ép dùng frame demo tự sinh

Đầu ra:
  - images/<scenario>/<frame_id>.png   : ảnh gốc (trên) và ảnh sau khi chèn lỗi (dưới)
  - data/error_injected/<scenario>.json: error_log của từng frame (Error Ground Truth)

Kịch bản của Đại (box_perturbation, class_mutation) được tự động chạy khi
module tương ứng tồn tại; chưa có thì bỏ qua và in cảnh báo.
"""

import argparse
import copy
import hashlib
import json
import random
from collections.abc import Callable
from pathlib import Path

import yaml
from PIL import Image, ImageDraw

from src.injector.missing_box import inject_missing_box
from src.injector.spurious_box import inject_spurious_box

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "config.yaml"

# Màu vẽ (RGB)
COLOR_KEEP = (0, 200, 0)  # hộp không đổi
COLOR_REMOVED = (255, 140, 0)  # hộp bị xoá (chỉ có ở ảnh gốc)
COLOR_ADDED = (255, 0, 0)  # hộp mới / bị sửa (chỉ có ở ảnh sau chèn lỗi)
COLOR_TEXT_BG = (0, 0, 0)

# Màu tô vật thể trong frame demo
DEMO_FILL = {
    "Car": (70, 130, 180),
    "Van": (100, 149, 237),
    "Truck": (72, 61, 139),
    "Pedestrian": (205, 92, 92),
    "Cyclist": (218, 165, 32),
    "Tram": (128, 0, 128),
}


# ------------------------------------------------------------------ config


def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


# ------------------------------------------------------------------ frames


def parse_kitti_label(label_path: Path) -> list:
    """Đọc file label_2/*.txt của KITTI -> [{'class', 'bbox'}], bỏ DontCare."""
    boxes = []
    for line in label_path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 8 or parts[0] == "DontCare":
            continue
        x1, y1, x2, y2 = (int(round(float(v))) for v in parts[4:8])
        boxes.append({"class": parts[0], "bbox": [x1, y1, x2, y2]})
    return boxes


def load_kitti_frames(raw_dir: Path, limit: int) -> list:
    """Trả về [(frame_id, PIL.Image, boxes)] từ data/raw_kitti/{image_2,label_2}."""
    image_dir, label_dir = raw_dir / "image_2", raw_dir / "label_2"
    if not image_dir.is_dir() or not label_dir.is_dir():
        return []
    frames = []
    for img_path in sorted(image_dir.glob("*.png"))[:limit]:
        label_path = label_dir / f"{img_path.stem}.txt"
        if not label_path.exists():
            continue
        frames.append((img_path.stem, Image.open(img_path).convert("RGB"), parse_kitti_label(label_path)))
    return frames


def make_demo_frame(frame_id: str, image_shape: tuple, rng: random.Random) -> tuple:
    """Sinh 1 frame giả lập (nền đường + vài vật thể tô màu) để chạy khi chưa có KITTI."""
    h, w = image_shape
    img = Image.new("RGB", (w, h), (135, 180, 220))  # trời
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, h // 2, w, h], fill=(90, 90, 90))  # đường

    boxes = []
    for _ in range(rng.randint(3, 6)):
        cls = rng.choice(list(DEMO_FILL))
        bw, bh = rng.randint(40, 160), rng.randint(40, 120)
        x1 = rng.randint(0, w - bw - 1)
        y1 = rng.randint(h // 3, h - bh - 1)
        bbox = [x1, y1, x1 + bw, y1 + bh]
        draw.rectangle(bbox, fill=DEMO_FILL[cls])
        boxes.append({"class": cls, "bbox": bbox})
    return frame_id, img, boxes


# ------------------------------------------------------------------ drawing


def _draw_boxes(draw: ImageDraw.ImageDraw, boxes: list, other: list, diff_color: tuple, tag: str) -> None:
    """Vẽ boxes; hộp không xuất hiện trong `other` được tô `diff_color` + tag."""
    for b in boxes:
        changed = b not in other
        color = diff_color if changed else COLOR_KEEP
        draw.rectangle(b["bbox"], outline=color, width=3 if changed else 2)
        label = f"{b['class']}{' [' + tag + ']' if changed else ''}"
        x1, y1 = b["bbox"][0], b["bbox"][1]
        tw = draw.textlength(label)
        draw.rectangle([x1, max(0, y1 - 14), x1 + tw + 4, y1], fill=COLOR_TEXT_BG)
        draw.text((x1 + 2, max(0, y1 - 13)), label, fill=color)


def render_comparison(img: Image.Image, original: list, modified: list, title: str) -> Image.Image:
    """Ghép 2 panel: ảnh gốc (trên) và ảnh sau chèn lỗi (dưới)."""
    w, h = img.size
    header = 20
    canvas = Image.new("RGB", (w, (h + header) * 2), (30, 30, 30))

    top = img.copy()
    _draw_boxes(ImageDraw.Draw(top), original, modified, COLOR_REMOVED, "REMOVED")
    bottom = img.copy()
    _draw_boxes(ImageDraw.Draw(bottom), modified, original, COLOR_ADDED, "INJECTED")

    draw = ImageDraw.Draw(canvas)
    draw.text((4, 4), f"ORIGINAL  ({len(original)} boxes)", fill=(255, 255, 255))
    canvas.paste(top, (0, header))
    draw.text((4, h + header + 4), f"{title}  ({len(modified)} boxes)", fill=(255, 255, 255))
    canvas.paste(bottom, (0, h + 2 * header))
    return canvas


# ------------------------------------------------------------------ scenarios


def build_scenarios(cfg: dict, image_shape: tuple) -> dict[str, Callable]:
    """Map tên kịch bản -> hàm (boxes, rng, error_id) -> (modified, error_log)."""
    scenarios: dict[str, Callable] = {
        "spurious_box": lambda boxes, rng, eid: inject_spurious_box(boxes, image_shape, rng=rng, error_id=eid),
        "missing_box": lambda boxes, rng, eid: inject_missing_box(boxes, rng=rng, error_id=eid),
    }

    settings = cfg["injector_settings"]
    noise = settings["noise_levels"]["medium"]
    confusion = settings.get("class_confusion", {})

    # Kịch bản của Đại: chạy nếu module đã có, giữ đúng interface trong SOT.
    try:
        from src.injector.box_perturbation import inject_box_perturbation

        scenarios["box_perturbation"] = lambda boxes, rng, eid: inject_box_perturbation(boxes, noise)
    except ImportError:
        print("[warn] src/injector/box_perturbation.py chưa có -> bỏ qua kịch bản box_perturbation")
    try:
        from src.injector.class_mutation import inject_class_mutation

        scenarios["class_mutation"] = lambda boxes, rng, eid: inject_class_mutation(boxes, confusion)
    except ImportError:
        print("[warn] src/injector/class_mutation.py chưa có -> bỏ qua kịch bản class_mutation")
    return scenarios


# ------------------------------------------------------------------ main


def run(cfg: dict, frames: list, images_dir: Path, output_dir: Path) -> dict:
    """Chạy mọi kịch bản trên mọi frame. Trả về {scenario: [error_log...]}."""
    settings = cfg["injector_settings"]
    seed = settings["global_seed"]
    image_shape = tuple(cfg["dataset"]["image_shape"])
    versions = cfg.get("model_versions", {})

    ground_truth: dict = {}
    for name, fn in build_scenarios(cfg, image_shape).items():
        rng = random.Random(seed)  # mỗi kịch bản 1 rng riêng, cùng seed -> tái lập
        (images_dir / name).mkdir(parents=True, exist_ok=True)
        logs = []
        for i, (frame_id, img, boxes) in enumerate(frames):
            if not boxes and name != "spurious_box":
                continue  # frame trống thì chỉ chèn được hộp rác
            fshape = (img.height, img.width)
            if fshape != image_shape and name == "spurious_box":
                modified, log = inject_spurious_box(boxes, fshape, rng=rng, error_id=f"ERR_{name.upper()}_{i:04d}")
            else:
                modified, log = fn(copy.deepcopy(boxes), rng, f"ERR_{name.upper()}_{i:04d}")

            log = {"frame_id": frame_id, "versions": versions, **log}
            logs.append(log)
            render_comparison(img, boxes, modified, name.upper()).save(images_dir / name / f"{frame_id}.png")

        output_dir.mkdir(parents=True, exist_ok=True)
        out_file = output_dir / f"{name}.json"
        out_file.write_text(json.dumps(logs, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
        checksum = hashlib.sha256(out_file.read_bytes()).hexdigest()[:16]
        print(f"[ok] {name:<18} {len(logs):>3} frames -> {images_dir / name}/  | {out_file.name} sha256={checksum}")
        ground_truth[name] = logs
    return ground_truth


def main() -> None:
    parser = argparse.ArgumentParser(description="Label Guardian - chạy các kịch bản chèn lỗi")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--num-frames", type=int, default=5)
    parser.add_argument("--demo", action="store_true", help="Ép dùng frame demo tự sinh thay vì KITTI")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ds, settings = cfg["dataset"], cfg["injector_settings"]
    image_shape = tuple(ds["image_shape"])

    frames = [] if args.demo else load_kitti_frames(ROOT / ds.get("raw_dir", "data/raw_kitti"), args.num_frames)
    if not frames:
        print(f"[info] Không tìm thấy KITTI trong {ds.get('raw_dir')} -> dùng {args.num_frames} frame demo")
        demo_rng = random.Random(settings["global_seed"])
        frames = [make_demo_frame(f"demo_{i:06d}", image_shape, demo_rng) for i in range(args.num_frames)]

    run(
        cfg,
        frames,
        ROOT / settings.get("images_dir", "images"),
        ROOT / settings.get("output_dir", "data/error_injected"),
    )


if __name__ == "__main__":
    main()
