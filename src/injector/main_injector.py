"""Chạy 4 kịch bản chèn lỗi, sinh Error Ground Truth và ảnh minh hoạ.

Cách chạy (từ thư mục gốc repo):

    python -m src.injector.main_injector                 # dùng data/kitti_clean_split nếu có, không thì frame demo
    python -m src.injector.main_injector --num-frames 5  # giới hạn số frame
    python -m src.injector.main_injector --split val     # đổi split (mặc định lấy từ config)
    python -m src.injector.main_injector --demo          # ép dùng frame demo tự sinh

Dữ liệu thật đọc từ output của ``src.data_harness.data_splitter`` (Roboflow export,
label YOLO) qua ``src.data_harness.label_loader`` - xem docs/datasets/DATA_SETUP.md.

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

from src.data_harness.label_loader import load_yolo_label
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


def extract_image_id(path: Path) -> str:
    """``000015_png.rf.abc.jpg`` -> ``000015`` (cùng quy ước với data_splitter/label_loader)."""
    return path.name.split("_", 1)[0]


def yolo_to_boxes(objects: list, image_size: tuple, class_names: dict) -> list:
    """Đổi object của ``label_loader`` (bbox YOLO chuẩn hoá) -> ``{'class', 'bbox'}`` pixel.

    Giữ thêm ``object_id`` / ``class_id`` để Reconciler đối chiếu ngược về nhãn gốc.
    ``class_names`` rỗng thì class là id dạng chuỗi (Roboflow export chỉ có "0".."6").
    """
    w, h = image_size
    boxes = []
    for obj in objects:
        xc, yc, bw, bh = obj["bbox_yolo"]
        x1 = int(round((xc - bw / 2) * w))
        y1 = int(round((yc - bh / 2) * h))
        x2 = int(round((xc + bw / 2) * w))
        y2 = int(round((yc + bh / 2) * h))
        bbox = [max(0, x1), max(0, y1), min(w - 1, x2), min(h - 1, y2)]
        cid = obj["class_id"]
        boxes.append(
            {"class": str(class_names.get(cid, cid)), "bbox": bbox, "object_id": obj["object_id"], "class_id": cid}
        )
    return boxes


def load_split_frames(split_dir: Path, limit: int, class_names: dict | None = None) -> list:
    """Trả về [(frame_id, PIL.Image, boxes)] từ ``<split_dir>/{images,labels}`` (clean split của Hưởng)."""
    image_dir, label_dir = split_dir / "images", split_dir / "labels"
    if not image_dir.is_dir() or not label_dir.is_dir():
        return []
    class_names = class_names or {}
    frames = []
    for img_path in sorted(p for p in image_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})[:limit]:
        label_path = label_dir / f"{img_path.stem}.txt"
        if not label_path.exists():
            continue
        img = Image.open(img_path).convert("RGB")
        frames.append(
            (extract_image_id(img_path), img, yolo_to_boxes(load_yolo_label(label_path), img.size, class_names))
        )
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


def class_taxonomy(cfg: dict) -> list | None:
    """Danh sách class hợp lệ cho hộp rác: tên trong ``class_names`` nếu có, không thì để kịch bản tự chọn."""
    names = cfg.get("dataset", {}).get("class_names") or {}
    return sorted(str(v) for v in names.values()) or None


def build_scenarios(cfg: dict) -> dict[str, Callable]:
    """Map tên kịch bản -> hàm (boxes, shape, rng, error_id) -> (modified, error_log).

    ``shape`` là (height, width) của frame thật (KITTI có nhiều cỡ ảnh), kịch bản
    nào không cần thì bỏ qua.
    """
    classes = class_taxonomy(cfg)
    scenarios: dict[str, Callable] = {
        "spurious_box": lambda boxes, shape, rng, eid: inject_spurious_box(
            boxes, shape, rng=rng, error_id=eid, classes=classes
        ),
        "missing_box": lambda boxes, shape, rng, eid: inject_missing_box(boxes, rng=rng, error_id=eid),
    }

    settings = cfg["injector_settings"]
    noise = settings["noise_levels"]["medium"]
    confusion = settings.get("class_confusion", {})

    # Kịch bản của Đại: chạy nếu module đã có, giữ đúng interface trong SOT.
    try:
        from src.injector.box_perturbation import inject_box_perturbation

        scenarios["box_perturbation"] = lambda boxes, shape, rng, eid: inject_box_perturbation(
            boxes, noise, image_shape=shape, rng=rng, error_id=eid
        )
    except ImportError:
        print("[warn] src/injector/box_perturbation.py chưa có -> bỏ qua kịch bản box_perturbation")
    try:
        from src.injector.class_mutation import inject_class_mutation

        scenarios["class_mutation"] = lambda boxes, shape, rng, eid: inject_class_mutation(
            boxes, confusion, rng=rng, error_id=eid
        )
    except ImportError:
        print("[warn] src/injector/class_mutation.py chưa có -> bỏ qua kịch bản class_mutation")
    return scenarios


# ------------------------------------------------------------------ main


def run(cfg: dict, frames: list, images_dir: Path, output_dir: Path) -> dict:
    """Chạy mọi kịch bản trên mọi frame. Trả về {scenario: [error_log...]}."""
    settings = cfg["injector_settings"]
    seed = settings["global_seed"]
    versions = cfg.get("model_versions", {})

    ground_truth: dict = {}
    for name, fn in build_scenarios(cfg).items():
        rng = random.Random(seed)  # mỗi kịch bản 1 rng riêng, cùng seed -> tái lập
        (images_dir / name).mkdir(parents=True, exist_ok=True)
        logs = []
        for i, (frame_id, img, boxes) in enumerate(frames):
            if not boxes and name != "spurious_box":
                continue  # frame trống thì chỉ chèn được hộp rác
            fshape = (img.height, img.width)  # dùng cỡ ảnh thật, không tin config
            modified, log = fn(copy.deepcopy(boxes), fshape, rng, f"ERR_{name.upper()}_{i:04d}")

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
    parser.add_argument("--split", default=None, help="train|val, mặc định lấy dataset.split trong config")
    parser.add_argument("--demo", action="store_true", help="Ép dùng frame demo tự sinh thay vì clean split")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ds, settings = cfg["dataset"], cfg["injector_settings"]
    image_shape = tuple(ds["image_shape"])
    split_dir = ROOT / ds.get("clean_split_dir", "data/kitti_clean_split") / (args.split or ds.get("split", "train"))

    frames = [] if args.demo else load_split_frames(split_dir, args.num_frames, ds.get("class_names"))
    if frames:
        print(f"[info] Đọc {len(frames)} frame từ {split_dir}")
    else:
        print(
            f"[info] Không tìm thấy clean split trong {split_dir} (xem docs/datasets/DATA_SETUP.md) -> dùng {args.num_frames} frame demo"
        )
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
