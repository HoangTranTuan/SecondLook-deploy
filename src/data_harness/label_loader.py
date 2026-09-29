import math
import re
from collections.abc import Mapping
from pathlib import Path

from PIL import Image


def extract_original_id(file_path: Path) -> str:
    """
    Ví dụ:
    000015_png.rf.abc123.txt
        ->
    000015
    """
    match = re.match(r"^(\d{6})_", file_path.name)

    if not match:
        raise ValueError(f"Không thể lấy KITTI ID từ tên file: {file_path.name}")

    return match.group(1)


def yolo_to_xyxy(
    bbox_yolo: list[float],
    image_shape: tuple[int, int],
) -> list[int]:
    """
    Convert YOLO normalized bbox:

        [x_center, y_center, width, height]

    thành pixel bbox:

        [x1, y1, x2, y2]

    image_shape:
        (height, width)
    """

    height, width = image_shape

    if height <= 1 or width <= 1:
        raise ValueError(f"image_shape không hợp lệ: {image_shape}")

    x_center, y_center, box_width, box_height = bbox_yolo

    x_center_px = x_center * width
    y_center_px = y_center * height

    box_width_px = box_width * width
    box_height_px = box_height * height

    x1 = math.floor(x_center_px - box_width_px / 2)
    y1 = math.floor(y_center_px - box_height_px / 2)

    x2 = math.ceil(x_center_px + box_width_px / 2)
    y2 = math.ceil(y_center_px + box_height_px / 2)

    # Giữ bbox nằm hoàn toàn trong ảnh.
    x1 = max(0, min(x1, width - 2))
    y1 = max(0, min(y1, height - 2))

    x2 = max(x1 + 1, min(x2, width - 1))
    y2 = max(y1 + 1, min(y2, height - 1))

    return [x1, y1, x2, y2]


def load_yolo_label(
    label_path: Path,
    image_shape: tuple[int, int],
    class_names: Mapping[int, str] | None = None,
) -> list[dict]:
    """
    Đọc một file label YOLO.

    Input mỗi dòng:

        class_id x_center y_center width height

    Output mỗi object:

        {
            "object_id": "obj_0",
            "class": "2",
            "class_id": 2,
            "bbox_yolo": [...],
            "bbox": [x1, y1, x2, y2]
        }
    """

    objects = []

    with label_path.open(
        encoding="utf-8",
    ) as f:
        for line in f:
            line = line.strip()

            if not line:
                continue

            parts = line.split()

            if len(parts) != 5:
                raise ValueError(f"Label không hợp lệ: {label_path} -> {line}")

            class_id = int(parts[0])

            bbox_yolo = [
                float(parts[1]),
                float(parts[2]),
                float(parts[3]),
                float(parts[4]),
            ]

            bbox = yolo_to_xyxy(
                bbox_yolo,
                image_shape,
            )

            object_index = len(objects)
            class_name = (class_names or {}).get(
                class_id,
                str(class_id),
            )

            objects.append(
                {
                    "object_id": f"obj_{object_index}",
                    "class": class_name,
                    "class_id": class_id,
                    "bbox_yolo": bbox_yolo,
                    "bbox": bbox,
                }
            )

    return objects


def find_matching_image(
    label_path: Path,
    images_dir: Path,
) -> Path:
    """
    Tìm image tương ứng với label.

    Ví dụ:

    label:
    000015_png.rf.abc.txt

    image:
    000015_png.rf.abc.jpg
    """

    stem = label_path.stem

    supported_extensions = [
        ".jpg",
        ".jpeg",
        ".png",
    ]

    for extension in supported_extensions:
        candidate = images_dir / f"{stem}{extension}"

        if candidate.exists():
            return candidate

    raise FileNotFoundError(f"Không tìm thấy image cho label: {label_path.name}")


def load_split_data(
    images_dir: str | Path,
    labels_dir: str | Path,
    class_names: Mapping[int, str] | None = None,
) -> dict[str, dict]:
    """
    Load toàn bộ image + label của một split.

    Output:

    {
        "000015": {
            "image_path": "...jpg",
            "image_shape": (height, width),
            "objects": [...]
        }
    }
    """

    images_dir = Path(images_dir)
    labels_dir = Path(labels_dir)

    if not images_dir.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục images: {images_dir}")
    if not labels_dir.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục labels: {labels_dir}")

    dataset = {}

    for label_path in sorted(labels_dir.glob("*.txt")):
        image_path = find_matching_image(
            label_path,
            images_dir,
        )

        with Image.open(image_path) as image:
            width, height = image.size

        image_shape = (height, width)

        image_id = extract_original_id(label_path)

        objects = load_yolo_label(
            label_path,
            image_shape,
            class_names,
        )

        if image_id in dataset:
            raise ValueError(f"Trùng KITTI image ID {image_id}: {label_path}")

        dataset[image_id] = {
            "image_path": str(image_path),
            "image_shape": image_shape,
            "objects": objects,
        }

    return dataset
