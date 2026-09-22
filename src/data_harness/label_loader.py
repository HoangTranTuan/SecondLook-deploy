from pathlib import Path


def load_yolo_label(label_path: Path) -> list[dict]:
    """
    Đọc một file label YOLO.

    Format mỗi dòng:
    class_id x_center y_center width height
    """

    objects = []

    with label_path.open("r", encoding="utf-8") as f:
        for object_index, line in enumerate(f):
            line = line.strip()

            if not line:
                continue

            parts = line.split()

            if len(parts) != 5:
                raise ValueError(
                    f"Label không hợp lệ: {label_path} -> {line}"
                )

            class_id, x_center, y_center, width, height = parts

            objects.append(
                {
                    "object_id": f"obj_{object_index}",
                    "class_id": int(class_id),
                    "bbox_yolo": [
                        float(x_center),
                        float(y_center),
                        float(width),
                        float(height),
                    ],
                }
            )

    return objects


def load_split_labels(labels_dir: str | Path) -> dict[str, list[dict]]:
    """
    Load toàn bộ label trong một split.

    Return:
    {
        "000015": [
            {
                "object_id": "obj_0",
                "class_id": 2,
                "bbox_yolo": [...]
            }
        ]
    }
    """

    labels_dir = Path(labels_dir)

    dataset = {}

    for label_path in sorted(labels_dir.glob("*.txt")):

        # Ví dụ:
        # 000015_png.rf.xyz.txt
        # ->
        # 000015
        image_id = label_path.name.split("_", 1)[0]

        dataset[image_id] = load_yolo_label(label_path)

    return dataset


if __name__ == "__main__":

    train_labels = load_split_labels(
        "data/kitti_clean_split/train/labels"
    )

    print("=== LABEL LOADER CHECK ===")
    print(f"Train images loaded: {len(train_labels)}")

    first_image_id = next(iter(train_labels))

    print(f"Example image ID   : {first_image_id}")
    print(f"Objects            : {train_labels[first_image_id]}")

    print("\nPASS: YOLO labels load được.")
