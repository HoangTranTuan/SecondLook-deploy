from pathlib import Path
from collections import Counter
import shutil


ALL_IMAGES_DIR = Path("data/all_images")
ALL_LABELS_DIR = Path("data/all_labels")

TRAIN_TXT = Path("data/ImageSets/train.txt")
VAL_TXT = Path("data/ImageSets/val.txt")

OUTPUT_DIR = Path("data/kitti_clean_split")


def extract_original_id(file_path: Path) -> str:
    """
    Ví dụ:
    000015_png.rf.abc123.jpg
        ->
    000015
    """
    return file_path.name.split("_", 1)[0]


def load_ids(txt_path: Path) -> set[str]:
    with open(txt_path, "r", encoding="utf-8") as f:
        return {
            line.strip()
            for line in f
            if line.strip()
        }


def find_label_for_image(image_path: Path) -> Path:
    """
    Ví dụ:
    image:
    000015_png.rf.abc123.jpg

    label:
    000015_png.rf.abc123.txt
    """
    label_name = image_path.stem + ".txt"
    return ALL_LABELS_DIR / label_name


def main():

    train_ids = load_ids(TRAIN_TXT)
    val_ids = load_ids(VAL_TXT)

    train_images_dir = OUTPUT_DIR / "train" / "images"
    train_labels_dir = OUTPUT_DIR / "train" / "labels"

    val_images_dir = OUTPUT_DIR / "val" / "images"
    val_labels_dir = OUTPUT_DIR / "val" / "labels"

    # Đảm bảo các thư mục tồn tại
    for folder in [
        train_images_dir,
        train_labels_dir,
        val_images_dir,
        val_labels_dir,
    ]:
        folder.mkdir(parents=True, exist_ok=True)

    image_files = sorted(
        p
        for p in ALL_IMAGES_DIR.iterdir()
        if p.is_file()
    )

    image_ids = [
        extract_original_id(path)
        for path in image_files
    ]

    # ==============================
    # KIỂM TRA DATASET
    # ==============================

    counter = Counter(image_ids)

    duplicated_ids = [
        image_id
        for image_id, count in counter.items()
        if count > 1
    ]

    image_id_set = set(image_ids)

    unknown_ids = image_id_set - train_ids - val_ids
    missing_train = train_ids - image_id_set
    missing_val = val_ids - image_id_set

    print("=== DATASET CHECK ===")
    print(f"Images       : {len(image_files)}")
    print(f"Unique IDs   : {len(image_id_set)}")
    print(f"Train IDs    : {len(train_ids)}")
    print(f"Val IDs      : {len(val_ids)}")
    print()
    print(f"Duplicate IDs: {len(duplicated_ids)}")
    print(f"Unknown IDs  : {len(unknown_ids)}")
    print(f"Missing train: {len(missing_train)}")
    print(f"Missing val  : {len(missing_val)}")

    if (
        len(image_files) != 7481
        or len(image_id_set) != 7481
        or duplicated_ids
        or unknown_ids
        or missing_train
        or missing_val
    ):
        raise RuntimeError(
            "Dataset không hợp lệ. Dừng split."
        )

    print("\nPASS: Toàn bộ ID khớp với ImageSets.")

    # ==============================
    # COPY DATA
    # ==============================

    train_count = 0
    val_count = 0

    for image_path in image_files:

        original_id = extract_original_id(image_path)

        label_path = find_label_for_image(image_path)

        if not label_path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy label cho {image_path.name}"
            )

        if original_id in train_ids:

            shutil.copy2(
                image_path,
                train_images_dir / image_path.name,
            )

            shutil.copy2(
                label_path,
                train_labels_dir / label_path.name,
            )

            train_count += 1

        elif original_id in val_ids:

            shutil.copy2(
                image_path,
                val_images_dir / image_path.name,
            )

            shutil.copy2(
                label_path,
                val_labels_dir / label_path.name,
            )

            val_count += 1

    print("\n=== SPLIT RESULT ===")
    print(f"Train copied: {train_count}")
    print(f"Val copied  : {val_count}")

    if train_count == 3712 and val_count == 3769:
        print("\nPASS: Clean split hoàn tất.")
    else:
        raise RuntimeError(
            "Số lượng split không đúng."
        )


if __name__ == "__main__":
    main()