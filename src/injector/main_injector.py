import hashlib
import json
import random
from pathlib import Path

from src.core.config import AppConfig, load_config
from src.data_harness.label_loader import load_split_data
from src.injector.box_perturbation import inject_box_perturbation
from src.injector.class_mutation import inject_class_mutation
from src.injector.missing_box import inject_missing_box
from src.injector.spurious_box import inject_spurious_box

PROJECT_ROOT = Path(__file__).resolve().parents[2]


ERROR_TYPES = [
    "box_perturbation",
    "class_mutation",
    "spurious_box",
    "missing_box",
]


def deterministic_seed(
    global_seed: int,
    image_id: str,
    error_type: str,
) -> int:
    """
    Sinh seed ổn định cho từng image + error type.
    Không dùng hash() của Python vì hash() có thể thay đổi giữa process.
    """
    raw = f"{global_seed}:{image_id}:{error_type}"

    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()

    return int(digest[:16], 16)


def build_error_id(
    image_id: str,
    error_type: str,
) -> str:
    """
    Ví dụ:
    ERR_000015_MISSING_BOX
    """
    return f"ERR_{image_id}_{error_type.upper()}"


def select_images(
    split_data: dict,
    injection_ratio: float,
    global_seed: int,
) -> list[str]:
    """
    Chọn một tập ảnh deterministic để inject.

    Chỉ chọn frame có ít nhất một object vì
    3/4 injector cần bounding box gốc.
    """

    eligible_ids = sorted(image_id for image_id, sample in split_data.items() if sample["objects"])

    target_count = round(len(split_data) * injection_ratio)

    if len(eligible_ids) < target_count:
        raise RuntimeError(f"Không đủ ảnh có object để inject. Cần {target_count}, chỉ có {len(eligible_ids)}.")

    rng = random.Random(global_seed)

    return sorted(
        rng.sample(
            eligible_ids,
            target_count,
        )
    )


def collect_dataset_classes(
    split_data: dict,
) -> list[str]:
    """
    Thu thập các class thực sự xuất hiện
    trong dataset đã load.
    """

    classes = {str(obj["class"]) for sample in split_data.values() for obj in sample["objects"] if "class" in obj}

    if not classes:
        raise RuntimeError("Không tìm thấy class nào trong dataset.")

    return sorted(classes)


def get_object_id(
    error_type: str,
    error_log: dict,
) -> str:
    """
    Lấy object_id liên quan đến lỗi để phục vụ
    kiểm tra Error Ground Truth.
    """

    if error_type == "box_perturbation":
        return error_log["original_box"].get(
            "object_id",
            f"obj_{error_log['index']}",
        )

    if error_type == "class_mutation":
        return error_log["original_box"].get(
            "object_id",
            f"obj_{error_log['index']}",
        )

    if error_type == "missing_box":
        return error_log["removed_box"].get(
            "object_id",
            f"obj_{error_log['index']}",
        )

    # Spurious box không có object gốc.
    return f"spurious_{error_log['index']}"


def inject_one(
    *,
    image_id: str,
    sample: dict,
    error_type: str,
    global_seed: int,
    noise_level: int,
    classes: list[str],
    class_confusion: dict[str, list[str]] | None = None,
    class_ids: dict[str, int] | None = None,
) -> dict:
    """
    Inject đúng một lỗi vào một frame.
    """

    original_boxes = sample["objects"]
    image_shape = sample["image_shape"]

    error_id = build_error_id(
        image_id,
        error_type,
    )

    local_seed = deterministic_seed(
        global_seed,
        image_id,
        error_type,
    )

    rng = random.Random(local_seed)

    if error_type == "box_perturbation":
        modified_boxes, error_log = inject_box_perturbation(
            original_boxes=original_boxes,
            noise_level=noise_level,
            image_shape=image_shape,
            rng=rng,
            error_id=error_id,
        )

    elif error_type == "class_mutation":
        modified_boxes, error_log = inject_class_mutation(
            original_boxes=original_boxes,
            class_confusion=class_confusion,
            rng=rng,
            error_id=error_id,
            class_ids=class_ids,
        )

    elif error_type == "spurious_box":
        modified_boxes, error_log = inject_spurious_box(
            original_boxes=original_boxes,
            image_shape=image_shape,
            rng=rng,
            error_id=error_id,
            classes=classes,
        )

    elif error_type == "missing_box":
        modified_boxes, error_log = inject_missing_box(
            original_boxes=original_boxes,
            rng=rng,
            error_id=error_id,
        )

    else:
        raise ValueError(f"Unknown error type: {error_type}")

    object_id = get_object_id(
        error_type,
        error_log,
    )

    return {
        "image_id": image_id,
        "frame_id": image_id,
        "object_id": object_id,
        "error_type": error_type,
        "injected_error_id": error_id,
        "seed": global_seed,
        "local_seed": local_seed,
        "image_shape": list(image_shape),
        "error_log": error_log,
        "original_boxes": original_boxes,
        "modified_boxes": modified_boxes,
    }


def save_error_ground_truth(
    records: list[dict],
    config: AppConfig,
) -> Path:
    output_dir = Path(config.injector_settings.output_dir)

    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_file = output_dir / "error_ground_truth.json"

    payload = {
        "dataset": config.dataset.name,
        "split": config.dataset.split,
        "global_seed": (config.injector_settings.global_seed),
        "injection_ratio": (config.injector_settings.injection_ratio),
        "noise_level": (config.injector_settings.noise_level),
        "noise_pixels": (config.injector_settings.active_noise_pixels),
        "injector_version": (config.model_versions.injector),
        "model_versions": config.model_versions.model_dump(),
        "total_errors": len(records),
        "errors": records,
    }

    with output_file.open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            payload,
            f,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )

        # Luôn có newline cuối file để checksum ổn định.
        f.write("\n")

    return output_file


def build_error_ground_truth_records(
    split_data: dict,
    config: AppConfig,
) -> list[dict]:
    global_seed = config.injector_settings.global_seed

    injection_ratio = config.injector_settings.injection_ratio

    noise_level = config.injector_settings.active_noise_pixels
    dataset_classes = collect_dataset_classes(split_data)

    selected_ids = select_images(
        split_data=split_data,
        injection_ratio=injection_ratio,
        global_seed=global_seed,
    )

    records = []

    for index, image_id in enumerate(selected_ids):
        # Chia tương đối đều bốn loại lỗi.
        error_type = ERROR_TYPES[index % len(ERROR_TYPES)]

        record = inject_one(
            image_id=image_id,
            sample=split_data[image_id],
            error_type=error_type,
            global_seed=global_seed,
            noise_level=noise_level,
            classes=dataset_classes,
            class_confusion=(config.injector_settings.class_confusion),
            class_ids={class_name: class_id for class_id, class_name in config.dataset.class_names.items()},
        )

        records.append(record)

    return records


def main() -> None:
    config = load_config()
    split_data = load_split_data(
        images_dir=config.dataset.images_dir,
        labels_dir=config.dataset.labels_dir,
        class_names=config.dataset.class_names,
    )
    records = build_error_ground_truth_records(
        split_data,
        config,
    )

    print("=== MAIN INJECTOR ===")
    print(f"Dataset split    : {config.dataset.split}")
    print(f"Dataset classes  : {collect_dataset_classes(split_data)}")
    print(f"Injection ratio  : {config.injector_settings.injection_ratio}")
    print(f"Selected images  : {len(records)}")
    print(f"Global seed      : {config.injector_settings.global_seed}")
    print(
        f"Noise level      : {config.injector_settings.noise_level} ({config.injector_settings.active_noise_pixels}px)"
    )

    output_path = save_error_ground_truth(
        records,
        config,
    )

    print("\n=== RESULT ===")
    print(f"Total errors     : {len(records)}")
    print(f"Saved            : {output_path}")

    print("\nPASS: Error Ground Truth đã được sinh.")


if __name__ == "__main__":
    main()
