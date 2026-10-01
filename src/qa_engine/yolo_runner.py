"""T-007: Chạy YOLO Reference Model trên KITTI và xuất kết quả ghép."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import yaml

from src.core.config import DEFAULT_CONFIG_PATH, load_config
from src.data_harness.label_loader import load_split_data
from src.qa_engine.association import associate_objects

DEFAULT_ERROR_GROUND_TRUTH_PATH = Path(
    "data/error_injected/error_ground_truth.json"
)


def ensure_torchvision_compat() -> None:
    """
    Khắc phục lỗi 'RuntimeError: operator torchvision::nms does not exist' khi
    torchvision và torch bị lệch phiên bản ABI hoặc thiếu C++ extension trên CPU.
    Tự động đăng ký NMS thuần PyTorch vào torchvision để Ultralytics YOLOv8 chạy mượt mà.
    """
    import sys
    import types

    # 1. Kiểm tra xem torchvision hiện tại có import và chạy nms bình thường không
    try:
        import torchvision
        import torchvision.ops
        import torch
        b = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
        s = torch.tensor([0.9])
        _ = torchvision.ops.nms(b, s, 0.5)
        return  # Hoạt động bình thường
    except Exception:
        pass

    def pure_torch_nms(boxes, scores, iou_threshold: float):
        import torch
        if boxes.numel() == 0:
            return torch.empty((0,), dtype=torch.int64, device=boxes.device)
        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 2]
        y2 = boxes[:, 3]
        areas = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
        order = scores.argsort(descending=True)
        keep = []
        while order.numel() > 0:
            i = order[0].item()
            keep.append(i)
            if order.numel() == 1:
                break
            xx1 = torch.maximum(x1[i], x1[order[1:]])
            yy1 = torch.maximum(y1[i], y1[order[1:]])
            xx2 = torch.minimum(x2[i], x2[order[1:]])
            yy2 = torch.minimum(y2[i], y2[order[1:]])
            w = torch.clamp(xx2 - xx1, min=0)
            h = torch.clamp(yy2 - yy1, min=0)
            inter = w * h
            union = areas[i] + areas[order[1:]] - inter
            ovr = torch.where(union > 0, inter / union, torch.zeros_like(inter))
            ids = (ovr <= iou_threshold).nonzero().squeeze(1)
            order = order[ids + 1]
        return torch.tensor(keep, dtype=torch.int64, device=boxes.device)

    # 2. Đăng ký operator vào PyTorch dispatcher nếu khả dụng
    try:
        import torch
        import torch.library
        lib = torch.library.Library("torchvision", "FRAGMENT")
        lib.define("nms(Tensor dets, Tensor scores, float iou_threshold) -> Tensor")
        lib.impl("nms", pure_torch_nms, "CPU")
    except Exception:
        pass

    # 3. Tạo mock torchvision module trong sys.modules để ultralytics warmup và nms không bị crash
    tv_mod = types.ModuleType("torchvision")
    tv_mod.__version__ = "0.19.0+cpu"
    tv_ops = types.ModuleType("torchvision.ops")
    tv_ops.nms = pure_torch_nms
    tv_mod.ops = tv_ops
    tv_mod.transforms = types.ModuleType("torchvision.transforms")
    tv_mod.io = types.ModuleType("torchvision.io")

    sys.modules["torchvision"] = tv_mod
    sys.modules["torchvision.ops"] = tv_ops
    sys.modules["torchvision.transforms"] = tv_mod.transforms
    sys.modules["torchvision.io"] = tv_mod.io


ensure_torchvision_compat()


def load_class_names(
    config_names: dict[int, str],
    data_yaml: Path | None,
) -> dict[int, str]:
    """Lấy mapping class từ config hoặc data.yaml của dataset."""
    names = config_names

    if data_yaml is not None:
        with data_yaml.open(encoding="utf-8") as file:
            content = yaml.safe_load(file)

        if not isinstance(content, dict) or "names" not in content:
            raise ValueError("data.yaml phải có trường names.")

        names = content["names"]

    if isinstance(names, list):
        names = dict(enumerate(names))

    if not isinstance(names, dict) or not names:
        raise ValueError(
            "Chưa có mapping lớp. Truyền --data-yaml tới data.yaml "
            "của dataset hoặc điền dataset.class_names trong config."
        )

    result = {int(key): str(value) for key, value in names.items()}

    if len(result) != len(names) or any(key < 0 for key in result):
        raise ValueError("Class ID không hợp lệ hoặc bị trùng.")

    if any(not name.strip() for name in result.values()):
        raise ValueError("Tên class không được rỗng.")

    if len(set(result.values())) != len(result):
        raise ValueError("Tên class phải duy nhất.")

    return result


class YOLOReferenceRunner:
    """Nạp trọng số một lần và chạy inference cho từng ảnh."""

    def __init__(
        self,
        weights: Path,
        *,
        confidence: float = 0.25,
        nms_iou: float = 0.7,
        image_size: int = 640,
        device: str = "cpu",
    ) -> None:
        if not weights.is_file():
            raise FileNotFoundError(f"Không tìm thấy trọng số: {weights}")

        if not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence phải thuộc [0, 1].")

        if not 0.0 <= nms_iou <= 1.0:
            raise ValueError("nms_iou phải thuộc [0, 1].")

        if image_size <= 0:
            raise ValueError("image_size phải lớn hơn 0.")

        ensure_torchvision_compat()
        from ultralytics import YOLO

        self.model = YOLO(str(weights))
        self.confidence = confidence
        self.nms_iou = nms_iou
        self.image_size = image_size
        self.device = device

    def predict(self, image_path: str | Path) -> list[dict]:
        """Trả về bbox pixel, class và confidence."""
        result = self.model.predict(
            source=str(image_path),
            conf=self.confidence,
            iou=self.nms_iou,
            imgsz=self.image_size,
            device=self.device,
            verbose=False,
            save=False,
        )[0]

        if result.boxes is None:
            raise ValueError("Model không trả bounding box detection.")

        boxes = result.boxes.xyxy.cpu().tolist()
        scores = result.boxes.conf.cpu().tolist()
        class_ids = result.boxes.cls.int().cpu().tolist()

        return [
            {
                "object_id": f"ref_{index}",
                "bbox": [float(value) for value in box],
                "class": str(result.names[class_id]),
                "class_id": int(class_id),
                "confidence": float(score),
            }
            for index, (box, score, class_id) in enumerate(
                zip(boxes, scores, class_ids)
            )
        ]


def _injected_class_id(obj: dict, name_to_id: dict[str, int]) -> int:
    """class là nguồn sự thật sau class_mutation; class_id chỉ là dự phòng."""
    class_name = str(obj.get("class", ""))

    if class_name in name_to_id:
        return name_to_id[class_name]

    if class_name.isdigit():
        return int(class_name)

    if "class_id" in obj:
        return int(obj["class_id"])

    raise ValueError(f"Không xác định được class của box chèn lỗi: {obj}")


def apply_injected_labels(
    dataset: dict[str, dict],
    ground_truth_path: Path,
    class_names: dict[int, str],
    split: str,
) -> int:
    """
    Thay nhãn sạch của các frame bị chèn lỗi bằng modified_boxes.

    Chỉ thay nhãn; không ghi thông tin lỗi vào matched_objects để luồng
    chấm điểm không nhìn thấy Error Ground Truth.
    """
    if not ground_truth_path.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy Error Ground Truth: {ground_truth_path}. "
            "Chạy `python -m src.injector.main_injector` hoặc dùng --clean-labels."
        )

    with ground_truth_path.open(encoding="utf-8") as file:
        payload = json.load(file)

    if payload.get("split") != split:
        raise ValueError(
            f"Error Ground Truth thuộc split {payload.get('split')!r}, "
            f"nhưng đang chạy split {split!r}."
        )

    name_to_id = {name: class_id for class_id, name in class_names.items()}
    injected_frames: set[str] = set()

    for record in payload["errors"]:
        frame_id = str(record["frame_id"])

        if frame_id not in dataset:
            raise ValueError(f"Frame {frame_id} không có trong dataset.")

        if frame_id in injected_frames:
            raise ValueError(f"Frame {frame_id} bị chèn lỗi nhiều lần.")

        injected_frames.add(frame_id)

        objects = []
        used_ids: set[str] = set()

        for index, box in enumerate(record["modified_boxes"]):
            obj = copy.deepcopy(box)

            # Box rác (spurious) không có object_id gốc.
            object_id = str(
                obj.get("object_id")
                or record.get("object_id")
                or f"injected_{index}"
            )
            while object_id in used_ids:
                object_id = f"injected_{index}:{object_id}"
            used_ids.add(object_id)

            obj["object_id"] = object_id
            obj["class_id"] = _injected_class_id(obj, name_to_id)
            obj["class"] = class_names.get(
                obj["class_id"],
                str(obj["class_id"]),
            )
            objects.append(obj)

        dataset[frame_id]["objects"] = objects

    return len(injected_frames)


def run_pipeline(args: argparse.Namespace) -> Path:
    if not 0.0 < args.match_iou <= 1.0:
        raise ValueError("--match-iou phải thuộc (0, 1].")

    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit phải lớn hơn 0.")

    config = load_config(args.config)

    if args.split is not None:
        config.dataset.split = args.split

    class_names = load_class_names(
        config.dataset.class_names,
        args.data_yaml,
    )

    dataset = load_split_data(
        images_dir=config.dataset.images_dir,
        labels_dir=config.dataset.labels_dir,
        class_names=class_names,
    )

    if not dataset:
        raise ValueError("Dataset không chứa ảnh có nhãn.")

    if not args.clean_labels:
        injected_frames = apply_injected_labels(
            dataset,
            args.error_ground_truth,
            class_names,
            config.dataset.split,
        )
        print(
            f"Dùng nhãn đã chèn lỗi cho {injected_frames} frame "
            f"({args.error_ground_truth})."
        )

    # Không để class ID chưa biết biến thành tên dạng '0', '1', ...
    unknown_ids = {
        obj["class_id"]
        for sample in dataset.values()
        for obj in sample["objects"]
        if obj["class_id"] not in class_names
    }

    if unknown_ids:
        raise ValueError(f"Thiếu mapping cho class ID: {sorted(unknown_ids)}")

    sequence_map: dict = {}

    if args.sequence_map is not None:
        with args.sequence_map.open(encoding="utf-8") as file:
            sequence_map = json.load(file)

        if not isinstance(sequence_map, dict):
            raise ValueError("sequence-map phải là JSON object.")

        if any(
            value is not None and not isinstance(value, str)
            for value in sequence_map.values()
        ):
            raise ValueError("sequence_id phải là chuỗi hoặc null.")

    runner = YOLOReferenceRunner(
        weights=args.weights,
        confidence=args.confidence,
        nms_iou=args.nms_iou,
        image_size=args.image_size,
        device=args.device,
    )

    # So sánh tên lớp, không giả định model và dataset cùng class ID.
    model_names = runner.model.names
    reference_names = set(
        model_names.values()
        if isinstance(model_names, dict)
        else model_names
    )

    missing_names = set(class_names.values()) - reference_names

    if missing_names:
        raise ValueError(
            "Taxonomy của model chưa tương thích dataset. "
            f"Model thiếu các lớp: {sorted(missing_names)}. "
            "Hãy dùng trọng số KITTI phù hợp; không tự đổi class ID."
        )

    samples = sorted(dataset.items())

    if args.limit is not None:
        samples = samples[: args.limit]

    matched_objects: list[dict] = []

    for index, (frame_id, sample) in enumerate(samples, start=1):
        references = runner.predict(sample["image_path"])

        records = associate_objects(
            original_objects=sample["objects"],
            reference_objects=references,
            frame_id=frame_id,
            sequence_id=sequence_map.get(frame_id),
            iou_threshold=args.match_iou,
        )

        for record in records:
            record["details"].update(
                {
                    "image_path": sample["image_path"],
                    "image_shape": list(sample["image_shape"]),
                    "dataset_split": config.dataset.split,
                    "reference_weights": str(args.weights),
                    "match_iou_threshold": args.match_iou,
                }
            )

        matched_objects.extend(records)

        print(
            f"[{index}/{len(samples)}] frame={frame_id} "
            f"original={len(sample['objects'])} "
            f"reference={len(references)} "
            f"matched={sum(item['is_matched'] for item in records)}"
        )

    output_path = args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Ghi file tạm rồi thay thế để tránh để lại JSON dang dở.
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(
            matched_objects,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    temporary_path.replace(output_path)

    print(f"\nĐã xuất {len(matched_objects)} object: {output_path}")
    return output_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Chạy YOLO + association trên KITTI."
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
    )
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data-yaml", type=Path)
    parser.add_argument("--split", choices=["train", "val"])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--nms-iou", type=float, default=0.7)
    parser.add_argument("--match-iou", type=float, default=0.3)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--sequence-map",
        type=Path,
        help="JSON ánh xạ frame_id sang sequence_id thật.",
    )
    parser.add_argument(
        "--error-ground-truth",
        type=Path,
        default=DEFAULT_ERROR_GROUND_TRUTH_PATH,
        help="Nhãn đã chèn lỗi (modified_boxes) dùng thay nhãn sạch.",
    )
    parser.add_argument(
        "--clean-labels",
        action="store_true",
        help="Chạy trên nhãn sạch, bỏ qua Error Ground Truth.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/qa_results/matched_objects.json"),
    )

    return parser


if __name__ == "__main__":
    run_pipeline(build_parser().parse_args())
