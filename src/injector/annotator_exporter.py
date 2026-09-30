"""
Export annotator.json from Injector & Dataset annotations.
Author: Trần Tuấn Hoàng

This module loads the dataset and injector pipeline to produce `annotator.json`,
representing the annotator's labels (including injected simulation errors).
Structure:
{
  "dataset": "KITTI_2D",
  "split": "train",
  "total_labels": 19363,
  "labels": [
    {
      "frame_id": "000000",
      "object_id": "obj_0",
      "box": {
        "object_id": "obj_0",
        "class": "Pedestrian",
        "class_id": 3,
        "bbox": [712, 143, 811, 308]
      }
    },
    ...
  ]
}
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.core.config import AppConfig, load_config
from src.data_harness.label_loader import load_split_data

PROJECT_ROOT = Path(__file__).resolve().parents[2]

KITTI_CLASSES: Dict[int, str] = {
    0: "Car",
    1: "Van",
    2: "Truck",
    3: "Pedestrian",
    4: "Person_sitting",
    5: "Cyclist",
    6: "Tram",
    7: "Misc",
}


def build_annotator_labels(
    split_data: Dict[str, Any],
    injected_map: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    only_injected: bool = False,
    class_map: Optional[Dict[int, str]] = None,
) -> List[Dict[str, Any]]:
    """
    Build the list of annotator labels.
    If a frame has injected errors, uses the modified_boxes.
    Otherwise uses original_boxes.
    """
    mapping = class_map or KITTI_CLASSES
    injected = injected_map or {}
    labels: List[Dict[str, Any]] = []

    frame_ids = sorted(split_data.keys())
    if only_injected:
        frame_ids = [fid for fid in frame_ids if fid in injected]

    for frame_id in frame_ids:
        # Use modified boxes for injected frames, else original objects
        boxes = injected.get(frame_id, split_data[frame_id].get("objects", []))
        for obj in boxes:
            cid = obj.get("class_id")
            raw_class = obj.get("class")
            cname = raw_class

            # Map integer/digit class ID to human-readable class name if possible
            if cid is not None and cid in mapping:
                cname = mapping[cid]
            elif str(raw_class).isdigit() and int(raw_class) in mapping:
                cname = mapping[int(raw_class)]
                cid = int(raw_class)

            obj_id = obj.get("object_id") or f"obj_{len(labels)}"
            bbox = obj.get("bbox")

            label_entry = {
                "frame_id": str(frame_id),
                "object_id": str(obj_id),
                "box": {
                    "object_id": str(obj_id),
                    "class": str(cname),
                    "class_id": cid,
                    "bbox": bbox,
                },
            }
            labels.append(label_entry)

    return labels


def generate_annotator_data(
    config: Optional[AppConfig] = None,
    only_injected: bool = False,
) -> Dict[str, Any]:
    """Load config and split_data, then generate the annotator payload."""
    cfg = config or load_config()

    # Load split data from clean split
    split_data = load_split_data(
        images_dir=cfg.dataset.images_dir,
        labels_dir=cfg.dataset.labels_dir,
        class_names=cfg.dataset.class_names,
    )

    # Check for existing error ground truth
    gt_path = Path(cfg.injector_settings.output_dir)
    if not gt_path.is_absolute():
        gt_path = PROJECT_ROOT / gt_path
    gt_file = gt_path / "error_ground_truth.json"

    injected_map: Dict[str, List[Dict[str, Any]]] = {}
    if gt_file.exists():
        with open(gt_file, "r", encoding="utf-8") as f:
            gt_data = json.load(f)
        for err in gt_data.get("errors", []):
            injected_map[err["frame_id"]] = err.get("modified_boxes", [])

    labels = build_annotator_labels(
        split_data=split_data,
        injected_map=injected_map,
        only_injected=only_injected,
    )

    payload = {
        "dataset": cfg.dataset.name,
        "split": cfg.dataset.split,
        "total_labels": len(labels),
        "total_frames": len(split_data),
        "injected_frames_count": len(injected_map),
        "labels": labels,
    }
    return payload


DEFAULT_ANNOTATOR_PATH = PROJECT_ROOT / "tests" / "json" / "annotator.json"


def export_annotator_json(
    output_path: Optional[Path] = None,
    config: Optional[AppConfig] = None,
    only_injected: bool = False,
) -> Path:
    """Generate and write annotator.json to disk."""
    target_path = output_path or DEFAULT_ANNOTATOR_PATH
    payload = generate_annotator_data(config=config, only_injected=only_injected)

    target_path.parent.mkdir(parents=True, exist_ok=True)
    with open(target_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")

    return target_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Export annotator.json from Injector.")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_ANNOTATOR_PATH,
        help="Target path for annotator.json (defaults to tests/json/annotator.json)",
    )
    parser.add_argument(
        "--only-injected",
        action="store_true",
        help="Only export labels from frames with injected errors",
    )
    args = parser.parse_args()

    config = load_config()
    saved_path = export_annotator_json(
        output_path=args.output,
        config=config,
        only_injected=args.only_injected,
    )
    print(f"PASS: annotator.json đã được lưu tại: {saved_path}")


if __name__ == "__main__":
    main()
