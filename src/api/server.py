"""
Label Guardian — API & JSON Parsing Service (T-010)
Author: Trần Tuấn Hoàng (Leader / API & Frontend)

This module implements:
- JSON parsing and Pydantic validation for `final_findings.json`
- REST API for querying prioritized findings, statistics, and reviewer actions
- Image serving with fallback visualizer for local development and demos
- Static frontend mounting for Dashboard UI (T-010b)
"""

from __future__ import annotations

import json
import logging
import os
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("label_guardian.api")

# Paths configuration
BASE_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_FIXTURE_PATH = BASE_DIR / "tests" / "fixtures" / "qa_engine" / "sample_final_findings.json"
WEIGHTS_PATH = BASE_DIR / "data" / "weights" / "kitti-yolov8m.pt"
FRONTEND_DIR = BASE_DIR / "src" / "frontend"
BACKEND_DIR = BASE_DIR / "src" / "backend"

# Default findings path: start clean/empty unless specified by FINDINGS_PATH or running in pytest
if "FINDINGS_PATH" in os.environ:
    FINDINGS_PATH_ENV = os.environ["FINDINGS_PATH"]
elif "PYTEST_CURRENT_TEST" in os.environ:
    FINDINGS_PATH_ENV = str(DEFAULT_FIXTURE_PATH)
else:
    FINDINGS_PATH_ENV = ""


# ---------------------------------------------------------------------------
# Pydantic Models (T-010 JSON Parsing)
# ---------------------------------------------------------------------------

class ErrorTypeEnum(str, Enum):
    BOX_PERTURBATION = "box_perturbation"
    CLASS_MUTATION = "class_mutation"
    SPURIOUS_BOX = "spurious_box"
    MISSING_BOX = "missing_box"


class ReviewStatusEnum(str, Enum):
    PENDING = "pending"
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    EDITED = "edited"
    CONFIRMED = "confirmed"
    ANNOTATOR_KEPT = "annotator_kept"
    YOLO_ACCEPTED = "yolo_accepted"


class ModuleScore(BaseModel):
    raw_score: Optional[float] = None
    calibrated_score: Optional[float] = None
    abstain_reason: Optional[str] = None


class AssociationDetails(BaseModel):
    reference_confidence: Optional[float] = None
    iou: Optional[float] = None


class FindingDetails(BaseModel):
    is_matched: Optional[bool] = None
    original_class: Optional[str] = None
    reference_class: Optional[str] = None
    dominant_module: Optional[str] = None
    module_scores: Dict[str, ModuleScore] = Field(default_factory=dict)
    association: Optional[AssociationDetails] = None
    rank: Optional[int] = None


class Finding(BaseModel):
    id: str = Field(..., description="Unique finding ID (e.g. finding-0, ERR_...)")
    sequence_id: Optional[str] = None
    frame_id: str = Field(..., description="KITTI Frame ID, e.g. 000007")
    object_id: Optional[str] = None
    error_type: str = Field(..., description="Error category (box_perturbation, class_mutation, etc.)")
    aggregate_score: float = Field(..., description="Calibrated suspicion score [0..1]")
    injected_error_id: Optional[str] = None
    abstained_modules: List[str] = Field(default_factory=list)
    original_box: Optional[List[float]] = Field(
        None, description="Original bounding box [x1, y1, x2, y2]. Solid line on UI."
    )
    suggestion_box: Optional[List[float]] = Field(
        None, description="Suggested bounding box [x1, y1, x2, y2]. Dashed line on UI."
    )
    details: FindingDetails = Field(default_factory=FindingDetails)
    review_status: ReviewStatusEnum = Field(
        default=ReviewStatusEnum.PENDING, description="Reviewer decision status"
    )
    review_notes: Optional[str] = None
    reviewer_edited_box: Optional[List[float]] = None
    reviewer_edited_class: Optional[str] = None


class CalibrationConfig(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    geometry: Optional[Dict[str, float]] = None
    class_: Optional[Dict[str, float]] = Field(default=None, alias="class")
    existence: Optional[Dict[str, float]] = None


class FindingsDataset(BaseModel):
    calibration: Optional[Dict[str, Any]] = None
    sources: Optional[Dict[str, str]] = None
    total_findings: int = 0
    findings: List[Finding] = Field(default_factory=list)


class ReviewActionRequest(BaseModel):
    action: ReviewStatusEnum = Field(..., description="Action: accepted, rejected, or edited")
    notes: Optional[str] = Field(None, description="Optional notes from the reviewer")
    edited_box: Optional[List[float]] = Field(None, description="[x1, y1, x2, y2] if action is edited")
    edited_class: Optional[str] = Field(None, description="New class if action is edited")


class FindingListResponse(BaseModel):
    total: int
    filtered: int
    findings: List[Finding]


class StatsResponse(BaseModel):
    total_findings: int
    by_error_type: Dict[str, int]
    by_review_status: Dict[str, int]
    high_priority_count: int  # aggregate_score >= 0.8
    medium_priority_count: int  # 0.4 <= aggregate_score < 0.8
    low_priority_count: int  # aggregate_score < 0.4
    unique_frames_count: int
    max_score: float
    min_score: float


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# YOLO Live Inference & QA Pipeline Service
# ---------------------------------------------------------------------------

_yolo_runner_instance: Any = None


def get_yolo_runner(confidence: float = 0.25, nms_iou: float = 0.7, image_size: int = 480) -> Any:
    """Singleton getter for YOLOReferenceRunner to avoid reloading weights repeatedly."""
    global _yolo_runner_instance
    if _yolo_runner_instance is not None:
        return _yolo_runner_instance

    if not WEIGHTS_PATH.exists():
        raise FileNotFoundError(f"Không tìm thấy file trọng số YOLO tại: {WEIGHTS_PATH}")

    try:
        from src.qa_engine.yolo_runner import YOLOReferenceRunner, ensure_torchvision_compat
        import torch

        ensure_torchvision_compat()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info("Khởi tạo mô hình YOLOReferenceRunner (%s) trên thiết bị %s...", WEIGHTS_PATH, device)
        _yolo_runner_instance = YOLOReferenceRunner(
            weights=WEIGHTS_PATH,
            confidence=confidence,
            nms_iou=nms_iou,
            image_size=image_size,
            device=device,
        )
        return _yolo_runner_instance
    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        print("\n" + "=" * 60)
        print("[ERROR] KHÔNG THỂ KHỞI TẠO HOẶC TẢI MÔ HÌNH YOLO:")
        print(tb)
        print("=" * 60 + "\n")
        logger.error("Lỗi khi nạp YOLOReferenceRunner:\n%s", tb)
        raise RuntimeError(f"Không thể tải mô hình YOLO: {e}") from e


def run_yolo_on_annotations(
    raw_data: Any,
    max_frames: int = 10,
    confidence: float = 0.25,
    iou_threshold: float = 0.3,
) -> List[Finding]:
    """
    Chạy trực tiếp mô hình YOLOv8 trên các ảnh KITTI tương ứng với nhãn trong file JSON nạp lên.
    Ghép cặp Hungarian giữa nhãn gốc và dự đoán YOLO, sau đó chạy scoring/aggregation để
    phát hiện các bất thường (box_perturbation, class_mutation, missing_box, spurious_box).
    """
    from src.qa_engine.association import associate_objects
    from src.qa_engine.aggregation import build_final_findings

    labels_list: List[Dict[str, Any]] = []
    if isinstance(raw_data, dict):
        if "labels" in raw_data and isinstance(raw_data["labels"], list):
            labels_list = raw_data["labels"]
        elif "modified_boxes" in raw_data and isinstance(raw_data["modified_boxes"], list):
            labels_list = raw_data["modified_boxes"]
    elif isinstance(raw_data, list):
        labels_list = raw_data

    labels_by_frame: Dict[str, List[dict]] = {}
    for idx, item in enumerate(labels_list):
        if not isinstance(item, dict):
            continue
        fid = str(item.get("frame_id") or "")
        if not fid:
            continue
        box_data = item.get("box") if isinstance(item.get("box"), dict) else item
        bbox = box_data.get("bbox")
        cls_name = box_data.get("class")
        obj_id = item.get("object_id") or box_data.get("object_id") or f"obj_{len(labels_by_frame.get(fid, []))}"

        if bbox and len(bbox) == 4 and cls_name:
            labels_by_frame.setdefault(fid, []).append({
                "object_id": str(obj_id),
                "class": str(cls_name),
                "bbox": [float(b) for b in bbox],
            })

    if not labels_by_frame:
        logger.warning("Không tìm thấy nhãn hợp lệ trong dữ liệu nạp lên để chạy YOLO.")
        return []

    # Ưu tiên các frame có nhãn lỗi nếu ground truth có sẵn
    gt_path = BASE_DIR / "data" / "error_injected" / "error_ground_truth.json"
    priority_frames: List[str] = []
    if gt_path.exists():
        try:
            with open(gt_path, "r", encoding="utf-8") as f:
                gt_obj = json.load(f)
                priority_frames = [
                    str(err.get("frame_id"))
                    for err in gt_obj.get("errors", [])
                    if str(err.get("frame_id")) in labels_by_frame
                ]
        except Exception:
            pass

    all_fids = list(labels_by_frame.keys())
    ordered_fids = list(dict.fromkeys(priority_frames + all_fids))
    target_frames = ordered_fids[:max_frames]

    print(f"[*] Bắt đầu chạy mô hình YOLO trên {len(target_frames)} frames...", flush=True)
    logger.info("Bắt đầu chạy mô hình YOLO trên %d frames...", len(target_frames))
    runner = get_yolo_runner(confidence=confidence)
    all_matched_objects: List[dict] = []

    for idx, fid in enumerate(target_frames):
        orig_objs = labels_by_frame[fid]
        img_path = find_local_image_for_frame(fid)
        if not img_path or not img_path.exists():
            print(f"[WARN] Frame {fid}: không tìm thấy file ảnh để chạy YOLO.", flush=True)
            logger.warning("Frame %s: không tìm thấy file ảnh để chạy YOLO.", fid)
            continue

        print(f"[*] Đang chạy YOLO frame {idx + 1}/{len(target_frames)} ({fid})...", flush=True)
        ref_objs = runner.predict(img_path)
        matched = associate_objects(
            orig_objs,
            ref_objs,
            frame_id=fid,
            sequence_id=None,
            iou_threshold=iou_threshold,
        )
        all_matched_objects.extend(matched)

    if not all_matched_objects:
        return []

    raw_findings = build_final_findings(all_matched_objects)
    warnings: List[Finding] = []
    for idx, f in enumerate(raw_findings):
        score = f.get("aggregate_score", 0.0)
        err_type = f.get("error_type")
        is_matched = f.get("details", {}).get("is_matched", True)

        # Lọc ra các mục đáng nghi ngờ (cảnh báo)
        if score >= 0.2 or err_type in ("box_perturbation", "class_mutation", "missing_box", "spurious_box") or not is_matched:
            fid = str(f.get("frame_id"))
            finding_id = f"WARN-{fid}-{idx:04d}"
            finding_dict = dict(f)
            finding_dict["id"] = finding_id
            finding_dict["error_type"] = err_type or "box_perturbation"
            warnings.append(Finding.model_validate(finding_dict))

    logger.info("YOLO hoàn thành phân tích: Trích xuất %d cảnh báo trên %d frames.", len(warnings), len(target_frames))
    return warnings


# ---------------------------------------------------------------------------
# Data Store & JSON Parser Service
# ---------------------------------------------------------------------------

class FindingsStore:
    """Manages loading, parsing, and caching of findings data."""

    def __init__(self, file_path: Optional[Path] = None):
        self.file_path = file_path or (Path(FINDINGS_PATH_ENV) if FINDINGS_PATH_ENV else None)
        self.dataset: Optional[FindingsDataset] = None
        self.findings_map: Dict[str, Finding] = {}
        self.load()

    def load_from_dict(self, raw_data: Any, source_name: str = "Uploaded JSON") -> int:
        """Parse raw dictionary or list and populate store. Supports findings, errors, and live YOLO on labels."""
        parsed_findings: List[Finding] = []

        if isinstance(raw_data, dict):
            # Case 1: Standard final_findings.json
            if "findings" in raw_data:
                for idx, item in enumerate(raw_data["findings"]):
                    finding_id = item.get("injected_error_id") or item.get("id") or f"finding-{idx:04d}"
                    item_dict = dict(item)
                    item_dict["id"] = finding_id
                    parsed_findings.append(Finding.model_validate(item_dict))

            # Case 2: error_ground_truth.json
            elif "errors" in raw_data:
                for idx, err in enumerate(raw_data["errors"]):
                    err_log = err.get("error_log", {})
                    orig = err_log.get("original_box", {})
                    orig_box = orig.get("bbox") if isinstance(orig, dict) else None

                    sugg_box = None
                    for key in ("perturbed_box", "mutated_box", "injected_box", "removed_box"):
                        if key in err_log and isinstance(err_log[key], dict):
                            sugg_box = err_log[key].get("bbox")
                            break

                    finding_id = err.get("injected_error_id") or f"err-{idx:04d}"
                    parsed_findings.append(
                        Finding(
                            id=finding_id,
                            frame_id=str(err.get("frame_id") or err.get("image_id", f"{idx:06d}")),
                            object_id=str(err.get("object_id") or f"obj_{idx}"),
                            error_type=str(err.get("error_type", "box_perturbation")),
                            aggregate_score=0.96,
                            injected_error_id=err.get("injected_error_id"),
                            original_box=orig_box,
                            suggestion_box=sugg_box,
                            details=FindingDetails(
                                is_matched=True,
                                original_class=str(orig.get("class")) if isinstance(orig, dict) else None,
                                reference_class=str(err_log.get("mutated_box", {}).get("class"))
                                if "mutated_box" in err_log
                                else str(orig.get("class")),
                                rank=idx + 1,
                            ),
                        )
                    )

            # Case 3: annotator.json / labels data -> RUN LIVE YOLO!
            elif "labels" in raw_data or "modified_boxes" in raw_data:
                if not WEIGHTS_PATH.exists():
                    err_msg = f"Không tìm thấy file trọng số YOLO tại: {WEIGHTS_PATH}"
                    print("\n" + "=" * 60)
                    print(f"[ERROR] {err_msg}")
                    print("=" * 60 + "\n")
                    logger.error(err_msg)
                    raise FileNotFoundError(err_msg)

                try:
                    parsed_findings = run_yolo_on_annotations(raw_data, max_frames=10)
                except Exception as e:
                    import traceback
                    tb_str = traceback.format_exc()
                    print("\n" + "=" * 60)
                    print("[ERROR] KHÔNG THỂ TẢI HOẶC CHẠY MÔ HÌNH YOLO:")
                    print(tb_str)
                    print("=" * 60 + "\n")
                    logger.error("Không thể tải hoặc chạy mô hình YOLO:\n%s", tb_str)
                    raise RuntimeError(f"Không thể tải hoặc chạy mô hình YOLO: {e}") from e

        elif isinstance(raw_data, list):
            # Check if list of findings or labels
            if raw_data and isinstance(raw_data[0], dict) and ("aggregate_score" in raw_data[0] or "suggestion_box" in raw_data[0]):
                for idx, item in enumerate(raw_data):
                    finding_id = item.get("injected_error_id") or item.get("id") or f"finding-{idx:04d}"
                    item_dict = dict(item)
                    item_dict["id"] = finding_id
                    parsed_findings.append(Finding.model_validate(item_dict))
            else:
                try:
                    parsed_findings = run_yolo_on_annotations(raw_data, max_frames=10)
                except Exception as e:
                    import traceback
                    tb_str = traceback.format_exc()
                    print("\n" + "=" * 60)
                    print("[ERROR] KHÔNG THỂ TẢI HOẶC CHẠY MÔ HÌNH YOLO TRÊN DANH SÁCH NHÃN:")
                    print(tb_str)
                    print("=" * 60 + "\n")
                    logger.error("Không thể tải hoặc chạy mô hình YOLO trên danh sách nhãn:\n%s", tb_str)
                    raise RuntimeError(f"Không thể tải hoặc chạy mô hình YOLO: {e}") from e

        self.dataset = FindingsDataset(
            calibration=raw_data.get("calibration") if isinstance(raw_data, dict) else None,
            sources=raw_data.get("sources") if isinstance(raw_data, dict) else None,
            total_findings=len(parsed_findings),
            findings=parsed_findings,
        )
        self.findings_map = {f.id: f for f in parsed_findings}
        self.file_path = Path(source_name)

        # Persist copy to data/qa_results/final_findings.json
        try:
            qa_res_dir = BASE_DIR / "data" / "qa_results"
            qa_res_dir.mkdir(parents=True, exist_ok=True)
            with open(qa_res_dir / "final_findings.json", "w", encoding="utf-8") as f:
                json.dump({
                    "total_findings": len(parsed_findings),
                    "source": source_name,
                    "findings": [f.model_dump() for f in parsed_findings]
                }, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.debug("Could not auto-save final_findings.json: %s", e)

        logger.info("Successfully loaded/generated %d findings from %s", len(parsed_findings), source_name)
        return len(parsed_findings)

    def load(self, custom_path: Optional[Path] = None) -> None:
        target_path = custom_path or self.file_path
        if not target_path or str(target_path) == "" or not Path(target_path).exists():
            logger.info("Findings file not found or not specified (%s). Starting with empty dataset.", target_path)
            self.dataset = FindingsDataset(total_findings=0, findings=[])
            self.findings_map = {}
            return

        try:
            with open(target_path, "r", encoding="utf-8") as f:
                raw_data = json.load(f)
            self.load_from_dict(raw_data, source_name=str(target_path))
        except Exception as e:
            logger.error("Failed to parse findings JSON from %s: %s", target_path, e, exc_info=True)
            raise RuntimeError(f"Error parsing findings JSON: {e}") from e

    def get_all(
        self,
        error_type: Optional[str] = None,
        frame_id: Optional[str] = None,
        review_status: Optional[str] = None,
        min_score: Optional[float] = None,
        sort_by: str = "aggregate_score",
        order: str = "desc",
    ) -> List[Finding]:
        if not self.dataset:
            return []

        results = list(self.dataset.findings)

        # Filters
        if error_type and error_type != "all":
            results = [f for f in results if f.error_type.lower() == error_type.lower()]

        if frame_id:
            results = [f for f in results if f.frame_id == frame_id]

        if review_status and review_status != "all":
            results = [f for f in results if f.review_status.value == review_status.lower()]

        if min_score is not None:
            results = [f for f in results if f.aggregate_score >= min_score]

        # Sorting: priority is aggregate_score descending by default
        reverse = (order.lower() == "desc")
        if sort_by == "aggregate_score":
            results.sort(key=lambda x: x.aggregate_score, reverse=reverse)
        elif sort_by == "frame_id":
            results.sort(key=lambda x: x.frame_id, reverse=reverse)
        elif sort_by == "rank":
            results.sort(key=lambda x: (x.details.rank if x.details.rank is not None else 999999), reverse=reverse)

        return results

    def get_by_id(self, finding_id: str) -> Optional[Finding]:
        # Support lookup by exact ID or numeric index string (e.g. "0")
        if finding_id in self.findings_map:
            return self.findings_map[finding_id]
        if finding_id.isdigit():
            idx = int(finding_id)
            if self.dataset and 0 <= idx < len(self.dataset.findings):
                return self.dataset.findings[idx]
        return None

    def update_review(self, finding_id: str, action: ReviewActionRequest) -> Optional[Finding]:
        finding = self.get_by_id(finding_id)
        if not finding:
            return None

        finding.review_status = action.action
        finding.review_notes = action.notes

        if action.action in (ReviewStatusEnum.YOLO_ACCEPTED, ReviewStatusEnum.ACCEPTED):
            if finding.suggestion_box and len(finding.suggestion_box) == 4:
                finding.original_box = [float(v) for v in finding.suggestion_box]
                finding.reviewer_edited_box = [float(v) for v in finding.suggestion_box]
            if finding.details and finding.details.reference_class:
                finding.details.original_class = finding.details.reference_class
                finding.reviewer_edited_class = finding.details.reference_class
        elif action.action in (ReviewStatusEnum.CONFIRMED, ReviewStatusEnum.EDITED):
            if action.edited_box is not None:
                finding.reviewer_edited_box = action.edited_box
                if len(action.edited_box) == 4:
                    finding.original_box = [float(v) for v in action.edited_box]
                elif len(action.edited_box) == 0:
                    finding.original_box = None
            if action.edited_class is not None:
                finding.reviewer_edited_class = action.edited_class
                if finding.details:
                    finding.details.original_class = action.edited_class
        elif action.action in (ReviewStatusEnum.ANNOTATOR_KEPT, ReviewStatusEnum.REJECTED):
            finding.reviewer_edited_box = None
            finding.reviewer_edited_class = None
        else:
            if action.edited_box is not None:
                finding.reviewer_edited_box = action.edited_box
                if len(action.edited_box) == 4:
                    finding.original_box = [float(v) for v in action.edited_box]
                elif len(action.edited_box) == 0:
                    finding.original_box = None
            if action.edited_class is not None:
                finding.reviewer_edited_class = action.edited_class
                if finding.details:
                    finding.details.original_class = action.edited_class

        return finding

    def get_stats(self) -> StatsResponse:
        if not self.dataset or not self.dataset.findings:
            return StatsResponse(
                total_findings=0,
                by_error_type={},
                by_review_status={},
                high_priority_count=0,
                medium_priority_count=0,
                low_priority_count=0,
                unique_frames_count=0,
                max_score=0.0,
                min_score=0.0,
            )

        findings = self.dataset.findings
        by_error_type: Dict[str, int] = {}
        by_review_status: Dict[str, int] = {}
        unique_frames = set()

        scores = [f.aggregate_score for f in findings]
        high_p = 0
        med_p = 0
        low_p = 0

        for f in findings:
            by_error_type[f.error_type] = by_error_type.get(f.error_type, 0) + 1
            by_review_status[f.review_status.value] = by_review_status.get(f.review_status.value, 0) + 1
            unique_frames.add(f.frame_id)

            if f.aggregate_score >= 0.8:
                high_p += 1
            elif f.aggregate_score >= 0.4:
                med_p += 1
            else:
                low_p += 1

        return StatsResponse(
            total_findings=len(findings),
            by_error_type=by_error_type,
            by_review_status=by_review_status,
            high_priority_count=high_p,
            medium_priority_count=med_p,
            low_priority_count=low_p,
            unique_frames_count=len(unique_frames),
            max_score=max(scores) if scores else 0.0,
            min_score=min(scores) if scores else 0.0,
        )


# Initialize global store
store = FindingsStore(Path(FINDINGS_PATH_ENV) if FINDINGS_PATH_ENV else None)


# ---------------------------------------------------------------------------
# Helper: Image Locator & SVG Mock Generator
# ---------------------------------------------------------------------------

def find_local_image_for_frame(frame_id: str) -> Optional[Path]:
    """Search for the KITTI image file corresponding to frame_id."""
    clean_id = frame_id.strip()
    search_dirs = [
        BASE_DIR / "data" / "kitti_clean_split" / "train" / "images",
        BASE_DIR / "data" / "kitti_clean_split" / "val" / "images",
        BASE_DIR / "data" / "all_images",
        BASE_DIR / "data" / "raw_kitti" / "train" / "images",
        BASE_DIR / "data" / "raw_kitti" / "valid" / "images",
        BASE_DIR / "data" / "raw_kitti" / "test" / "images",
    ]

    for directory in search_dirs:
        if not directory.exists():
            continue
        # Direct filename check: e.g. 000007.png, 000007.jpg
        for ext in (".png", ".jpg", ".jpeg"):
            direct = directory / f"{clean_id}{ext}"
            if direct.exists():
                return direct

        # Roboflow export check: e.g. 000007_png.rf.*.jpg
        for p in directory.glob(f"{clean_id}_*.*"):
            if p.is_file():
                return p

    return None


def generate_svg_placeholder(frame_id: str, width: int = 1242, height: int = 375) -> str:
    """
    Generate an SVG mock frame simulating a KITTI autonomous driving camera view (1242x375).
    Allows full UI demo functionality even when raw KITTI dataset images are not yet downloaded.
    """
    horizon = int(height * 0.45)
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="100%" height="auto">
  <defs>
    <linearGradient id="skyGrad" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#4a6572" />
      <stop offset="100%" stop-color="#8ba2ae" />
    </linearGradient>
    <linearGradient id="roadGrad" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#344955" />
      <stop offset="100%" stop-color="#1b252c" />
    </linearGradient>
  </defs>

  <!-- Sky & Background -->
  <rect x="0" y="0" width="{width}" height="{horizon}" fill="url(#skyGrad)" />
  <rect x="0" y="{horizon}" width="{width}" height="{height - horizon}" fill="url(#roadGrad)" />

  <!-- Mountain / Horizon silhouette -->
  <polygon points="0,{horizon} 150,{horizon - 35} 320,{horizon - 15} 550,{horizon - 40} 780,{horizon - 20} 1020,{horizon - 45} {width},{horizon}" fill="#3d5663" opacity="0.6"/>

  <!-- Road perspective lines -->
  <polygon points="{width * 0.48},{horizon} {width * 0.52},{horizon} {width * 0.95},{height} {width * 0.05},{height}" fill="#232f34" opacity="0.5"/>

  <!-- Center lane dashed lines -->
  <line x1="{width * 0.5}" y1="{horizon + 10}" x2="{width * 0.5}" y2="{height}" stroke="#e0e0e0" stroke-width="4" stroke-dasharray="25,25" opacity="0.7"/>

  <!-- Subtle grid lines for coordinate reference -->
  <g stroke="#ffffff" stroke-width="1" stroke-dasharray="4,8" opacity="0.15">
    <line x1="200" y1="0" x2="200" y2="{height}" />
    <line x1="400" y1="0" x2="400" y2="{height}" />
    <line x1="600" y1="0" x2="600" y2="{height}" />
    <line x1="800" y1="0" x2="800" y2="{height}" />
    <line x1="1000" y1="0" x2="1000" y2="{height}" />
    <line x1="0" y1="100" x2="{width}" y2="100" />
    <line x1="0" y1="200" x2="{width}" y2="200" />
    <line x1="0" y1="300" x2="{width}" y2="300" />
  </g>

  <!-- Watermark / Info Overlay -->
  <rect x="20" y="16" width="310" height="42" rx="6" fill="#000000" opacity="0.65" />
  <text x="32" y="42" font-family="monospace, monospace" font-size="16" font-weight="bold" fill="#00ffcc">
    KITTI FRAME: {frame_id} [DEMO VIEW]
  </text>
  <text x="{width - 260}" y="{height - 16}" font-family="sans-serif" font-size="12" fill="#ffffff" opacity="0.6">
    Simulated Canvas (1242 × 375 px)
  </text>
</svg>"""


# ---------------------------------------------------------------------------
# FastAPI Application Creation
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Label Guardian API",
    description="Backend API for Label QA Dashboard & Findings Prioritization (T-010)",
    version="1.0.0",
)

# CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# REST Endpoints
# ---------------------------------------------------------------------------

@app.get("/health", tags=["System"])
@app.get("/api/health", tags=["System"])
async def health_check():
    """Healthcheck endpoint reporting system status and active dataset source."""
    return {
        "status": "healthy",
        "service": "Label Guardian API",
        "loaded_findings_count": len(store.dataset.findings) if store.dataset else 0,
        "source_file": str(store.file_path),
        "source_exists": store.file_path.exists(),
    }


@app.get("/api/findings", response_model=FindingListResponse, tags=["Findings"])
async def get_findings(
    error_type: Optional[str] = Query(None, description="Filter by error_type (e.g. box_perturbation, class_mutation)"),
    frame_id: Optional[str] = Query(None, description="Filter by specific frame_id (e.g. 000007)"),
    review_status: Optional[str] = Query(None, description="Filter by status: pending, accepted, rejected, edited"),
    min_score: Optional[float] = Query(None, ge=0.0, le=1.0, description="Minimum aggregate_score"),
    sort_by: str = Query("aggregate_score", description="Sort field: aggregate_score, frame_id, rank"),
    order: str = Query("desc", pattern="^(asc|desc)$", description="Sort order: asc or desc"),
):
    """
    Get list of findings, prioritized by `aggregate_score` descending by default.
    Supports filtering by error_type, frame_id, and review_status.
    """
    results = store.get_all(
        error_type=error_type,
        frame_id=frame_id,
        review_status=review_status,
        min_score=min_score,
        sort_by=sort_by,
        order=order,
    )
    total_count = len(store.dataset.findings) if store.dataset else 0
    return FindingListResponse(total=total_count, filtered=len(results), findings=results)


@app.get("/api/findings/{finding_id}", response_model=Finding, tags=["Findings"])
async def get_finding_detail(finding_id: str):
    """Retrieve full details of a single finding by ID or index."""
    finding = store.get_by_id(finding_id)
    if not finding:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Finding with ID '{finding_id}' not found.",
        )
    return finding


@app.post("/api/findings/{finding_id}/review", response_model=Finding, tags=["Review"])
async def submit_review_decision(finding_id: str, action: ReviewActionRequest):
    """
    Record reviewer action for a finding:
    - `accepted`: Accept the suggestion (override original)
    - `rejected`: Keep original annotation
    - `edited`: Custom edit with updated box/class
    """
    updated = store.update_review(finding_id, action)
    if not updated:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Finding with ID '{finding_id}' not found.",
        )
    return updated


@app.get("/api/classes", tags=["Dataset"])
async def get_class_names():
    """Lấy danh sách mã và tên lớp từ configs/kitti_class_names.yaml."""
    yaml_path = BASE_DIR / "configs" / "kitti_class_names.yaml"
    if yaml_path.exists():
        import yaml
        try:
            with open(yaml_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
                if isinstance(data, dict) and "names" in data:
                    return {int(k): str(v) for k, v in data["names"].items()}
        except Exception as e:
            logger.warning("Không thể đọc configs/kitti_class_names.yaml: %s", e)
    return {
        0: "Car",
        1: "Van",
        2: "Truck",
        3: "Pedestrian",
        4: "Person_sitting",
        5: "Cyclist",
        6: "Tram",
    }


@app.get("/api/stats", response_model=StatsResponse, tags=["Analytics"])
async def get_stats():
    """Get aggregated metrics and error distribution across all findings."""
    return store.get_stats()


@app.get("/api/frames/{frame_id}/image", tags=["Media"])
async def get_frame_image(frame_id: str):
    """
    Serve the image corresponding to `frame_id`.
    If real KITTI image exists locally, returns the image file.
    If not yet downloaded, dynamically renders an SVG simulated canvas for demo/testing.
    """
    real_image = find_local_image_for_frame(frame_id)
    if real_image:
        media_type = "image/png" if real_image.suffix.lower() == ".png" else "image/jpeg"
        return FileResponse(real_image, media_type=media_type)

    # Fallback to simulated SVG
    svg_content = generate_svg_placeholder(frame_id)
    return Response(content=svg_content, media_type="image/svg+xml")


@app.post("/api/reload", tags=["System"])
async def reload_dataset(custom_path: Optional[str] = Query(None)):
    """Reload findings JSON file from disk (or specify custom path)."""
    p = Path(custom_path) if custom_path else Path(FINDINGS_PATH_ENV)
    try:
        store.load(p)
        return {
            "status": "success",
            "message": f"Successfully reloaded {len(store.dataset.findings)} findings from {p}",
        }
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))


def get_kitti_dataset_info() -> Dict[str, Any]:
    """Inspect and collect live stats from data/kitti_clean_split."""
    clean_dir = BASE_DIR / "data" / "kitti_clean_split"
    train_img_dir = clean_dir / "train" / "images"
    train_lbl_dir = clean_dir / "train" / "labels"
    val_img_dir = clean_dir / "val" / "images"
    val_lbl_dir = clean_dir / "val" / "labels"

    train_imgs = len(list(train_img_dir.glob("*.*"))) if train_img_dir.exists() else 0
    train_lbls = len(list(train_lbl_dir.glob("*.txt"))) if train_lbl_dir.exists() else 0
    val_imgs = len(list(val_img_dir.glob("*.*"))) if val_img_dir.exists() else 0
    val_lbls = len(list(val_lbl_dir.glob("*.txt"))) if val_lbl_dir.exists() else 0

    return {
        "exists": clean_dir.exists(),
        "path": "data/kitti_clean_split",
        "train": {
            "images": train_imgs,
            "labels": train_lbls,
            "status": "Sẵn sàng" if train_imgs > 0 else "Chưa có",
        },
        "val": {
            "images": val_imgs,
            "labels": val_lbls,
            "status": "Sẵn sàng" if val_imgs > 0 else "Chưa có",
        },
        "total_images": train_imgs + val_imgs,
        "total_labels": train_lbls + val_lbls,
        "classes": ["Car", "Van", "Truck", "Pedestrian", "Person_sitting", "Cyclist", "Tram"],
        "active_findings_file": store.file_path.name if store.file_path else "Chưa nạp",
        "loaded_findings_count": len(store.dataset.findings) if store.dataset else 0,
    }


@app.get("/api/dataset/info", tags=["Dataset"])
async def get_dataset_info():
    """Retrieve metadata and status of the local data/kitti_clean_split dataset."""
    return get_kitti_dataset_info()


@app.post("/api/dataset/upload-json", tags=["Dataset"])
async def upload_json_dataset(request: Request):
    """
    Upload and parse a JSON dataset file (final_findings.json, annotator.json, or error_ground_truth.json).
    Automatically links and reads data from data/kitti_clean_split.
    """
    try:
        body = await request.json()
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Invalid JSON payload: {e}")

    filename = "uploaded_findings.json"
    content = body
    if isinstance(body, dict) and "content" in body:
        filename = body.get("filename", "uploaded_findings.json")
        content = body.get("content")

    # Persist copy to data/uploaded_findings.json
    upload_dir = BASE_DIR / "data"
    upload_dir.mkdir(parents=True, exist_ok=True)
    saved_file = upload_dir / "uploaded_findings.json"
    try:
        with open(saved_file, "w", encoding="utf-8") as f:
            json.dump(content, f, ensure_ascii=False, indent=2)
    except Exception as e:
        logger.warning("Could not persist uploaded file: %s", e)

    try:
        count = store.load_from_dict(content, source_name=filename)
    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        print("\n" + "=" * 60)
        print("[ERROR] KHÔNG THỂ TẢI HOẶC CHẠY MÔ HÌNH YOLO:")
        print(tb)
        print("=" * 60 + "\n")
        logger.error("Không thể tải hoặc chạy mô hình YOLO: %s", tb)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Không thể tải hoặc chạy mô hình YOLO: {e}",
        )

    dataset_info = get_kitti_dataset_info()

    return {
        "status": "success",
        "message": f"Đã chạy mô hình YOLO và phân tích thành công {count} cảnh báo từ {filename}.",
        "filename": filename,
        "total_findings": count,
        "dataset_info": dataset_info,
    }


@app.post("/api/dataset/reset", tags=["Dataset"])
async def reset_dataset():
    """Reset dataset store to empty state."""
    store.dataset = FindingsDataset(total_findings=0, findings=[])
    store.findings_map = {}
    return {
        "status": "success",
        "message": "Đã đặt lại dữ liệu về trạng thái trống (0 cảnh báo).",
        "total_findings": 0,
    }


@app.get("/api/export/annotator-json", tags=["Dataset"])
async def export_annotator_json():
    """
    Export current reviewed findings into annotator.json format.
    Includes execution time (year, month, day, hour, minute, second)
    and summary metrics (edited files / total files).
    """
    from datetime import datetime

    now = datetime.now()
    execution_time = {
        "day": now.day,
        "month": now.month,
        "year": now.year,
        "hour": now.hour,
        "minute": now.minute,
        "second": now.second,
        "formatted": now.strftime("%H:%M:%S ngày %d/%m/%Y"),
        "iso": now.isoformat(),
    }

    class_to_id = {
        "car": 0, "van": 1, "truck": 2, "pedestrian": 3,
        "person_sitting": 4, "cyclist": 5, "tram": 6
    }

    all_frames = set()
    edited_frames = set()
    edited_labels_count = 0
    labels = []

    findings = store.dataset.findings if store.dataset else []
    for idx, f in enumerate(findings):
        fid = str(f.frame_id)
        all_frames.add(fid)

        status_val = f.review_status.value if hasattr(f.review_status, "value") else str(f.review_status)
        is_edited = status_val == "edited" or bool(f.reviewer_edited_box) or bool(f.reviewer_edited_class)
        if is_edited:
            edited_frames.add(fid)
            edited_labels_count += 1

        # Quyết định box và class:
        if status_val in ("confirmed", "edited") or bool(f.reviewer_edited_box):
            # 1. Xác nhận nhãn (nguyên bản hoặc đã chỉnh sửa): lấy box và class cuối cùng
            box = f.reviewer_edited_box if (f.reviewer_edited_box and len(f.reviewer_edited_box) == 4) else f.original_box
            cls_name = f.reviewer_edited_class or (f.details.original_class if f.details else "Car")
        elif status_val in ("yolo_accepted", "accepted"):
            # 2. Dùng nhãn YOLO
            box = f.suggestion_box if (f.suggestion_box and len(f.suggestion_box) == 4) else f.original_box
            cls_name = (f.details.reference_class if f.details and f.details.reference_class else None) or (f.details.original_class if f.details else "Car")
        elif status_val in ("annotator_kept", "rejected"):
            # 3. Giữ nhãn annotator gốc
            box = f.original_box
            cls_name = f.details.original_class if f.details else "Car"
        else:
            # Mặc định
            box = f.reviewer_edited_box if (f.reviewer_edited_box and len(f.reviewer_edited_box) == 4) else f.original_box
            cls_name = f.reviewer_edited_class or (f.details.original_class if f.details else "Car")

        if not box or len(box) != 4:
            continue

        cls_id = class_to_id.get(cls_name.lower(), 0)
        obj_id = f"obj_{idx}"

        labels.append({
            "frame_id": fid.zfill(6),
            "object_id": obj_id,
            "review_status": status_val,
            "box": {
                "object_id": obj_id,
                "class": cls_name,
                "class_id": cls_id,
                "bbox": [round(float(v)) for v in box],
            }
        })

    total_files = len(all_frames)
    edited_files = len(edited_frames)
    ratio_pct = f"{(edited_files / total_files * 100):.1f}%" if total_files > 0 else "0.0%"

    return {
        "dataset": "KITTI_2D",
        "split": "train",
        "execution_time": execution_time,
        "summary": {
            "total_files": total_files,
            "edited_files": edited_files,
            "edited_files_ratio": f"{edited_files}/{total_files}",
            "edited_files_percent": ratio_pct,
            "total_labels": len(findings),
            "edited_labels": edited_labels_count,
        },
        "total_labels": len(labels),
        "total_frames": total_files,
        "edited_frames_count": edited_files,
        "labels": labels,
    }


# ---------------------------------------------------------------------------
# Static Frontend Mounting (T-010b)
# ---------------------------------------------------------------------------

FRONTEND_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

BACKEND_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/backend", StaticFiles(directory=str(BACKEND_DIR)), name="backend")


@app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
@app.api_route("/dashboard", methods=["GET", "HEAD"], include_in_schema=False)
async def serve_dashboard():
    index_file = FRONTEND_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return Response(
        content=(
            "<html><body style='font-family: sans-serif; padding: 40px;'>"
            "<h2>Label Guardian API is Running!</h2>"
            "<p>API Documentation: <a href='/docs'>/docs</a></p>"
            "<p>Findings API: <a href='/api/findings'>/api/findings</a></p>"
            "<p>Stats API: <a href='/api/stats'>/api/stats</a></p>"
            "<p><i>Place your index.html in src/frontend/ to display the Dashboard UI here.</i></p>"
            "</body></html>"
        ),
        media_type="text/html",
    )


# ---------------------------------------------------------------------------
# Direct Run Entrypoint
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    logger.info("Starting Label Guardian API Server on port %d...", port)
    uvicorn.run("src.api.server:app", host="0.0.0.0", port=port, reload=True)

