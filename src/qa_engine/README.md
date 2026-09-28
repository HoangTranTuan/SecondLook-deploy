# QA Engine — Hướng dẫn cài đặt và chạy

QA Engine so sánh nhãn gốc (đã chèn lỗi) với dự đoán của một YOLO tham chiếu,
chấm điểm từng object theo 3 module (geometry, class, existence) và xếp hạng
object đáng nghi nhất lên đầu.

```text
ảnh + nhãn ──yolo_runner──► matched_objects.json ──aggregation──► final_findings.json ──visualize_findings──► ảnh top findings
```

---

## 1. Checklist trước khi chạy

Cần đủ 5 thứ sau. Thiếu mục nào thì làm theo cột "Cách có".

| # | Cần có | Đường dẫn | Cách có |
|---|---|---|---|
| 1 | Python 3.11 + thư viện | `.venv/` | [Mục 2](#2-cài-môi-trường-python) |
| 2 | Dataset KITTI đã chia train/val | `data/kitti_clean_split/` | Làm theo [docs/datasets/DATA_SETUP.md](../../docs/datasets/DATA_SETUP.md) |
| 3 | Nhãn đã chèn lỗi (Error Ground Truth) | `data/error_injected/error_ground_truth.json` | [Mục 3](#3-sinh-nhãn-chèn-lỗi) |
| 4 | Trọng số YOLO KITTI | `data/weights/kitti-yolov8m.pt` | Tải từ Drive của nhóm (cùng chỗ với dataset `kitti-1`) |
| 5 | Mapping class id → tên KITTI | `configs/kitti_class_names.yaml` | Đã có sẵn trong repo |

> `data/` nằm trong `.gitignore`: dataset, weights và kết quả chỉ để trên máy, không push lên GitHub.

Kiểm tra nhanh:

```bash
ls data/kitti_clean_split/train/images | head -3
ls data/error_injected/error_ground_truth.json
ls -lh data/weights/kitti-yolov8m.pt    # ~50 MB
```

---

## 2. Cài môi trường Python

```bash
python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

QA Engine cần thêm `numpy`, `scipy`, `ultralytics` (đã có trong `requirements.txt`).
Lần đầu cài `ultralytics` sẽ kéo theo PyTorch nên hơi lâu.

Kiểm tra:

```bash
python -m pytest tests/unit/test_qa_engine.py tests/unit/test_qa_pipeline.py -q
```

---

## 3. Sinh nhãn chèn lỗi

Bỏ qua nếu đã có `data/error_injected/error_ground_truth.json`.

```bash
python -m src.injector.main_injector
```

Injector đọc `configs/config.yaml` (seed, tỉ lệ chèn, mức nhiễu) và chèn 4 loại lỗi
lên split `train`: `box_perturbation`, `class_mutation`, `spurious_box`, `missing_box`.

---

## 4. Chạy pipeline

Các lệnh chạy từ thư mục gốc repo, với venv đã activate. Nên chạy thử với
`--limit 10` trước khi chạy cả split.

### Bước 1 — YOLO + ghép cặp

```bash
python -m src.qa_engine.yolo_runner \
    --weights data/weights/kitti-yolov8m.pt \
    --data-yaml configs/kitti_class_names.yaml \
    --limit 10 \
    --output data/qa_results/matched_objects.json
```

Chạy YOLO trên từng ảnh rồi ghép một-một với nhãn gốc (Hungarian, IoU ≥ 0.3).

### Bước 2 — Chấm điểm và xếp hạng

```bash
python -m src.qa_engine.aggregation \
    --matched data/qa_results/matched_objects.json \
    --output data/qa_results/final_findings.json
```

Mỗi object được chấm bởi 3 module, hiệu chỉnh bằng sigmoid, gộp bằng Noisy-OR
rồi sắp xếp giảm dần. Nếu có Error Ground Truth, finding khớp lỗi chèn được gắn
`injected_error_id` để đo Recall (không dùng khi tính điểm).

### Bước 3 — Vẽ top findings

```bash
python -m scripts.visualize_findings \
    --findings data/qa_results/final_findings.json \
    --limit 10
```

Kết quả nằm cạnh file findings:

- `top_findings_focus.jpg` — ảnh ghép 2 cột
- `top_findings_focus/` — ảnh riêng từng finding

Mỗi ảnh chỉ vẽ object bị báo lỗi (đỏ = nhãn gốc, xanh = YOLO); header ghi số
nhãn gốc / box YOLO / cặp ghép của cả frame. Thêm `--context` để vẽ mờ mọi
object khác trong frame (lưu vào `top_findings_context/`).

---

## 5. Đọc kết quả

| File | Ý nghĩa |
|---|---|
| `matched_objects.json` | Mỗi object một dòng: nhãn gốc, box YOLO ghép được, IoU, confidence. `status` là `matched`, `unmatched_original` (chỉ có nhãn gốc) hoặc `unmatched_reference` (chỉ YOLO thấy). Chưa có điểm lỗi. |
| `final_findings.json` | Cùng các object đó, đã chấm điểm và xếp hạng. Trường chính: `error_type`, `aggregate_score`, `suggestion_box` (box YOLO gợi ý sửa), `details.module_scores`, `details.rank`. |

Cách suy ra `error_type`:

| Module | Chấm khi | Raw score | Loại lỗi |
|---|---|---|---|
| geometry | cặp đã ghép | 1 − IoU | `box_perturbation` |
| class | cặp đã ghép | 0 nếu cùng class, confidence YOLO nếu khác | `class_mutation` |
| existence | chỉ YOLO thấy | confidence YOLO | `missing_box` |
| existence | chỉ có nhãn gốc | 1.0 | `spurious_box` |

Lưu ý: `missing_box` chỉ bắt được vật thể mà YOLO phát hiện (confidence ≥ 0.25).
Vật thể quá nhỏ/bị che mà YOLO bỏ sót sẽ không bị báo thiếu nhãn.

---

## 6. Tuỳ chọn hay dùng của `yolo_runner`

| Tham số | Mặc định | Ghi chú |
|---|---|---|
| `--limit N` | tất cả | Chỉ chạy N frame đầu |
| `--split` | theo config (`train`) | `train` hoặc `val` |
| `--device` | `cpu` | `mps` (Mac M-series), `0` (GPU CUDA) |
| `--confidence` | `0.25` | Ngưỡng confidence của YOLO |
| `--match-iou` | `0.3` | Ngưỡng IoU để ghép cặp |
| `--clean-labels` | tắt | Chạy trên nhãn sạch, bỏ qua Error Ground Truth |

---

## 7. Lỗi thường gặp

| Thông báo | Nguyên nhân / cách sửa |
|---|---|
| `Chưa có mapping lớp` hoặc `Thiếu mapping cho class ID` | Quên `--data-yaml configs/kitti_class_names.yaml`. |
| `Taxonomy của model chưa tương thích dataset` | Weights không phải bản KITTI. Dùng `kitti-yolov8m.pt` từ Drive nhóm. |
| `Không tìm thấy Error Ground Truth` | Chạy [Mục 3](#3-sinh-nhãn-chèn-lỗi), hoặc thêm `--clean-labels`. |
| `Error Ground Truth thuộc split 'train', nhưng đang chạy split 'val'` | Lỗi chỉ chèn trên `train`. Chạy `val` thì thêm `--clean-labels`. |
| `Không tìm thấy thư mục images` / `labels` | Chưa chia dataset, xem [DATA_SETUP.md](../../docs/datasets/DATA_SETUP.md). |
| `ModuleNotFoundError: src` / `scripts` | Chạy lệnh từ thư mục gốc repo bằng `python -m ...`. |
| Chữ tiếng Việt trên ảnh bị mất dấu | Máy thiếu font có dấu; script thử DejaVu Sans, Arial Bold, Arial Unicode. Cài một trong số đó. |
