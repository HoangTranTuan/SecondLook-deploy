# Evaluation — Recall@K & Review Budget Curve

Module này thực hiện nhiệm vụ **T-012** của Label Guardian:

- Đo `Recall@K`, mặc định là `Recall@100`.
- Vẽ đường cong **Review Budget Curve**.
- Xuất báo cáo dạng text để phục vụ nghiệm thu.

## Nguyên tắc đánh giá

`final_findings.json` chứa danh sách findings đã được xếp hạng theo mức độ đáng
nghi. `error_ground_truth.json` chứa các lỗi được chủ động chèn vào dataset.

Hai file được đối chiếu trực tiếp qua trường `injected_error_id`. Mỗi ID chỉ
được tính một lần, kể cả khi xuất hiện lặp trong findings.

```text
Recall@K = số injected_error_id duy nhất trong top K findings
           -------------------------------------------------
           tổng số injected_error_id trong ground truth
```

Không được thêm thủ công các ID bị bỏ sót vào `final_findings.json`, vì việc đó
sẽ làm rò rỉ ground truth và khiến kết quả Recall không còn hợp lệ.

## Đầu vào

| File | Mô tả |
|---|---|
| `data/qa_results/final_findings.json` | Findings đã được QA Engine xếp hạng. |
| `data/error_injected/error_ground_truth.json` | Danh sách lỗi chèn có `injected_error_id`. |

Script hỗ trợ cả JSON object chứa trường `findings`/`errors` và danh sách JSON
đặt trực tiếp ở cấp cao nhất.

## Cách chạy

Chạy từ thư mục gốc project với virtual environment đã được kích hoạt:

```bash
source .venv/bin/activate

python -m src.evaluation.metrics \
  --findings data/qa_results/final_findings.json \
  --ground-truth data/error_injected/error_ground_truth.json \
  --budget 100
```

Các tham số chính:

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `--findings` | `data/qa_results/final_findings.json` | File findings đã xếp hạng. |
| `--ground-truth` | `data/error_injected/error_ground_truth.json` | File lỗi chèn chuẩn. |
| `--budget` | `100` | Số findings đầu tiên được xem xét. |
| `--report` | `eval/results/evaluation_report.txt` | Đường dẫn báo cáo text. |
| `--plot` | `eval/results/budget_curve.png` | Đường dẫn ảnh biểu đồ. |

## Đầu ra

### Báo cáo text

`eval/results/evaluation_report.txt` bao gồm:

- Tổng số findings.
- Tổng số lỗi trong ground truth.
- Số lỗi tìm được tại review budget đã chọn.
- `Recall@K`.
- Maximum recall khi review toàn bộ findings.
- Số lỗi không được tìm thấy.

### Review Budget Curve

`eval/results/budget_curve.png` biểu diễn:

- Trục X: số findings reviewer đã kiểm tra.
- Trục Y: phần trăm lỗi chèn đã được tìm thấy.
- Điểm màu cam: Recall tại review budget được chọn.
- Đường màu xanh: Recall tích lũy khi tăng review budget.

Đường cong tăng càng nhanh ở đoạn đầu thì hệ thống càng đưa được nhiều lỗi thật
lên đầu danh sách, giúp reviewer tiết kiệm thời gian.

## Kết quả hiện tại

Kết quả trên toàn bộ 3.712 frame của train split:

```text
Total findings       : 22.375
Ground-truth errors  : 557
Errors retrieved@100 : 12
Recall@100           : 2,15%
Errors found overall : 540
Maximum recall       : 96,95%
```

17 lỗi không được tìm thấy đều thuộc loại `missing_box`. Đây là false negatives
của cấu hình inference hiện tại, không phải ID bị thiếu trong ground truth.

## Chạy test

```bash
python -m pytest tests/unit/test_evaluation_metrics.py -q
python -m ruff check src/evaluation tests/unit/test_evaluation_metrics.py
```

Test bao phủ:

- Recall theo đúng thứ tự ranking.
- Không đếm trùng `injected_error_id`.
- Findings rỗng trả về Recall bằng 0, không phát sinh lỗi index.
- Chọn đúng budget khi curve chỉ chứa các mốc thưa hoặc không theo thứ tự.
- Từ chối ground truth có ID trùng hoặc không hợp lệ.
- Tạo báo cáo text và ảnh PNG thành công.
