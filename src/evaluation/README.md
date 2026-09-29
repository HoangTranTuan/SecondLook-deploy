# Evaluation — Recall@K & Review Budget Curve

Module này thực hiện nhiệm vụ **T-012** của Label Guardian:

- Đo `Recall@K`, mặc định là `Recall@100`.
- Đo `Precision@K` và confusion matrix tại các review cutoff.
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

Precision@K = số injected_error_id duy nhất trong top K findings
              -------------------------------------------------
              số findings thực tế được review trong top K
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
  --budget 100 \
  --cutoffs 100 500
```

Các tham số chính:

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `--findings` | `data/qa_results/final_findings.json` | File findings đã xếp hạng. |
| `--ground-truth` | `data/error_injected/error_ground_truth.json` | File lỗi chèn chuẩn. |
| `--budget` | `100` | Số findings đầu tiên được xem xét. |
| `--cutoffs` | `100 500` | Các mốc xuất Precision, Recall và confusion matrix. |
| `--report` | `eval/results/evaluation_report.txt` | Đường dẫn báo cáo text. |
| `--plot` | `eval/results/budget_curve.png` | Đường dẫn ảnh biểu đồ. |
| `--confusion-plot` | `eval/results/confusion_matrix.png` | Ảnh confusion matrix tại các cutoff. |

## Đầu ra

### Báo cáo text

`eval/results/evaluation_report.txt` bao gồm:

- Tổng số findings.
- Tổng số lỗi trong ground truth.
- Số lỗi tìm được tại review budget đã chọn.
- `Recall@K`.
- `Precision@K` và các ô TP, FP, FN, TN.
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

### Confusion Matrix

`eval/results/confusion_matrix.png` dùng định nghĩa nhị phân:

- Positive prediction: finding được chọn vào Top-K để review.
- Actual positive: lỗi có `injected_error_id` trong ground truth.
- Lỗi ground truth không sinh được finding vẫn được tính là false negative.

Màu trong từng hàng được chuẩn hóa theo tỷ lệ, còn số ghi trong ô là số lượng
thực tế. Cách hiển thị này giúp ma trận vẫn đọc được khi số negative lớn hơn
positive nhiều lần.

## Kết quả hiện tại

Kết quả trên toàn bộ 3.712 frame của train split:

| Chỉ số tổng quan | Kết quả |
|---|---:|
| Tổng số findings | 22.375 |
| Tổng số lỗi ground truth | 557 |
| Số lỗi tìm được trên toàn bộ findings | 540 |
| Số lỗi không tìm được | 17 |
| Maximum Recall | 96,95% |

| Cutoff | Findings được review | TP | FP | FN | TN | Precision | Recall |
|---:|---:|---:|---:|---:|---:|---:|---:|
| K=100 | 100 | 12 | 88 | 545 | 21.747 | 12,00% | 2,15% |
| K=500 | 500 | 42 | 458 | 515 | 21.377 | 8,40% | 7,54% |

![Confusion matrix tại K=100 và K=500](../../eval/results/confusion_matrix.png)

### Nhận xét metric

- **Độ phủ tổng thể tốt:** hệ thống tìm được 540/557 lỗi, tương ứng Maximum
  Recall 96,95%. Điều này cho thấy QA Engine có khả năng tạo finding cho phần lớn
  lỗi đã chèn.
- **Top-K Recall còn thấp:** Top 100 chỉ chứa 12 lỗi (2,15%) và Top 500 chứa 42
  lỗi (7,54%). Phần lớn lỗi đã phát hiện vẫn nằm sâu trong bảng xếp hạng, nên
  reviewer cần kiểm tra nhiều findings mới đạt độ phủ cao.
- **Ranking tốt hơn chọn ngẫu nhiên nhưng chưa đủ tập trung:** tỷ lệ lỗi trên
  toàn bộ findings là khoảng 2,41% (540/22.375), trong khi Precision@100 đạt
  12,00% và Precision@500 đạt 8,40%. Tương ứng, Top 100 tạo lift khoảng 4,97 lần
  và Top 500 tạo lift khoảng 3,48 lần so với tỷ lệ nền.
- **Hiệu quả giảm khi tăng review budget:** 100 findings đầu tiên trung bình cần
  review 8,3 findings để gặp một lỗi thật. Khi mở rộng lên 500 findings, con số
  này tăng lên 11,9. Riêng 400 findings từ hạng 101 đến 500 bổ sung 30 lỗi, đạt
  marginal precision 7,50%.
- **TN lớn không đồng nghĩa mô hình gần như hoàn hảo:** dữ liệu có số negative
  lớn hơn nhiều so với positive và confusion matrix ở đây mô tả quyết định chọn
  Top-K để review. Vì vậy Precision và Recall hữu ích hơn Accuracy/Specificity
  khi đánh giá chất lượng ranking.
- **FN tại cutoff không phải toàn bộ lỗi bị mất:** FN=545 tại K=100 và FN=515 tại
  K=500 bao gồm cả những lỗi xuất hiện sau cutoff. Chỉ 17 lỗi không được tìm thấy
  trên toàn bộ findings; các lỗi này đều thuộc loại `missing_box`.

Ưu tiên cải thiện tiếp theo là tối ưu scoring/ranking để đưa nhiều lỗi thật lên
Top 100 và Top 500, sau đó phân tích riêng 17 trường hợp `missing_box` bị bỏ sót.

## Chạy test

```bash
python -m pytest tests/unit/test_evaluation_metrics.py -q
python -m ruff check src/evaluation tests/unit/test_evaluation_metrics.py
```

Test bao phủ:

- Recall theo đúng thứ tự ranking.
- Precision, Recall và confusion matrix tại K.
- Không đếm trùng `injected_error_id`.
- Findings rỗng trả về Recall bằng 0, không phát sinh lỗi index.
- Chọn đúng budget khi curve chỉ chứa các mốc thưa hoặc không theo thứ tự.
- Từ chối ground truth có ID trùng hoặc không hợp lệ.
- Tạo báo cáo text và ảnh PNG thành công.
