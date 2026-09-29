# Hướng dẫn Setup Dataset KITTI — Label Guardian

Tài liệu này hướng dẫn các thành viên chuẩn bị dataset KITTI dùng cho project **Label Guardian** từ bản export Roboflow và khôi phục lại split train/validation bằng `ImageSets/train.txt` và `ImageSets/val.txt`.

> **Lưu ý:** Dataset ảnh và label chỉ sử dụng trên máy local, không push lên GitHub.

> **Lưu ý:** Mỗi thành viên tự tải `train.txt` và `val.txt` từ OpenPCDet tại:
> https://github.com/open-mmlab/OpenPCDet/tree/master/data/kitti/ImageSets

> **Không cần tải `test.txt`** vì pipeline hiện tại chỉ sử dụng 7.481 ảnh KITTI có nhãn để tạo tập train và validation. `train.txt` và `val.txt` chỉ là danh sách ID dùng để chia dữ liệu, không phải ảnh hoặc label.

---

## 1. Cấu trúc cần có sau khi hoàn tất setup

Sau khi setup thành công, project sẽ có cấu trúc dữ liệu như sau:

```text
P-033/
├── src/
│   └── data_harness/
│       ├── __init__.py
│       └── data_splitter.py
│
├── data/
│   ├── ImageSets/
│   │   ├── train.txt
│   │   └── val.txt
│   │
│   ├── raw_kitti/
│   │
│   └── kitti_clean_split/
│       ├── data.yaml
│       ├── train/
│       │   ├── images/
│       │   └── labels/
│       └── val/
│           ├── images/
│           └── labels/
│
├── docs/
│   └── datasets/
│       └── DATA_SETUP.md
│
├── .gitignore
├── requirements.txt
└── README.md
```

Hai file:

```text
data/ImageSets/train.txt
data/ImageSets/val.txt
```

được dùng để xác định ảnh nào thuộc tập train và ảnh nào thuộc tập validation.

Số lượng chuẩn:

```text
train.txt = 3712 ID
val.txt   = 3769 ID
Tổng      = 7481 ID
```

---

## 2. Tạo môi trường Python

Tại thư mục gốc của project:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Nếu project đã có `requirements.txt`:

```bash
python -m pip install -r requirements.txt
```

Kiểm tra đang sử dụng Python trong virtual environment:

```bash
which python
```

---

## 3. Tải dataset gốc

Tải dataset [kitti-1](https://drive.google.com/drive/folders/1y6X0hDyKR5GeFQAR5fby3rWj-1AKG7tf?usp=drive_link)

Sau khi tải:

1. Giải nén dataset.
2. Đặt dataset vào:

```text
data/raw_kitti/
```

Cấu trúc bắt buộc:

```text
data/raw_kitti/
├── train/
│   ├── images/
│   └── labels/
├── valid/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

Một số bản export Roboflow có thể đi kèm:

```text
data.yaml
README.dataset.txt
README.roboflow.txt
```

Các file trên không bắt buộc cho bước chia lại dữ liệu.

### Kiểm tra số lượng dữ liệu

Chạy:

```bash
for split in train valid test; do
  echo "=== $split ==="
  echo -n "images: "
  find data/raw_kitti/$split/images -type f | wc -l
  echo -n "labels: "
  find data/raw_kitti/$split/labels -type f | wc -l
done
```

Kết quả mong đợi:

```text
=== train ===
images: 5237
labels: 5237

=== valid ===
images: 1496
labels: 1496

=== test ===
images: 748
labels: 748
```

Tổng cộng:

```text
7481 images
7481 labels
```

---

## 4. Tải `train.txt` và `val.txt`

Truy cập:

```text
https://github.com/open-mmlab/OpenPCDet/tree/master/data/kitti/ImageSets
```

Chỉ tải:

```text
train.txt
val.txt
```

Không cần tải:

```text
test.txt
```

### Tạo thư mục ImageSets

Tại thư mục gốc project:

```bash
mkdir -p data/ImageSets
```

Sau khi tải hai file về máy, đưa chúng vào:

```text
data/ImageSets/
├── train.txt
└── val.txt
```

Ví dụ nếu file nằm trong `Downloads` trên macOS:

```bash
mv ~/Downloads/train.txt data/ImageSets/
mv ~/Downloads/val.txt data/ImageSets/
```

Kiểm tra:

```bash
ls data/ImageSets
```

Kết quả:

```text
train.txt
val.txt
```

---

## 5. Kiểm tra `ImageSets`

Kiểm tra số lượng ID:

```bash
awk 'END {print NR}' data/ImageSets/train.txt
awk 'END {print NR}' data/ImageSets/val.txt
```

Kết quả phải là:

```text
3712
3769
```

### Kiểm tra train và val không bị trùng ID

```bash
comm -12 \
  <(sort data/ImageSets/train.txt) \
  <(sort data/ImageSets/val.txt)
```

Nếu lệnh trên không in ra gì thì:

```text
train ∩ val = ∅
```

### Kiểm tra tổng số ID duy nhất

```bash
cat data/ImageSets/train.txt data/ImageSets/val.txt | sort -u | wc -l
```

Kết quả:

```text
7481
```

Nếu `wc -l` hiển thị `3711` hoặc `3768` nhưng `awk` vẫn ra đúng `3712` và `3769`, file có thể chỉ thiếu ký tự xuống dòng ở cuối.

Có thể sửa bằng:

```bash
printf '\n' >> data/ImageSets/train.txt
printf '\n' >> data/ImageSets/val.txt
```

Sau đó kiểm tra lại.

---

## 6. Gom toàn bộ dữ liệu Roboflow

Roboflow đã chia 7.481 ảnh thành:

```text
train
valid
test
```

Trước khi chia lại theo `ImageSets`, cần gom toàn bộ dữ liệu về chung một chỗ.

### Tạo thư mục trung gian

```bash
mkdir -p data/all_images
mkdir -p data/all_labels
```

### Copy toàn bộ ảnh

```bash
find data/raw_kitti/train/images \
     data/raw_kitti/valid/images \
     data/raw_kitti/test/images \
     -type f -exec cp {} data/all_images/ \;
```

Kiểm tra:

```bash
find data/all_images -type f | wc -l
```

Kết quả:

```text
7481
```

### Copy toàn bộ label

```bash
find data/raw_kitti/train/labels \
     data/raw_kitti/valid/labels \
     data/raw_kitti/test/labels \
     -type f -name "*.txt" \
     -exec cp {} data/all_labels/ \;
```

Kiểm tra:

```bash
find data/all_labels -type f | wc -l
```

Kết quả:

```text
7481
```

---

## 7. Tạo cấu trúc clean split

Chạy:

```bash
mkdir -p data/kitti_clean_split/train/images
mkdir -p data/kitti_clean_split/train/labels
mkdir -p data/kitti_clean_split/val/images
mkdir -p data/kitti_clean_split/val/labels
```

Cấu trúc:

```text
data/kitti_clean_split/
├── train/
│   ├── images/
│   └── labels/
└── val/
    ├── images/
    └── labels/
```

---

## 8. Cách xác định ID gốc của ảnh

Tên ảnh Roboflow có dạng:

```text
000015_png.rf.xyz.jpg
```

ID gốc là phần đứng trước dấu `_` đầu tiên:

```text
000015
```

Ví dụ:

```text
000015_png.rf.xyz.jpg
        ↓
      000015
```

Script `data_splitter.py` sẽ tự động thực hiện bước này.

Không tự tạo `sequence_id` từ tên file Roboflow.

---

## 9. Chạy Data Splitter

File xử lý:

```text
src/data_harness/data_splitter.py
```

Script thực hiện:

1. Đọc ảnh từ `data/all_images/`.
2. Bóc ID gốc.
3. Đọc `train.txt`.
4. Đọc `val.txt`.
5. Kiểm tra ID trùng, ID thiếu và ID không xác định.
6. Copy ảnh và label vào clean split.
7. Kiểm tra số lượng cuối cùng.

Chạy tại thư mục gốc `P-033`:

```bash
python -m src.data_harness.data_splitter
```

Kết quả mong đợi:

```text
=== DATASET CHECK ===
Images       : 7481
Unique IDs   : 7481
Train IDs    : 3712
Val IDs      : 3769

Duplicate IDs: 0
Unknown IDs  : 0
Missing train: 0
Missing val  : 0

PASS: Toàn bộ ID khớp với ImageSets.

=== SPLIT RESULT ===
Train copied: 3712
Val copied  : 3769

PASS: Clean split hoàn tất.
```

Nếu xuất hiện:

```text
FAIL
```

hoặc:

```text
Duplicate IDs > 0
Unknown IDs > 0
Missing train > 0
Missing val > 0
```

thì dừng lại và kiểm tra dataset trước khi tiếp tục.

---

## 10. Kiểm tra kết quả sau khi split

Chạy:

```bash
find data/kitti_clean_split/train/images -type f | wc -l
find data/kitti_clean_split/train/labels -type f | wc -l
find data/kitti_clean_split/val/images -type f | wc -l
find data/kitti_clean_split/val/labels -type f | wc -l
```

Kết quả bắt buộc:

```text
3712
3712
3769
3769
```

Tương ứng:

```text
train/images = 3712
train/labels = 3712

val/images   = 3769
val/labels   = 3769
```

Nếu số lượng không đúng, không tiếp tục chạy Injector.

---

## 11. Tạo `data.yaml`

Tạo file:

```text
data/kitti_clean_split/data.yaml
```

Nội dung:

```yaml
path: data/kitti_clean_split

train: train/images
val: val/images

nc: 7

names:
  - "0"
  - "1"
  - "2"
  - "3"
  - "4"
  - "5"
  - "6"
```

Kiểm tra:

```bash
cat data/kitti_clean_split/data.yaml
```

---

## 12. Cấu trúc dữ liệu sau khi setup

Sau khi hoàn thành:

```text
data/
├── ImageSets/
│   ├── train.txt
│   └── val.txt
│
├── raw_kitti/
│   ├── train/
│   ├── valid/
│   └── test/
│
├── all_images/
├── all_labels/
│
└── kitti_clean_split/
    ├── data.yaml
    ├── train/
    │   ├── images/      # 3712
    │   └── labels/      # 3712
    └── val/
        ├── images/      # 3769
        └── labels/      # 3769
```

Sau khi xác nhận clean split hoạt động bình thường, có thể xóa hai thư mục trung gian:

```bash
rm -rf data/all_images
rm -rf data/all_labels
```

`data/raw_kitti/` nên giữ lại cho đến khi pipeline được kiểm tra thành công trên máy.

---

## 13. Quy định Git — chỉ setup local

Phần setup dataset này chỉ dùng để các thành viên chạy project trên máy local.

Phần code Data Harness và tài liệu setup của Hưởng đã được quản lý trên repository.

Các thành viên khác **không cần commit hoặc push lại phần setup dataset**.

Sau khi clone/pull repository, mỗi thành viên chỉ cần:

1. Tải dataset `kitti-1`.
2. Đặt dataset vào `data/raw_kitti/`.
3. Tải `train.txt` và `val.txt` từ OpenPCDet.
4. Đặt chúng vào `data/ImageSets/`.
5. Thực hiện các bước setup trong tài liệu.
6. Chạy:

```bash
python -m src.data_harness.data_splitter
```

7. Kiểm tra toàn bộ kết quả PASS.
8. Dùng `data/kitti_clean_split/` để chạy project trên local.

### Không commit/push các dữ liệu local sau

```text
data/raw_kitti/
data/all_images/
data/all_labels/
data/ImageSets/train.txt
data/ImageSets/val.txt
data/kitti_clean_split/train/
data/kitti_clean_split/val/
data/error_injected/
```

`train.txt` và `val.txt` được mỗi thành viên tự tải về để sử dụng local và không cần commit lại.

Các file như:

```text
src/data_harness/data_splitter.py
docs/datasets/DATA_SETUP.md
```

thuộc phần setup đã được Hưởng quản lý trên repository.

Chỉ sửa hoặc commit các file này khi được giao nhiệm vụ thay đổi chúng.

Sau khi setup xong, có thể kiểm tra:

```bash
git status
```

> **Kiểm tra:** Dataset ảnh, label và các file setup local không nên xuất hiện trong phần chuẩn bị commit.

---

## 14. Checklist trước khi chạy Injector

Một máy được xem là setup dataset thành công khi đạt toàn bộ:

```text
[PASS] Tổng ảnh gốc = 7481
[PASS] Tổng label gốc = 7481

[PASS] train IDs = 3712
[PASS] val IDs = 3769

[PASS] Tổng unique IDs = 7481

[PASS] Duplicate IDs = 0
[PASS] Unknown IDs = 0
[PASS] Missing train = 0
[PASS] Missing val = 0

[PASS] train images = 3712
[PASS] train labels = 3712

[PASS] val images = 3769
[PASS] val labels = 3769
```

Sau khi tất cả điều kiện trên PASS, thành viên có thể tiếp tục chạy phần Injector của project.

---

## Ghi chú

Dataset ban đầu được export qua Roboflow và đã được chia thành `train`, `valid`, `test`.

Project không sử dụng trực tiếp cách chia này.

Toàn bộ 7.481 ảnh có nhãn được gom lại, sau đó chia lại dựa trên:

```text
ImageSets/train.txt
ImageSets/val.txt
```

Kết quả cuối cùng:

```text
7481 labeled images
        ↓
   ImageSets
        ↓
┌───────────────┬───────────────┐
│ Train         │ Validation    │
│ 3712 images   │ 3769 images   │
│ 3712 labels   │ 3769 labels   │
└───────────────┴───────────────┘
```

Không tự tạo `sequence_id` từ tên file Roboflow.
