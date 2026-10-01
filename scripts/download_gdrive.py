#!/usr/bin/env python3
"""
scripts/download_gdrive.py

Script tự động tải model weights và dataset từ Google Drive khi khởi động container trên Render.
Hỗ trợ các biến môi trường:
- GDRIVE_WEIGHTS_URL : Link Google Drive của file trọng số YOLO (ví dụ kitti-yolov8m.pt)
- GDRIVE_DATA_URL    : Link Google Drive của file zip dataset
- MAX_IMAGES         : Giới hạn số lượng ảnh tối đa được giải nén (mặc định 30; đặt 0 để lấy hết)
"""

import os
import sys
import zipfile
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def extract_gdrive_id(url_or_id: str) -> str:
    """Trích xuất file ID từ link chia sẻ Google Drive bất kỳ."""
    url_str = str(url_or_id).strip()
    if "drive.google.com" in url_str:
        import re

        match = re.search(r"/(?:d|folders)/([a-zA-Z0-9_-]+)", url_str)
        if match:
            return match.group(1)
        match = re.search(r"[?&]id=([a-zA-Z0-9_-]+)", url_str)
        if match:
            return match.group(1)
    return url_str


def download_from_gdrive(url_or_id: str, output_path: Path) -> bool:
    """Tải file từ Google Drive bằng thư viện gdown."""
    try:
        import gdown
    except ImportError:
        print("[ERROR] Thư viện 'gdown' chưa được cài đặt! Hãy kiểm tra requirements.txt.", file=sys.stderr)
        return False

    output_path.parent.mkdir(parents=True, exist_ok=True)
    clean_id = extract_gdrive_id(url_or_id)
    url = f"https://drive.google.com/uc?id={clean_id}"

    print(f"[*] Đang tải dữ liệu từ Google Drive (ID: {clean_id[:8]}...)...")
    try:
        # Thử tải bằng id trước, nếu phiên bản gdown khác thì dùng url (không dùng fuzzy)
        try:
            res = gdown.download(id=clean_id, output=str(output_path), quiet=False)
        except TypeError:
            res = gdown.download(url=url, output=str(output_path), quiet=False)

        if res and output_path.exists() and output_path.stat().st_size > 0:
            file_mb = output_path.stat().st_size / (1024 * 1024)
            print(f"[OK] Đã tải thành công: {output_path.name} ({file_mb:.2f} MB)")
            return True
        else:
            print(f"[WARN] Không tải được file hoặc file rỗng từ {url}", file=sys.stderr)
            return False
    except Exception as e:
        print(f"[ERROR] Lỗi khi tải từ Google Drive: {e}", file=sys.stderr)
        return False


def extract_dataset_zip(zip_path: Path, dest_dir: Path, max_images: int = 30) -> None:
    """
    Giải nén file zip dataset với giới hạn số lượng ảnh (MAX_IMAGES).
    Chỉ giải nén MAX_IMAGES ảnh đầu tiên và các file nhãn (.txt) tương ứng của các ảnh đó.
    Tất cả các ảnh thừa còn lại trong file zip sẽ bị bỏ qua để tiết kiệm dung lượng đĩa.
    """
    print(f"[*] Đang kiểm tra file nén: {zip_path.name}...")
    if not zipfile.is_zipfile(zip_path):
        print(f"[ERROR] File {zip_path} không phải là file ZIP hợp lệ!", file=sys.stderr)
        return

    dest_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        all_members = zf.infolist()
        file_members = [
            m for m in all_members if not m.is_dir() and not m.filename.startswith("__MACOSX")
        ]

        image_exts = {".png", ".jpg", ".jpeg"}
        image_members = [
            m for m in file_members if Path(m.filename).suffix.lower() in image_exts
        ]
        image_members.sort(key=lambda m: m.filename)

        total_images = len(image_members)
        print(f"[*] Tổng số ảnh có trong file zip: {total_images}")

        if max_images > 0 and total_images > max_images:
            selected_images = image_members[:max_images]
            print(f"[*] Áp dụng giới hạn MAX_IMAGES={max_images}. Chỉ trích xuất {len(selected_images)}/{total_images} ảnh.")
        else:
            selected_images = image_members
            print(f"[*] Giải nén toàn bộ {len(selected_images)} ảnh.")

        # Lấy stems của các ảnh được chọn để lấy đúng nhãn tương ứng
        selected_stems = set()
        for m in selected_images:
            stem = Path(m.filename).stem
            selected_stems.add(stem)
            clean_stem = stem.split("_")[0]
            selected_stems.add(clean_stem)

        # Chọn lọc các file cần giải nén
        files_to_extract = set(selected_images)
        for m in file_members:
            p = Path(m.filename)
            ext = p.suffix.lower()
            if ext == ".txt":
                clean_lbl = p.stem.split("_")[0]
                if p.stem in selected_stems or clean_lbl in selected_stems or p.stem in ("classes", "_classes", "labels"):
                    files_to_extract.add(m)
            elif ext in {".yaml", ".yml", ".json"}:
                files_to_extract.add(m)

        # Tự động xác định thư mục đích phù hợp theo cấu trúc nén:
        # 1. Nếu nén cả thư mục data/ -> extract_root là BASE_DIR
        # 2. Nếu nén thư mục kitti_clean_split/ -> extract_root là data/
        # 3. Nếu nén bên trong (chỉ có train/, val/...) -> extract_root là data/kitti_clean_split/
        if any(m.filename.startswith("data/") for m in files_to_extract):
            extract_root = BASE_DIR
        elif any(m.filename.startswith("kitti_clean_split/") for m in files_to_extract):
            extract_root = BASE_DIR / "data"
        else:
            extract_root = dest_dir

        extracted_count = 0
        for m in files_to_extract:
            zf.extract(m, path=extract_root)
            extracted_count += 1

        print(f"[OK] Đã giải nén {len(selected_images)} ảnh và các file nhãn liên quan (tổng cộng {extracted_count} files) vào {extract_root}.")

    # Xóa file zip tạm để dọn dẹp dung lượng đĩa của Render
    try:
        if zip_path.exists():
            zip_path.unlink()
            print("[*] Đã xóa file zip tạm thời để tiết kiệm bộ nhớ đĩa Render.")
    except Exception as e:
        print(f"[WARN] Không thể xóa file zip tạm: {e}", file=sys.stderr)


def main():
    print("\n" + "=" * 60)
    print("SecondLook: Google Drive Data & Weights Downloader")
    print("=" * 60)

    weights_url = os.getenv("GDRIVE_WEIGHTS_URL", "").strip()
    data_url = os.getenv("GDRIVE_DATA_URL", "").strip()
    max_images_env = os.getenv("MAX_IMAGES", "30").strip()

    try:
        max_images = int(max_images_env) if max_images_env else 30
    except ValueError:
        max_images = 30

    data_dir = BASE_DIR / "data"
    weights_path = data_dir / "weights" / "kitti-yolov8m.pt"
    kitti_dir = data_dir / "kitti_clean_split"

    # 1. Tải Model Weights nếu có cấu hình
    if weights_url:
        if weights_path.exists() and weights_path.stat().st_size > 1000000:
            print(f"[INFO] File model weights đã tồn tại ({weights_path.name}), bỏ qua tải lại.")
        else:
            print("[INFO] Đang tải Model Weights từ Google Drive...")
            download_from_gdrive(weights_url, weights_path)
    else:
        print("[INFO] Biến GDRIVE_WEIGHTS_URL không được cung cấp. Bỏ qua tải weights.")

    # 2. Tải Dataset nếu có cấu hình
    if data_url:
        existing_images = list(kitti_dir.rglob("*.png")) + list(kitti_dir.rglob("*.jpg"))
        if len(existing_images) >= max_images and max_images > 0:
            print(f"[INFO] Thư mục dataset đã có sẵn {len(existing_images)} ảnh (>= {max_images}), bỏ qua tải lại.")
        else:
            temp_zip = Path("/tmp/kitti_dataset.zip")
            print(f"[INFO] Đang tải Dataset zip từ Google Drive (giới hạn MAX_IMAGES={max_images})...")
            success = download_from_gdrive(data_url, temp_zip)
            if success:
                extract_dataset_zip(temp_zip, kitti_dir, max_images=max_images)
    else:
        print("[INFO] Biến GDRIVE_DATA_URL không được cung cấp. Bỏ qua tải dataset.")

    print("=" * 60)
    print("[OK] Hoàn tất chuẩn bị dữ liệu. Tiếp tục khởi động máy chủ API...")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()

