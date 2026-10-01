#!/usr/bin/env python3
"""
scripts/download_gdrive.py

Script tự động tải model weights và dataset từ Google Drive khi khởi động container trên Render.
Hỗ trợ cả file .zip và .rar (RAR4/RAR5):
- GDRIVE_WEIGHTS_URL : Link Google Drive của file trọng số YOLO (ví dụ kitti-yolov8m.pt)
- GDRIVE_DATA_URL    : Link Google Drive của file nén dataset (.zip hoặc .rar)
- MAX_IMAGES         : Giới hạn số lượng ảnh tối đa được giải nén (mặc định 30; đặt 0 để lấy hết)
"""

import os
import sys
import zipfile
import shutil
import subprocess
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


def is_zip_file(file_path: Path) -> bool:
    """Kiểm tra magic header của file ZIP (PK..)."""
    try:
        with open(file_path, "rb") as f:
            return f.read(4) == b"PK\x03\x04"
    except Exception:
        return False


def extract_with_unar(archive_path: Path, output_dir: Path) -> bool:
    """Giải nén các định dạng RAR, 7Z, TAR bằng unar hoặc 7zz/7z."""
    tool = None
    for candidate in ["unar", "7zz", "7z", "unrar"]:
        if shutil.which(candidate):
            tool = candidate
            break

    if not tool:
        print("[ERROR] Không tìm thấy công cụ giải nén RAR (unar / 7zz / 7z / unrar) trên hệ thống!", file=sys.stderr)
        return False

    output_dir.mkdir(parents=True, exist_ok=True)
    if tool == "unar":
        cmd = ["unar", "-f", "-o", str(output_dir), str(archive_path)]
    elif tool in ("7zz", "7z"):
        cmd = [tool, "x", f"-o{output_dir}", "-y", str(archive_path)]
    elif tool == "unrar":
        cmd = ["unrar", "x", "-o+", str(archive_path), str(output_dir)]

    print(f"[*] Đang giải nén tập tin bằng {tool}...")
    try:
        subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
        return True
    except subprocess.CalledProcessError as e:
        print(f"[ERROR] Lỗi khi giải nén bằng {tool}: {e.stderr}", file=sys.stderr)
        return False


def extract_dataset_archive(archive_path: Path, dest_dir: Path, max_images: int = 30) -> None:
    """
    Hỗ trợ giải nén cả file .ZIP và .RAR.
    Sau khi giải nén, chỉ giữ lại đúng MAX_IMAGES ảnh và các nhãn liên quan,
    tự động cấu trúc chuẩn vào data/kitti_clean_split/{train,val}/{images,labels},
    sau đó dọn dẹp toàn bộ dữ liệu thừa để tiết kiệm bộ nhớ đĩa Render.
    """
    print(f"[*] Bắt đầu kiểm tra và giải nén tập tin: {archive_path.name}...")
    temp_extract_dir = Path("/tmp/raw_extracted")
    if temp_extract_dir.exists():
        shutil.rmtree(temp_extract_dir, ignore_errors=True)
    temp_extract_dir.mkdir(parents=True, exist_ok=True)

    extracted = False
    if is_zip_file(archive_path) or zipfile.is_zipfile(archive_path):
        print("[*] Nhận diện định dạng: ZIP")
        try:
            with zipfile.ZipFile(archive_path, "r") as zf:
                zf.extractall(temp_extract_dir)
            extracted = True
        except Exception as e:
            print(f"[WARN] Không thể giải nén bằng zipfile ({e}), chuyển sang dùng unar/7z...", file=sys.stderr)
            extracted = extract_with_unar(archive_path, temp_extract_dir)
    else:
        print("[*] Nhận diện định dạng: RAR (hoặc định dạng nén tương thích unar)")
        extracted = extract_with_unar(archive_path, temp_extract_dir)

    if not extracted:
        print(f"[ERROR] Không thể giải nén file {archive_path}!", file=sys.stderr)
        return

    # Quét toàn bộ ảnh có trong thư mục vừa giải nén
    image_exts = {".png", ".jpg", ".jpeg"}
    all_images = [
        p for p in temp_extract_dir.rglob("*.*")
        if p.suffix.lower() in image_exts and not p.name.startswith(".") and "__MACOSX" not in p.parts
    ]
    all_images.sort(key=lambda p: p.name)

    total_images = len(all_images)
    print(f"[*] Tổng số ảnh tìm thấy trong file nén: {total_images}")

    if max_images > 0 and total_images > max_images:
        selected_images = all_images[:max_images]
        print(f"[*] Áp dụng giới hạn MAX_IMAGES={max_images}. Chỉ giữ lại {len(selected_images)}/{total_images} ảnh.")
    else:
        selected_images = all_images
        print(f"[*] Lấy toàn bộ {len(selected_images)} ảnh.")

    # Tạo trước cấu trúc chuẩn cho kitti_clean_split
    train_img_dir = dest_dir / "train" / "images"
    train_lbl_dir = dest_dir / "train" / "labels"
    val_img_dir = dest_dir / "val" / "images"
    val_lbl_dir = dest_dir / "val" / "labels"

    for d in (train_img_dir, train_lbl_dir, val_img_dir, val_lbl_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Lập chỉ mục file nhãn .txt
    all_labels = {
        p.stem: p for p in temp_extract_dir.rglob("*.txt")
        if not p.name.startswith(".") and "__MACOSX" not in p.parts
    }
    clean_labels = {
        p.stem.split("_")[0]: p for p in temp_extract_dir.rglob("*.txt")
        if not p.name.startswith(".") and "__MACOSX" not in p.parts
    }

    copied_images = 0
    copied_labels = 0

    for idx, img_path in enumerate(selected_images):
        parts_lower = [part.lower() for part in img_path.parts]
        if "val" in parts_lower or "valid" in parts_lower:
            target_img_dir = val_img_dir
            target_lbl_dir = val_lbl_dir
        elif "train" in parts_lower:
            target_img_dir = train_img_dir
            target_lbl_dir = train_lbl_dir
        else:
            if idx % 5 == 0 and len(selected_images) > 4:
                target_img_dir = val_img_dir
                target_lbl_dir = val_lbl_dir
            else:
                target_img_dir = train_img_dir
                target_lbl_dir = train_lbl_dir

        dest_img = target_img_dir / img_path.name
        shutil.copy2(img_path, dest_img)
        copied_images += 1

        stem = img_path.stem
        clean_stem = stem.split("_")[0]
        lbl_source = all_labels.get(stem) or clean_labels.get(clean_stem)
        if lbl_source and lbl_source.exists():
            dest_lbl = target_lbl_dir / f"{stem}.txt"
            shutil.copy2(lbl_source, dest_lbl)
            copied_labels += 1

    # Copy các file cấu hình yaml/json nếu có
    for cfg in temp_extract_dir.rglob("*.*"):
        if cfg.suffix.lower() in {".yaml", ".yml", ".json"} and not cfg.name.startswith("."):
            try:
                shutil.copy2(cfg, dest_dir / cfg.name)
            except Exception:
                pass

    print(f"[OK] Đã hoàn tất đưa {copied_images} ảnh và {copied_labels} nhãn vào {dest_dir}.")

    # Xóa toàn bộ thư mục tạm và file nén để tiết kiệm đĩa cứng Render
    shutil.rmtree(temp_extract_dir, ignore_errors=True)
    try:
        if archive_path.exists():
            archive_path.unlink()
            print("[*] Đã xóa file nén tạm thời để tiết kiệm bộ nhớ đĩa Render.")
    except Exception as e:
        print(f"[WARN] Không thể xóa file nén tạm: {e}", file=sys.stderr)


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
            temp_archive = Path("/tmp/kitti_dataset.archive")
            print(f"[INFO] Bắt đầu tải Dataset từ Google Drive (giới hạn MAX_IMAGES={max_images})...")
            success = download_from_gdrive(data_url, temp_archive)
            if success:
                extract_dataset_archive(temp_archive, kitti_dir, max_images=max_images)
    else:
        print("[INFO] Biến GDRIVE_DATA_URL không được cung cấp. Bỏ qua tải dataset.")

    print("=" * 60)
    print("[OK] Hoàn tất chuẩn bị dữ liệu. Tiếp tục khởi động máy chủ API...")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()

