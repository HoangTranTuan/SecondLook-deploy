#!/usr/bin/env python3
"""
scripts/download_gdrive.py

Script tự động tải model weights và dataset từ Google Drive khi khởi động container trên Render.
Hỗ trợ cả file .zip và .rar (kể cả WinRAR Solid RAR5):
- GDRIVE_WEIGHTS_URL : Link Google Drive của file trọng số YOLO (ví dụ kitti-yolov8m.pt)
- GDRIVE_DATA_URL    : Link Google Drive của file nén dataset (.zip hoặc .rar)
- MAX_IMAGES         : Giới hạn số lượng ảnh tối đa (mặc định 30; đặt 0 để giữ toàn bộ dataset)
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


def extract_archive_direct(archive_path: Path, kitti_dir: Path) -> bool:
    """
    Giải nén trực tiếp vào thư mục data, không qua thư mục trung gian /tmp
    để không bị nhân đôi dung lượng ổ đĩa.
    Hỗ trợ official unrar, 7z, unzip, unar, zipfile.
    """
    kitti_dir.mkdir(parents=True, exist_ok=True)
    data_dir = kitti_dir.parent

    # 1. Nếu là file ZIP
    if is_zip_file(archive_path) or zipfile.is_zipfile(archive_path):
        print("[*] Phát hiện định dạng ZIP.")
        if shutil.which("unzip"):
            print("[*] Đang giải nén ZIP bằng lệnh 'unzip'...")
            # Kiểm tra cấu trúc zip
            proc = subprocess.run(["unzip", "-l", str(archive_path)], capture_output=True, text=True)
            first_lines = proc.stdout[:2000]
            target = BASE_DIR if "data/" in first_lines else (data_dir if "kitti_clean_split/" in first_lines else kitti_dir)
            cmd = ["unzip", "-q", "-o", str(archive_path), "-d", str(target)]
            res = subprocess.run(cmd)
            if res.returncode == 0:
                return True
        try:
            print("[*] Đang giải nén ZIP bằng python zipfile...")
            with zipfile.ZipFile(archive_path, "r") as zf:
                names = zf.namelist()[:10]
                target = BASE_DIR if any(n.startswith("data/") for n in names) else (data_dir if any(n.startswith("kitti_clean_split/") for n in names) else kitti_dir)
                zf.extractall(target)
            return True
        except Exception as e:
            print(f"[WARN] Lỗi khi giải nén bằng zipfile: {e}", file=sys.stderr)

    # 2. Nếu là file RAR (hoặc định dạng khác)
    print("[*] Phát hiện định dạng RAR / Archive.")

    # Ưu tiên official unrar (chuyên trị Solid RAR5 của WinRAR)
    if shutil.which("unrar"):
        print("[*] Sử dụng official 'unrar' để giải nén trực tiếp...")
        try:
            list_proc = subprocess.run(["unrar", "lb", str(archive_path)], capture_output=True, text=True)
            first_lines = list_proc.stdout[:2000]
            target = BASE_DIR if "data/" in first_lines else (data_dir if "kitti_clean_split/" in first_lines else kitti_dir)
            cmd = ["unrar", "x", "-o+", "-inul", str(archive_path), f"{target}/"]
            res = subprocess.run(cmd)
            if res.returncode == 0:
                return True
        except Exception as e:
            print(f"[WARN] Lỗi khi chạy unrar: {e}", file=sys.stderr)

    # Phương án 2: 7z
    if shutil.which("7z") or shutil.which("7zz"):
        tool = "7zz" if shutil.which("7zz") else "7z"
        print(f"[*] Sử dụng '{tool}' để giải nén trực tiếp...")
        try:
            list_proc = subprocess.run([tool, "l", str(archive_path)], capture_output=True, text=True)
            first_lines = list_proc.stdout[:2000]
            target = BASE_DIR if "data/" in first_lines else (data_dir if "kitti_clean_split/" in first_lines else kitti_dir)
            cmd = [tool, "x", "-y", "-bso0", "-bsp0", f"-o{target}", str(archive_path)]
            res = subprocess.run(cmd)
            if res.returncode == 0:
                return True
        except Exception as e:
            print(f"[WARN] Lỗi khi chạy {tool}: {e}", file=sys.stderr)

    # Phương án 3: unar (chạy ở chế độ im lặng -q và ép đè -f)
    if shutil.which("unar"):
        print("[*] Sử dụng 'unar' để giải nén trực tiếp...")
        try:
            cmd = ["unar", "-f", "-q", "-o", str(data_dir), str(archive_path)]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode == 0:
                return True
            print(f"[ERROR] unar output: {res.stdout or res.stderr}", file=sys.stderr)
        except Exception as e:
            print(f"[WARN] Lỗi khi chạy unar: {e}", file=sys.stderr)

    return False


def prune_dataset_if_needed(kitti_dir: Path, max_images: int = 30) -> None:
    """
    Sau khi giải nén toàn bộ vào storage, nếu MAX_IMAGES > 0,
    giữ lại đúng MAX_IMAGES ảnh và xóa bớt các file còn lại để tiết kiệm ổ đĩa.
    Nếu MAX_IMAGES <= 0: giữ nguyên toàn bộ dataset.
    """
    image_exts = {".png", ".jpg", ".jpeg"}
    all_images = [
        p for p in kitti_dir.rglob("*.*")
        if p.suffix.lower() in image_exts and not p.name.startswith(".") and "__MACOSX" not in p.parts
    ]
    all_images.sort(key=lambda p: p.name)

    total_images = len(all_images)
    print(f"[*] Tổng số ảnh trong storage sau giải nén: {total_images}")

    if max_images <= 0 or total_images <= max_images:
        print(f"[OK] Giữ toàn bộ {total_images} ảnh trong storage.")
        return

    print(f"[*] Áp dụng MAX_IMAGES={max_images}. Giữ lại {max_images} ảnh và dọn dẹp bớt các ảnh thừa...")
    train_dir = kitti_dir / "train" / "images"
    val_dir = kitti_dir / "val" / "images"

    train_imgs = sorted([p for p in train_dir.glob("*.*") if p.suffix.lower() in image_exts]) if train_dir.exists() else []
    val_imgs = sorted([p for p in val_dir.glob("*.*") if p.suffix.lower() in image_exts]) if val_dir.exists() else []

    # Giữ đúng các ảnh train đầu tiên khớp với annotator_10images.json
    selected_images = set(train_imgs[:max_images])
    if val_imgs:
        selected_images.update(val_imgs[:max(2, max_images // 3)])

    selected_stems = {p.stem for p in selected_images}
    selected_stems.update({p.stem.split("_")[0] for p in selected_images})

    # Xóa ảnh thừa
    deleted_imgs = 0
    for img in all_images[max_images:]:
        try:
            img.unlink()
            deleted_imgs += 1
        except Exception:
            pass

    # Xóa nhãn thừa
    deleted_lbls = 0
    for lbl in list(kitti_dir.rglob("*.txt")):
        stem = lbl.stem
        clean_stem = stem.split("_")[0]
        if stem not in selected_stems and clean_stem not in selected_stems and stem not in ("classes", "_classes", "labels"):
            try:
                lbl.unlink()
                deleted_lbls += 1
            except Exception:
                pass

    print(f"[OK] Đã giữ lại {max_images} ảnh và dọn dẹp thành công {deleted_imgs} ảnh thừa trong storage.")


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
            print(f"[INFO] Storage đã có sẵn {len(existing_images)} ảnh (>= {max_images}), bỏ qua tải lại.")
        else:
            temp_archive = Path("/tmp/kitti_dataset.archive")
            print(f"[INFO] Bắt đầu tải Dataset từ Google Drive về storage...")
            success = download_from_gdrive(data_url, temp_archive)
            if success:
                print(f"[*] Đang tiến hành giải nén trực tiếp vào storage...")
                extracted = extract_archive_direct(temp_archive, kitti_dir)
                # XÓA NGAY FILE NÉN TẢI VỀ ĐỂ GIẢI PHÓNG DUNG LƯỢNG Ổ ĐĨA
                try:
                    if temp_archive.exists():
                        temp_archive.unlink()
                        print("[*] Đã xóa file nén tải về khỏi storage để giải phóng dung lượng đĩa.")
                except Exception as e:
                    print(f"[WARN] Không thể xóa file nén tạm: {e}", file=sys.stderr)

                if extracted:
                    prune_dataset_if_needed(kitti_dir, max_images=max_images)
                else:
                    print("[ERROR] Giải nén thất bại!", file=sys.stderr)
    else:
        print("[INFO] Biến GDRIVE_DATA_URL không được cung cấp. Bỏ qua tải dataset.")

    print("=" * 60)
    print("[OK] Hoàn tất chuẩn bị dữ liệu. Tiếp tục khởi động máy chủ API...")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
