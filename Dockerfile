# ---- Stage 1: Build ----
FROM python:3.11-slim AS builder

WORKDIR /app

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ---- Stage 2: Production ----
FROM python:3.11-slim

WORKDIR /app

# Cài đặt thư viện đồ họa hệ thống cho OpenCV / YOLO và công cụ giải nén RAR/ZIP
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    curl \
    unar \
    p7zip-full \
    && rm -rf /var/lib/apt/lists/*

# Copy virtual environment từ builder sang production
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

# Tạo user không phải root để đảm bảo an toàn
RUN useradd -m appuser

# Copy mã nguồn
COPY . .

# Phân quyền thư mục
RUN mkdir -p /app/data && chown -R appuser:appuser /app

USER appuser

# Expose port (Render sẽ tự map)
EXPOSE 8000

# Chạy tải dữ liệu từ Google Drive (nếu có cấu hình) và tự động nhận biến $PORT của Render
CMD ["sh", "-c", "python scripts/download_gdrive.py && uvicorn src.api.server:app --host 0.0.0.0 --port ${PORT:-8000}"]
