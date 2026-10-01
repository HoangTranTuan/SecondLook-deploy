// =============================================================
// Module 4: Upload & Circular Progress Controller
// File: src/backend/04-upload.js
// Depends on: 01-state.js, 02-api.js, 05-views.js (called on finish)
// =============================================================

// --- Drag & Drop / File Upload Handlers (Screen 0) ---
if (dropzone) {
  dropzone.addEventListener("click", () => {
    if (jsonFileInput) jsonFileInput.click();
  });

  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });

  dropzone.addEventListener("dragleave", () => {
    dropzone.classList.remove("dragover");
  });

  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      handleFileSelection(e.dataTransfer.files[0]);
    }
  });
}

if (jsonFileInput) {
  jsonFileInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files.length > 0) {
      handleFileSelection(e.target.files[0]);
    }
  });
}

function handleFileSelection(file) {
  if (!file.name.toLowerCase().endsWith(".json")) {
    showToast("Vui lòng chỉ chọn file có định dạng .json!");
    return;
  }
  selectedFileToUpload = file;
  if (selectedFileName) selectedFileName.innerText = `File đã chọn: ${file.name}`;
  if (selectedFileSize) selectedFileSize.innerText = `${(file.size / 1024).toFixed(1)} KB`;
  if (selectedFileInfo) selectedFileInfo.style.display = "flex";
  if (btnUploadSubmit) {
    btnUploadSubmit.disabled = false;
    btnUploadSubmit.innerText = `Nạp ${file.name} vào hệ thống`;
  }
}

// --- Circular Progress Controller (Vòng tròn % ở giữa) ---
let progressTimer = null;
let animatedProgress = 0;
const CIRCUMFERENCE = 364.42;

function updateCircleUI(percent, titleText, descText) {
  const circleBar = document.getElementById("circle-progress-bar");
  const percentVal = document.getElementById("circle-percent-val");
  const statusTitle = document.getElementById("progress-status-title");
  const statusDesc = document.getElementById("progress-status-desc");

  const clamped = Math.min(100, Math.max(0, percent));
  const offset = CIRCUMFERENCE - (clamped / 100) * CIRCUMFERENCE;

  if (circleBar) circleBar.style.strokeDashoffset = offset.toFixed(2);
  if (percentVal) percentVal.innerText = Math.round(clamped);
  if (titleText && statusTitle) {
    statusTitle.innerHTML = `<span class="progress-pulse-dot"></span>${titleText}`;
  }
  if (descText && statusDesc) {
    statusDesc.innerText = descText;
  }
}

function startYoloProgress() {
  const overlay = document.getElementById("yolo-progress-overlay");
  if (overlay) overlay.classList.add("show");

  animatedProgress = 0;
  updateCircleUI(0, "Đang nạp file & kết nối server...", "Đang đọc nội dung file JSON và gửi tới backend...");

  if (progressTimer) clearInterval(progressTimer);

  progressTimer = setInterval(() => {
    // Tăng mượt từ 0% lên ~93% trong lúc chờ server chạy YOLO
    if (animatedProgress < 20) {
      animatedProgress += 1.8;
      updateCircleUI(
        animatedProgress,
        "Đang khởi tạo YOLOv8...",
        "Nạp trọng số kitti-yolov8m.pt và khởi tạo cấu hình suy luận CPU..."
      );
    } else if (animatedProgress < 60) {
      animatedProgress += 0.8;
      updateCircleUI(
        animatedProgress,
        "Đang chạy suy luận mô hình YOLO...",
        "Phát hiện bounding box và phân loại các đối tượng trên từng khung hình KITTI..."
      );
    } else if (animatedProgress < 82) {
      animatedProgress += 0.4;
      updateCircleUI(
        animatedProgress,
        "Đang so khớp Hungarian & IoU...",
        "Đối chiếu nhãn Annotator và dự đoán mô hình để phát hiện sai khác..."
      );
    } else if (animatedProgress < 94) {
      animatedProgress += 0.15;
      updateCircleUI(
        animatedProgress,
        "Đang phân tích và xếp loại cảnh báo...",
        "Tính điểm bất thường cho box lệch, sai class, thiếu box, box thừa..."
      );
    }
  }, 100);
}

function finishYoloProgress(callback) {
  if (progressTimer) clearInterval(progressTimer);
  animatedProgress = 100;
  updateCircleUI(100, "Hoàn tất phân tích!", "Đã quét xong các nhãn. Đang mở danh sách cảnh báo...");

  setTimeout(() => {
    const overlay = document.getElementById("yolo-progress-overlay");
    if (overlay) overlay.classList.remove("show");
    if (typeof callback === "function") callback();
  }, 600);
}

function stopYoloProgressWithError() {
  if (progressTimer) clearInterval(progressTimer);
  const overlay = document.getElementById("yolo-progress-overlay");
  if (overlay) overlay.classList.remove("show");
  animatedProgress = 0;
  updateCircleUI(0);
}

// --- Submit Upload & Reset Listeners ---
if (btnUploadSubmit) {
  btnUploadSubmit.addEventListener("click", async () => {
    if (!selectedFileToUpload) return;

    btnUploadSubmit.disabled = true;
    btnUploadSubmit.innerText = "⏳ Đang chạy mô hình YOLO phân tích...";

    startYoloProgress();

    const reader = new FileReader();
    reader.onload = async (e) => {
      try {
        const jsonContent = JSON.parse(e.target.result);
        const response = await fetch("/api/dataset/upload-json", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            filename: selectedFileToUpload.name,
            content: jsonContent
          })
        });

        if (!response.ok) {
          let errorMsg = "Không thể tải lên hoặc chạy mô hình YOLO";
          try {
            const errData = await response.json();
            errorMsg = errData.detail || errorMsg;
          } catch (_) {}
          throw new Error(errorMsg);
        }

        const result = await response.json();

        finishYoloProgress(async () => {
          showToast(result.message || `Đã chạy YOLO thành công! Tìm thấy ${result.total_findings} cảnh báo.`);
          await fetchFindings();
          await fetchDatasetInfo();
          switchView("alerts");
        });

      } catch (err) {
        console.error("Lỗi parse hoặc gửi file JSON:", err);
        stopYoloProgressWithError();
        showToast("Lỗi: " + err.message);
      } finally {
        btnUploadSubmit.disabled = false;
        btnUploadSubmit.innerText = `Nạp ${selectedFileToUpload.name} vào hệ thống`;
      }
    };

    reader.onerror = () => {
      stopYoloProgressWithError();
      showToast("Không thể đọc file từ máy!");
      btnUploadSubmit.disabled = false;
      btnUploadSubmit.innerText = `Nạp ${selectedFileToUpload.name} vào hệ thống`;
    };

    reader.readAsText(selectedFileToUpload, "utf-8");
  });
}

if (btnResetDataset) {
  btnResetDataset.addEventListener("click", async () => {
    if (!confirm("Bạn có chắc chắn muốn đặt lại dữ liệu (xóa sạch các cảnh báo hiện tại)?")) return;
    try {
      const res = await fetch("/api/dataset/reset", { method: "POST" });
      if (!res.ok) throw new Error("Reset thất bại");
      const data = await res.json();
      showToast(data.message || "Đã đặt lại dữ liệu.");
      findingsList = [];
      activeFinding = null;
      renderCards();
      fetchDatasetInfo();
      switchView("data");
    } catch (err) {
      showToast("Lỗi reset: " + err.message);
    }
  });
}
