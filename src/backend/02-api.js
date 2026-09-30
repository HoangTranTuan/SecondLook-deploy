// =============================================================
// Module 2: API Services (Fetch, Submit Review, Dataset Info)
// File: src/backend/02-api.js
// Depends on: 01-state.js
// =============================================================

async function loadKittiClasses() {
  try {
    const res = await fetch("/api/classes");
    if (res.ok) {
      const dict = await res.json();
      KITTI_CLASSES = Object.entries(dict).map(([k, v]) => ({
        id: parseInt(k, 10),
        name: String(v)
      })).sort((a, b) => a.id - b.id);
    }
  } catch (err) {
    console.warn("Không thể tải /api/classes, dùng mặc định KITTI:", err);
  }
}

async function fetchFindings() {
  try {
    const res = await fetch("/api/findings");
    if (!res.ok) throw new Error("Network response was not ok");
    const data = await res.json();
    findingsList = data.findings || [];
    renderCards();

    if (findingsList.length === 0) {
      switchView("data");
    } else if (!activeFinding) {
      activeFinding = findingsList[0];
    }
  } catch (err) {
    console.error("Lỗi khi tải dữ liệu findings:", err);
    cardsContainer.innerHTML = `<div style="padding: 30px; text-align: center; color: #ef4444;">
      Không thể kết nối với API backend (/api/findings). Vui lòng đảm bảo server đang chạy.
    </div>`;
  }
}

async function fetchDatasetInfo() {
  try {
    const res = await fetch("/api/dataset/info");
    if (!res.ok) return;
    const info = await res.json();
    if (trainImagesCount) trainImagesCount.innerText = `${info.train.images.toLocaleString()} ảnh`;
    if (valImagesCount) valImagesCount.innerText = `${info.val.images.toLocaleString()} ảnh`;
    if (activeFilename) activeFilename.innerText = info.active_findings_file;
    if (activeFindingsCount) activeFindingsCount.innerText = `${info.loaded_findings_count} findings`;
  } catch (err) {
    console.error("Lỗi lấy thông tin dataset:", err);
  }
}

async function submitReviewAction(findingId, action, notes, extraData = {}) {
  try {
    const payload = { action, notes, ...extraData };
    if (activeFinding && activeFinding.id === findingId) {
      if (!payload.edited_box && activeFinding.original_box) {
        payload.edited_box = activeFinding.original_box;
      }
      if (!payload.edited_class && (activeFinding.reviewer_edited_class || activeFinding.details?.original_class)) {
        payload.edited_class = activeFinding.reviewer_edited_class || activeFinding.details?.original_class;
      }
    }

    const res = await fetch(`/api/findings/${findingId}/review`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });
    if (!res.ok) throw new Error("Review submission failed");
    const updated = await res.json();

    if (activeFinding && activeFinding.id === findingId) {
      activeFinding.review_status = updated.review_status;
      activeFinding.original_box = updated.original_box;
      if (updated.details && updated.details.original_class) {
        if (!activeFinding.details) activeFinding.details = {};
        activeFinding.details.original_class = updated.details.original_class;
        if (metaOrigClass) metaOrigClass.innerText = updated.details.original_class;
      }
      initialOriginalBox = updated.original_box ? [...updated.original_box] : null;
      updateMetaStatus(updated.review_status);
    }

    const idx = findingsList.findIndex(f => f.id === findingId);
    if (idx !== -1) {
      findingsList[idx].review_status = updated.review_status;
      findingsList[idx].original_box = updated.original_box;
      if (updated.details && updated.details.original_class) {
        if (!findingsList[idx].details) findingsList[idx].details = {};
        findingsList[idx].details.original_class = updated.details.original_class;
      }
    }

    updateBoxEditStatus("Đã lưu", "");
    if (btnSaveEdit) {
      btnSaveEdit.classList.remove("highlight");
    }

    let msg = "Đã cập nhật quyết định duyệt!";
    if (action === "confirmed" || action === "edited") {
      msg = "Đã xác nhận nhãn cuối vào file JSON thành công!";
    } else if (action === "yolo_accepted" || action === "accepted") {
      msg = "Đã chọn: Dùng nhãn YOLO vào file JSON!";
    } else if (action === "annotator_kept" || action === "rejected") {
      msg = "Đã chọn: Giữ nhãn Annotator gốc vào file JSON!";
    }
    showToast(msg);
  } catch (err) {
    console.error("Lỗi gửi quyết định review:", err);
    showToast("Lỗi khi gửi duyệt: " + err.message);
  }
}
