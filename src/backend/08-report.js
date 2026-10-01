// =============================================================
// Module 8: Report Generator, JSON Export & Metrics Controller
// File: src/backend/08-report.js
// Depends on: 01-state.js, 02-api.js, 05-views.js
// =============================================================

/**
 * Thu thập và tính toán số liệu thống kê báo cáo theo 2 quyết định:
 * - 1. Xác nhận nhãn (confirmed: gộp giữ annotator & chỉnh sửa, lưu nhãn cuối cùng)
 * - 2. Dùng nhãn YOLO (yolo_accepted)
 * - Số file (khung hình) đã sửa / tổng số file
 * - Thời gian thực hiện (ngày, giờ, phút, năm, tháng)
 */
function getReportStats() {
  const allFrames = new Set();
  const editedFrames = new Set();

  let confirmedCount = 0;
  let yoloCount = 0;
  let pendingCount = 0;

  findingsList.forEach(item => {
    const fid = String(item.frame_id);
    allFrames.add(fid);

    const status = item.review_status;
    const isManualEdited = Boolean(item.reviewer_edited_box) || Boolean(item.reviewer_edited_class);

    if (status === "confirmed" || status === "edited" || status === "annotator_kept" || isManualEdited) {
      editedFrames.add(fid);
      confirmedCount++;
    } else if (status === "yolo_accepted" || status === "accepted") {
      editedFrames.add(fid);
      yoloCount++;
    } else {
      pendingCount++;
    }
  });

  const totalFiles = allFrames.size;
  const editedFiles = editedFrames.size;
  const filesRatioPercent = totalFiles > 0 ? ((editedFiles / totalFiles) * 100).toFixed(1) : "0.0";

  // Lấy thời gian thực hiện đầy đủ: ngày, giờ, phút, năm, tháng
  const now = new Date();
  const day = now.getDate();
  const month = now.getMonth() + 1; // 1-12
  const year = now.getFullYear();
  const hour = now.getHours();
  const minute = now.getMinutes();
  const second = now.getSeconds();

  const pad = (n) => String(n).padStart(2, "0");
  const formattedTime = `${pad(hour)}:${pad(minute)}:${pad(second)} ngày ${pad(day)}/${pad(month)}/${year}`;
  const isoTime = `${year}-${pad(month)}-${pad(day)}T${pad(hour)}:${pad(minute)}:${pad(second)}`;

  const executionTime = {
    day: day,
    month: month,
    year: year,
    hour: hour,
    minute: minute,
    second: second,
    formatted: formattedTime,
    iso: isoTime
  };

  return {
    totalFiles,
    editedFiles,
    filesRatioPercent,
    allFrames: Array.from(allFrames),
    editedFrames: Array.from(editedFrames),
    totalLabels: findingsList.length,
    confirmedCount,
    yoloCount,
    pendingCount,
    executionTime
  };
}

/**
 * Xây dựng cấu trúc dữ liệu JSON xuất ra tương tự như annotator.json
 * Quy tắc:
 * 1. Dùng nhãn YOLO: lấy box & class dự đoán từ mô hình YOLO.
 * 2. Xác nhận nhãn (hoặc mặc định): lấy box & class cuối cùng (dù là nguyên bản hay đã chỉnh sửa).
 */
function buildAnnotatorJsonData() {
  const stats = getReportStats();

  const labels = [];
  findingsList.forEach((f, idx) => {
    let finalBox = null;
    let finalClass = f.details?.original_class || "Car";
    let appliedDecision = f.review_status || "pending";

    // 1. Nhãn dùng theo YOLO
    if (f.review_status === "yolo_accepted" || f.review_status === "accepted") {
      appliedDecision = "yolo_accepted";
      finalBox = (f.suggestion_box && f.suggestion_box.length === 4)
        ? f.suggestion_box
        : f.original_box;
      finalClass = f.details?.reference_class || f.reviewer_edited_class || f.details?.original_class || "Car";
    }
    // 2. Xác nhận nhãn (lấy nhãn cuối: dù là annotator gốc hay đã chỉnh sửa)
    else {
      appliedDecision = f.review_status === "confirmed" ? "confirmed" : (f.review_status || "confirmed");
      finalBox = (f.reviewer_edited_box && f.reviewer_edited_box.length === 4)
        ? f.reviewer_edited_box
        : f.original_box;
      finalClass = f.reviewer_edited_class || f.details?.original_class || "Car";
    }

    // Nếu không có box hợp lệ (ví dụ người dùng đã xóa box thừa) thì bỏ qua
    if (!finalBox || finalBox.length !== 4) return;

    const [x1, y1, x2, y2] = finalBox.map(v => Math.round(Number(v)));
    const foundClass = KITTI_CLASSES.find(c => c.name.toLowerCase() === String(finalClass).toLowerCase());
    const clsId = foundClass ? foundClass.id : 0;
    const objId = f.details?.association?.original_object_id || `obj_${idx}`;

    labels.push({
      frame_id: String(f.frame_id).padStart(6, "0"),
      object_id: objId,
      review_status: appliedDecision,
      box: {
        object_id: objId,
        class: finalClass,
        class_id: clsId,
        bbox: [x1, y1, x2, y2]
      }
    });
  });

  return {
    dataset: "KITTI_2D",
    split: "train",
    execution_time: stats.executionTime,
    summary: {
      total_files: stats.totalFiles,
      edited_files: stats.editedFiles,
      edited_files_ratio: `${stats.editedFiles}/${stats.totalFiles}`,
      edited_files_percent: `${stats.filesRatioPercent}%`,
      total_labels: stats.totalLabels,
      confirmed_labels: stats.confirmedCount,
      yolo_labels: stats.yoloCount,
      pending_labels: stats.pendingCount
    },
    total_labels: labels.length,
    total_frames: stats.totalFiles,
    edited_frames_count: stats.editedFiles,
    labels: labels
  };
}

/**
 * Xử lý tải xuống file JSON về máy tính của người dùng
 */
function downloadAnnotatorJson() {
  if (findingsList.length === 0) {
    showToast("Chưa có dữ liệu cảnh báo để xuất file!");
    return;
  }

  const exportObj = buildAnnotatorJsonData();
  const jsonStr = JSON.stringify(exportObj, null, 2);
  const blob = new Blob([jsonStr], { type: "application/json;charset=utf-8" });

  const now = new Date();
  const pad = (n) => String(n).padStart(2, "0");
  const filename = `annotator_reviewed_${now.getFullYear()}${pad(now.getMonth() + 1)}${pad(now.getDate())}_${pad(now.getHours())}${pad(now.getMinutes())}.json`;

  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);

  showToast(`Đã xuất và tải xuống ${filename} (${exportObj.summary.edited_files}/${exportObj.summary.total_files} file đã sửa)!`);
}

/**
 * Cập nhật giao diện màn hình Báo cáo (Screen: view-reports)
 */
function renderReportView() {
  const stats = getReportStats();

  // 1. Thống kê file đã sửa trên tổng số file
  const elEditedFiles = document.getElementById("report-edited-files");
  const elTotalFiles = document.getElementById("report-total-files");
  const elFilesRatio = document.getElementById("report-files-ratio");
  const elFilesPercentBadge = document.getElementById("report-files-percent-badge");
  const elProgressFill = document.getElementById("report-files-progress-fill");

  if (elEditedFiles) elEditedFiles.innerText = stats.editedFiles;
  if (elTotalFiles) elTotalFiles.innerText = stats.totalFiles;
  if (elFilesRatio) elFilesRatio.innerText = `${stats.editedFiles} / ${stats.totalFiles} file`;
  if (elFilesPercentBadge) elFilesPercentBadge.innerText = `${stats.filesRatioPercent}%`;
  if (elProgressFill) elProgressFill.style.width = `${Math.min(100, Math.max(0, stats.filesRatioPercent))}%`;

  // 2. Thống kê theo quyết định duyệt
  const elEditedLabels = document.getElementById("report-edited-labels");
  const elTotalLabels = document.getElementById("report-total-labels");
  const elAcceptedLabels = document.getElementById("report-accepted-labels");
  const elRejectedLabels = document.getElementById("report-rejected-labels");
  const elPendingLabels = document.getElementById("report-pending-labels");

  if (elEditedLabels) elEditedLabels.innerText = stats.confirmedCount;
  if (elTotalLabels) elTotalLabels.innerText = stats.totalLabels;
  if (elAcceptedLabels) elAcceptedLabels.innerText = stats.yoloCount;
  if (elRejectedLabels) elRejectedLabels.innerText = stats.confirmedCount;
  if (elPendingLabels) elPendingLabels.innerText = stats.pendingCount;

  // 3. Thời gian thực hiện (Ngày, Giờ, Phút, Năm, Tháng)
  const elExecutionTime = document.getElementById("report-execution-time");
  const elExecutionTimeDetail = document.getElementById("report-execution-time-detail");

  if (elExecutionTime) {
    elExecutionTime.innerText = stats.executionTime.formatted;
  }
  if (elExecutionTimeDetail) {
    elExecutionTimeDetail.innerHTML = `
      <span>Ngày: <strong>${stats.executionTime.day}</strong></span> |
      <span>Tháng: <strong>${stats.executionTime.month}</strong></span> |
      <span>Năm: <strong>${stats.executionTime.year}</strong></span> |
      <span>Giờ: <strong>${stats.executionTime.hour}h ${stats.executionTime.minute}p</strong></span>
    `;
  }

  // 4. Bảng danh sách các frame/file đã duyệt
  const tableBody = document.getElementById("report-edited-table-body");
  const emptyNote = document.getElementById("report-edited-table-empty");

  if (tableBody) {
    tableBody.innerHTML = "";
    const reviewedItems = findingsList.filter(f =>
      f.review_status === "confirmed" ||
      f.review_status === "edited" ||
      f.review_status === "yolo_accepted" ||
      f.review_status === "accepted" ||
      f.review_status === "annotator_kept" ||
      f.review_status === "rejected" ||
      Boolean(f.reviewer_edited_box) ||
      Boolean(f.reviewer_edited_class)
    );

    if (reviewedItems.length === 0) {
      if (emptyNote) emptyNote.style.display = "block";
    } else {
      if (emptyNote) emptyNote.style.display = "none";
      reviewedItems.forEach((item, index) => {
        const tr = document.createElement("tr");

        let currentBox = item.original_box;
        let currentClass = item.details?.original_class || "—";
        let statusBadgeHtml = '<span class="report-status-tag" style="background:#e0f2fe; color:#0369a1; font-weight:700;">✔️ Đã xác nhận nhãn</span>';

        if (item.review_status === "yolo_accepted" || item.review_status === "accepted") {
          currentBox = item.suggestion_box || item.original_box;
          currentClass = item.details?.reference_class || currentClass;
          statusBadgeHtml = '<span class="report-status-tag" style="background:#dcfce7; color:#15803d; font-weight:700;">🟢 Dùng nhãn YOLO</span>';
        } else {
          currentBox = item.reviewer_edited_box || item.original_box;
          currentClass = item.reviewer_edited_class || currentClass;
          statusBadgeHtml = '<span class="report-status-tag edited" style="background:#e0f2fe; color:#0369a1; font-weight:700;">✔️ Đã xác nhận nhãn</span>';
        }

        const boxStr = currentBox ? currentBox.map(v => Math.round(Number(v))).join(", ") : "—";
        const errTypeLabel = ERROR_MAP[item.error_type]?.label || item.error_type;

        tr.innerHTML = `
          <td><strong>#${index + 1}</strong></td>
          <td><span class="report-frame-badge">${item.frame_id}</span></td>
          <td><span class="report-type-badge">${errTypeLabel}</span></td>
          <td>
            <strong style="color: #0f172a;">${currentClass}</strong>
          </td>
          <td><code style="font-size: 12px; background: #f1f5f9; padding: 2px 6px; border-radius: 4px;">[${boxStr}]</code></td>
          <td>${statusBadgeHtml}</td>
          <td>
            <button class="btn-goto-frame" onclick="gotoFrameReview('${item.id}')" style="padding: 4px 10px; font-size: 12px; background: #f1f5f9; border: 1px solid #cbd5e1; border-radius: 6px; cursor: pointer; font-weight: 600; color: #0f172a;">
              Xem lại
            </button>
          </td>
        `;
        tableBody.appendChild(tr);
      });
    }
  }

  // 5. Cập nhật Preview JSON
  const previewEl = document.getElementById("report-json-preview");
  if (previewEl) {
    try {
      const sample = buildAnnotatorJsonData();
      const previewObj = {
        dataset: sample.dataset,
        split: sample.split,
        execution_time: sample.execution_time,
        summary: sample.summary,
        total_frames: sample.total_frames,
        edited_frames_count: sample.edited_frames_count,
        total_labels: sample.total_labels,
        labels_sample: sample.labels.slice(0, 3),
        _note: sample.labels.length > 3 ? `... và ${sample.labels.length - 3} nhãn khác đã được cấu trúc đầy đủ.` : "Toàn bộ nhãn."
      };
      previewEl.innerText = JSON.stringify(previewObj, null, 2);
    } catch (_) {}
  }
}

/**
 * Chuyển nhanh tới khung hình cần xem lại từ bảng báo cáo
 */
function gotoFrameReview(findingId) {
  const target = findingsList.find(f => f.id === findingId);
  if (target) {
    switchView("review");
    openDetail(target);
  }
}

// --- Event Listeners ---
const btnDownloadJson = document.getElementById("btn-download-json");
if (btnDownloadJson) {
  btnDownloadJson.addEventListener("click", downloadAnnotatorJson);
}

const btnRefreshReport = document.getElementById("btn-refresh-report");
if (btnRefreshReport) {
  btnRefreshReport.addEventListener("click", () => {
    renderReportView();
    showToast("Đã cập nhật dữ liệu thống kê báo cáo mới nhất!");
  });
}
