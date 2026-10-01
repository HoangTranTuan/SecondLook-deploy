// =============================================================
// Module 7: Decision Review Actions & Application Bootstrap
// File: src/backend/07-main.js
// Depends on: 01-state.js, 02-api.js, 03..06, 08 modules
// =============================================================

// --- 1. Nút: Dùng nhãn YOLO ---
if (btnUseYolo) {
  btnUseYolo.addEventListener("click", () => {
    if (!activeFinding) return;

    if (!activeFinding.suggestion_box || activeFinding.suggestion_box.length !== 4) {
      showToast("Mô hình YOLO không có dự đoán box cho đối tượng này!");
      return;
    }

    // Áp dụng box dự đoán từ YOLO
    const yoloBox = [...activeFinding.suggestion_box];
    activeFinding.original_box = yoloBox;
    activeFinding.reviewer_edited_box = yoloBox;

    // Áp dụng class dự đoán từ YOLO nếu có
    const yoloClass = activeFinding.details?.reference_class;
    if (yoloClass) {
      if (!activeFinding.details) activeFinding.details = {};
      activeFinding.details.original_class = yoloClass;
      activeFinding.reviewer_edited_class = yoloClass;
      if (metaOrigClass) metaOrigClass.innerText = yoloClass;
    }

    activeFinding.review_status = "yolo_accepted";

    const confirmBtn = btnConfirmLabel || btnSaveEdit;
    if (confirmBtn) confirmBtn.classList.remove("highlight");

    updateMetaStatus("yolo_accepted");
    updateBoxEditStatus("Dùng YOLO", "yolo-used");
    redrawVisualizerCanvas();

    submitReviewAction(activeFinding.id, "yolo_accepted", "Áp dụng nhãn dự đoán của YOLO.", {
      edited_box: yoloBox,
      edited_class: yoloClass || activeFinding.details?.original_class
    });

    if (typeof renderReportView === "function" && viewReports && viewReports.style.display !== "none") {
      renderReportView();
    }
  });
}

// --- 2. Nút: Xác nhận nhãn (Gộp giữ annotator & chỉnh sửa) ---
// Mặc định lấy box & class cuối cùng (dù là nguyên bản hay đã chỉnh sửa) vào file JSON mới
const confirmButton = btnConfirmLabel || btnSaveEdit || btnKeepAnnotator;
if (confirmButton) {
  confirmButton.addEventListener("click", () => {
    if (!activeFinding) return;

    // Lấy box và class hiện tại (nếu đã chỉnh sửa thì lấy box/class đã sửa, nếu chưa sửa thì lấy box/class annotator)
    const currentBox = (activeFinding.reviewer_edited_box && activeFinding.reviewer_edited_box.length === 4)
      ? activeFinding.reviewer_edited_box
      : (activeFinding.original_box || []);

    const currentClass = activeFinding.reviewer_edited_class ||
                         activeFinding.details?.original_class ||
                         "Car";

    activeFinding.review_status = "confirmed";
    activeFinding.original_box = currentBox.length === 4 ? [...currentBox] : null;
    activeFinding.reviewer_edited_box = currentBox.length === 4 ? [...currentBox] : null;
    activeFinding.reviewer_edited_class = currentClass;

    if (metaOrigClass) metaOrigClass.innerText = currentClass;

    confirmButton.classList.remove("highlight");
    updateMetaStatus("confirmed");
    updateBoxEditStatus("Đã xác nhận", "confirmed");
    redrawVisualizerCanvas();

    submitReviewAction(activeFinding.id, "confirmed", "Xác nhận nhãn cuối vào tập dữ liệu.", {
      edited_box: currentBox,
      edited_class: currentClass
    });

    if (typeof renderReportView === "function" && viewReports && viewReports.style.display !== "none") {
      renderReportView();
    }
  });
}

// --- Initialize Application ---
loadKittiClasses();
fetchFindings();
fetchDatasetInfo();
