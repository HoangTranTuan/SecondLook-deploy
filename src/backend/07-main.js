// =============================================================
// Module 7: Review Actions & Application Bootstrap Entry Point
// File: src/backend/07-main.js
// Depends on: 01-state.js, 02-api.js, 03..06 modules
// =============================================================

// --- Reviewer Action Buttons ---
if (btnSendSuggestion) {
  btnSendSuggestion.addEventListener("click", () => {
    if (!activeFinding) return;
    submitReviewAction(activeFinding.id, "accepted", "Đã gửi đề xuất cập nhật.");
  });
}

if (btnKeepOriginal) {
  btnKeepOriginal.addEventListener("click", () => {
    if (!activeFinding) return;
    submitReviewAction(activeFinding.id, "rejected", "Xác nhận giữ nguyên nhãn gốc.");
  });
}

if (btnApproveEdit) {
  btnApproveEdit.addEventListener("click", () => {
    if (!activeFinding) return;
    submitReviewAction(activeFinding.id, "edited", "Kỹ sư duyệt chấp thuận sửa.", {
      edited_box: activeFinding.original_box || [],
      edited_class: activeFinding.reviewer_edited_class || activeFinding.details?.original_class
    });
  });
}

if (btnRejectEdit) {
  btnRejectEdit.addEventListener("click", () => {
    if (!activeFinding) return;
    submitReviewAction(activeFinding.id, "rejected", "Kỹ sư duyệt từ chối sửa.");
  });
}

// --- Initialize Application ---
loadKittiClasses();
fetchFindings();
fetchDatasetInfo();
