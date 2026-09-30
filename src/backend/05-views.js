// =============================================================
// Module 5: View Switcher, Alerts List & Detail Info Panel
// File: src/backend/05-views.js
// Depends on: 01-state.js, 02-api.js, 06-canvas.js
// =============================================================

// --- View Switcher ---
function switchView(target) {
  if (navData) navData.classList.remove("active");
  if (navAlerts) navAlerts.classList.remove("active");
  if (navReview) navReview.classList.remove("active");
  if (navReports) navReports.classList.remove("active");

  if (viewData) viewData.style.display = "none";
  if (viewList) viewList.style.display = "none";
  if (viewDetail) viewDetail.style.display = "none";
  if (viewReports) viewReports.style.display = "none";

  if (target === "data") {
    if (navData) navData.classList.add("active");
    if (viewData) viewData.style.display = "block";
    fetchDatasetInfo();
  } else if (target === "alerts") {
    if (navAlerts) navAlerts.classList.add("active");
    if (viewList) viewList.style.display = "block";
    renderCards();
  } else if (target === "review") {
    if (navReview) navReview.classList.add("active");
    if (viewDetail) viewDetail.style.display = "block";
    if (activeFinding) {
      openDetail(activeFinding);
    } else if (findingsList.length > 0) {
      openDetail(findingsList[0]);
    }
  } else if (target === "reports") {
    if (navReports) navReports.classList.add("active");
    if (viewReports) viewReports.style.display = "block";
    if (typeof renderReportView === "function") {
      renderReportView();
    }
  }
}

if (navData) navData.addEventListener("click", () => switchView("data"));
if (navAlerts) navAlerts.addEventListener("click", () => switchView("alerts"));
if (navReview) navReview.addEventListener("click", () => switchView("review"));
if (navReports) navReports.addEventListener("click", () => switchView("reports"));
if (btnBack) btnBack.addEventListener("click", () => switchView("alerts"));

// --- UI Rendering: Screen 1 List of Alerts ---
function renderCards() {
  if (!cardsContainer) return;
  cardsContainer.innerHTML = "";

  let filtered = findingsList.filter(item => {
    const matchesFilter = (currentFilter === "all" || item.error_type === currentFilter);
    const q = searchQuery.toLowerCase().trim();
    const matchesSearch = !q || item.frame_id.includes(q) || (ERROR_MAP[item.error_type]?.label || "").toLowerCase().includes(q);
    return matchesFilter && matchesSearch;
  });

  if (filtered.length === 0) {
    if (findingsList.length === 0) {
      cardsContainer.innerHTML = `
        <div style="padding: 60px 20px; text-align: center; color: #475569;">
          <div style="font-size: 50px; margin-bottom: 16px;">🔍</div>
          <h3 style="font-size: 20px; font-weight: 700; color: #0f172a; margin-bottom: 10px;">
            Chưa có cảnh báo nào
          </h3>
          <p style="max-width: 520px; margin: 0 auto 24px; font-size: 14px; line-height: 1.6; color: #64748b;">
            Hệ thống chưa nạp dữ liệu. Vui lòng chuyển sang tab <strong>Dữ liệu</strong> để tải lên file JSON nhãn đối tượng (ví dụ: <code>annotator.json</code>). Mô hình <strong>YOLOv8</strong> sẽ được chạy trực tiếp để kiểm tra sai sót và tạo cảnh báo cho bạn xem và duyệt.
          </p>
          <button onclick="switchView('data')" style="padding: 11px 24px; background: #2563eb; color: #fff; border: none; border-radius: 8px; font-weight: 600; cursor: pointer; font-size: 14px; box-shadow: 0 4px 6px -1px rgba(37,99,235,0.25);">
            📁 Nạp file JSON nhãn ngay
          </button>
        </div>
      `;
    } else {
      cardsContainer.innerHTML = `<div style="padding: 40px; text-align: center; color: #64748b;">
        Không tìm thấy cảnh báo nào phù hợp với bộ lọc hiện tại.
      </div>`;
    }
    return;
  }

  filtered.forEach((finding, idx) => {
    const errorInfo = ERROR_MAP[finding.error_type] || { label: finding.error_type, desc: "" };
    const isHigh = finding.aggregate_score >= 0.8;
    const priorityText = isHigh ? "Cao" : (finding.aggregate_score >= 0.4 ? "Vừa" : "Thấp");
    const priorityClass = isHigh ? "cao" : (finding.aggregate_score >= 0.4 ? "vua" : "thap");
    const isSelected = activeFinding && (activeFinding.id === finding.id || idx === 0 && !activeFinding);

    const card = document.createElement("div");
    card.className = `finding-card ${isSelected ? "active-selected" : ""}`;
    card.innerHTML = `
      <img class="card-thumbnail" src="/api/frames/${finding.frame_id}/image" alt="Frame ${finding.frame_id}">
      <div class="card-info">
        <div class="card-id">${finding.frame_id}</div>
        <div class="card-type">${errorInfo.label}</div>
      </div>
      <div class="card-right">
        <span class="priority-badge ${priorityClass}">${priorityText}</span>
        <svg class="chevron-right-icon" viewBox="0 0 24 24">
          <polyline points="9 18 15 12 9 6"></polyline>
        </svg>
      </div>
    `;

    card.addEventListener("click", () => {
      openDetail(finding);
    });

    cardsContainer.appendChild(card);
  });
}

// --- UI Rendering: Screen 2 Detail View & Meta ---
function openDetail(finding) {
  activeFinding = finding;

  // Switch Nav state
  if (navData) navData.classList.remove("active");
  if (navAlerts) navAlerts.classList.remove("active");
  if (navReview) navReview.classList.add("active");

  // Switch View display
  if (viewData) viewData.style.display = "none";
  if (viewList) viewList.style.display = "none";
  if (viewDetail) viewDetail.style.display = "block";

  // Populate text info
  if (detailHeading) detailHeading.innerText = `Kiểm tra nhãn #${finding.frame_id}`;
  const errInfo = ERROR_MAP[finding.error_type] || { label: finding.error_type, desc: "" };
  if (detailErrorBadge) detailErrorBadge.innerText = errInfo.label;
  if (detailPriorityBadge) detailPriorityBadge.innerText = finding.aggregate_score >= 0.8 ? "Ưu tiên cao" : "Ưu tiên vừa";
  if (detailDescription) detailDescription.innerText = errInfo.desc;

  if (metaScore) metaScore.innerText = finding.aggregate_score.toFixed(4);
  if (metaOrigClass) metaOrigClass.innerText = finding.details?.original_class || "—";
  if (metaRefClass) metaRefClass.innerText = finding.details?.reference_class || "—";

  // Hiển thị Độ tin cậy YOLO trong bảng thông tin bên phải
  const rawConf = finding.details?.association?.reference_confidence ??
                  finding.details?.reference_confidence ??
                  finding.confidence ??
                  null;
  if (rawConf !== null && !isNaN(rawConf)) {
    const confNum = Number(rawConf);
    const pct = (confNum * 100).toFixed(1).replace(/\.0$/, "");
    if (metaConfidence) metaConfidence.innerText = `${pct}% (${confNum.toFixed(4)})`;
  } else {
    if (metaConfidence) metaConfidence.innerText = "—";
  }

  updateMetaStatus(finding.review_status);

  // Reset zoom và pan mỗi khi mở finding mới
  canvasZoom = 1.0;
  panX = 0;
  panY = 0;
  if (typeof updateZoomBadge === "function") updateZoomBadge();

  // Lưu lại box ban đầu để hỗ trợ khôi phục (revert/undo)
  initialOriginalBox = finding.original_box ? [...finding.original_box] : null;
  if (typeof updateBoxEditStatus === "function") {
    updateBoxEditStatus(finding.review_status === "edited" ? "Đã sửa" : "Gốc", finding.review_status === "edited" ? "edited" : "");
  }
  if (typeof setToolMode === "function") setToolMode("select");

  // Mini overview image
  if (detailMiniImg) detailMiniImg.src = `/api/frames/${finding.frame_id}/image`;

  // Render Visualizer Canvas
  if (typeof renderCanvasWithBoxes === "function") {
    renderCanvasWithBoxes(finding);
  }
}

function updateMetaStatus(status) {
  if (!metaStatus) return;
  const map = {
    "pending": "Chờ duyệt",
    "confirmed": "Đã xác nhận nhãn",
    "annotator_kept": "Đã xác nhận nhãn",
    "yolo_accepted": "Dùng nhãn YOLO",
    "edited": "Đã xác nhận nhãn",
    "accepted": "Dùng nhãn YOLO",
    "rejected": "Đã xác nhận nhãn"
  };
  metaStatus.innerText = map[status] || status;
}

// --- Filter Buttons & Search Input ---
filterButtons.forEach(btn => {
  btn.addEventListener("click", () => {
    filterButtons.forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    currentFilter = btn.getAttribute("data-filter");
    renderCards();
  });
});

if (searchInput) {
  searchInput.addEventListener("input", (e) => {
    searchQuery = e.target.value;
    renderCards();
  });
}
