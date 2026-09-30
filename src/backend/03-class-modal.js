// =============================================================
// Module 3: Class Selector Modal & Autocomplete
// File: src/backend/03-class-modal.js
// Depends on: 01-state.js
// =============================================================

let classModalCallback = null;
let classModalCancelCallback = null;
let selectedClassObj = null;
let activeSuggestionIndex = 0;
let currentFilteredClasses = [];

function openClassSelectModal({ title, initialClass, onConfirm, onCancel }) {
  if (!classSelectModal) return;
  classModalCallback = onConfirm;
  classModalCancelCallback = onCancel;
  selectedClassObj = null;
  activeSuggestionIndex = 0;

  if (classModalTitle && title) {
    classModalTitle.innerText = title;
  }

  // Xác định class ban đầu nếu có
  if (initialClass) {
    const found = KITTI_CLASSES.find(c =>
      c.name.toLowerCase() === String(initialClass).toLowerCase() ||
      c.id.toString() === String(initialClass).trim()
    );
    if (found) {
      selectedClassObj = found;
    }
  }

  classSelectModal.style.display = "flex";
  if (classSearchInput) {
    classSearchInput.value = "";
  }
  if (btnClearClassSearch) {
    btnClearClassSearch.style.display = "none";
  }

  renderQuickChips();
  filterAndRenderSuggestions("");
  updateClassModalUI();

  setTimeout(() => {
    if (classSearchInput) {
      classSearchInput.focus();
      classSearchInput.select();
    }
  }, 50);
}

function closeClassSelectModal(isCancel = false) {
  if (!classSelectModal) return;
  classSelectModal.style.display = "none";
  if (isCancel && typeof classModalCancelCallback === "function") {
    classModalCancelCallback();
  }
  classModalCallback = null;
  classModalCancelCallback = null;
  selectedClassObj = null;
}

function confirmClassSelection() {
  if (!selectedClassObj) {
    showToast("Vui lòng chọn 1 class hợp lệ!");
    return;
  }
  const chosen = { ...selectedClassObj };
  const cb = classModalCallback;
  closeClassSelectModal(false);
  if (typeof cb === "function") {
    cb(chosen);
  }
}

function updateClassModalUI() {
  if (selectedClassObj) {
    if (classPreviewBadge) {
      classPreviewBadge.innerText = `${selectedClassObj.name} (Mã: ${selectedClassObj.id})`;
    }
    if (btnClassModalConfirm) {
      btnClassModalConfirm.disabled = false;
    }
  } else {
    if (classPreviewBadge) {
      classPreviewBadge.innerText = "— Chưa chọn —";
    }
    if (btnClassModalConfirm) {
      btnClassModalConfirm.disabled = true;
    }
  }

  // Cập nhật trạng thái active của các chip nhanh
  if (classQuickChips) {
    const chipBtns = classQuickChips.querySelectorAll(".class-chip");
    chipBtns.forEach(btn => {
      const cid = parseInt(btn.getAttribute("data-id"), 10);
      btn.classList.toggle("selected", selectedClassObj && selectedClassObj.id === cid);
    });
  }
}

function renderQuickChips() {
  if (!classQuickChips) return;
  classQuickChips.innerHTML = "";
  KITTI_CLASSES.forEach(item => {
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = `class-chip ${selectedClassObj && selectedClassObj.id === item.id ? "selected" : ""}`;
    chip.setAttribute("data-id", item.id);
    chip.innerHTML = `<span class="chip-num">${item.id}</span><span>${item.name}</span>`;
    chip.addEventListener("click", () => {
      selectedClassObj = item;
      updateClassModalUI();
      renderSuggestionsList(classSearchInput ? classSearchInput.value : "");
    });
    classQuickChips.appendChild(chip);
  });
}

function filterAndRenderSuggestions(query) {
  const q = (query || "").trim().toLowerCase();
  if (!q) {
    currentFilteredClasses = [...KITTI_CLASSES];
    activeSuggestionIndex = selectedClassObj
      ? currentFilteredClasses.findIndex(c => c.id === selectedClassObj.id)
      : 0;
    if (activeSuggestionIndex < 0) activeSuggestionIndex = 0;
  } else {
    currentFilteredClasses = KITTI_CLASSES.filter(item => {
      const matchId = item.id.toString() === q || item.id.toString().startsWith(q);
      const matchName = item.name.toLowerCase().includes(q);
      return matchId || matchName;
    });

    // Ưu tiên: 1. Khớp chính xác ID  2. Tên bắt đầu bằng từ khóa  3. Tên chứa từ khóa
    currentFilteredClasses.sort((a, b) => {
      const aIdExact = a.id.toString() === q;
      const bIdExact = b.id.toString() === q;
      if (aIdExact && !bIdExact) return -1;
      if (!aIdExact && bIdExact) return 1;

      const aNameStart = a.name.toLowerCase().startsWith(q);
      const bNameStart = b.name.toLowerCase().startsWith(q);
      if (aNameStart && !bNameStart) return -1;
      if (!aNameStart && bNameStart) return 1;

      return a.id - b.id;
    });

    if (currentFilteredClasses.length > 0) {
      selectedClassObj = currentFilteredClasses[0];
      activeSuggestionIndex = 0;
      updateClassModalUI();
    }
  }

  renderSuggestionsList(q);
}

function renderSuggestionsList(query = "") {
  if (!classSuggestionsList) return;
  classSuggestionsList.innerHTML = "";

  if (currentFilteredClasses.length === 0) {
    classSuggestionsList.innerHTML = `
      <div style="padding: 16px; text-align: center; color: #94a3b8; font-size: 13.5px;">
        Không tìm thấy class nào khớp với "<strong>${escapeHtml(query)}</strong>".<br>
        Hỗ trợ nhập mã số (0 - 6) hoặc tên class KITTI (Car, Pedestrian...).
      </div>
    `;
    return;
  }

  currentFilteredClasses.forEach((item, idx) => {
    const isSelected = selectedClassObj && selectedClassObj.id === item.id;
    const isHighlighted = idx === activeSuggestionIndex;

    const row = document.createElement("div");
    row.className = `class-suggestion-item ${isSelected ? "selected" : ""} ${isHighlighted ? "highlighted" : ""}`;

    // Tô sáng phần text khớp tìm kiếm
    let displayName = item.name;
    if (query) {
      const regex = new RegExp(`(${escapeRegex(query)})`, "gi");
      displayName = item.name.replace(regex, `<span class="sug-match-highlight">$1</span>`);
    }

    row.innerHTML = `
      <div class="sug-left">
        <span class="sug-id-badge">${item.id}</span>
        <span class="sug-name">${displayName}</span>
      </div>
      <div style="font-size: 12.5px; color: ${isSelected ? '#0d9488' : '#94a3b8'}; font-weight: 600;">
        ${isSelected ? '✓ Đang chọn' : 'Enter để chọn'}
      </div>
    `;

    row.addEventListener("click", () => {
      selectedClassObj = item;
      activeSuggestionIndex = idx;
      updateClassModalUI();
      renderSuggestionsList(classSearchInput ? classSearchInput.value : "");
    });

    row.addEventListener("dblclick", () => {
      selectedClassObj = item;
      confirmClassSelection();
    });

    classSuggestionsList.appendChild(row);
  });
}

// --- Modal Events Setup ---
if (classSearchInput) {
  classSearchInput.addEventListener("input", (e) => {
    const val = e.target.value;
    if (btnClearClassSearch) {
      btnClearClassSearch.style.display = val ? "block" : "none";
    }
    filterAndRenderSuggestions(val);
  });

  classSearchInput.addEventListener("keydown", (e) => {
    if (e.key === "ArrowDown") {
      e.preventDefault();
      if (currentFilteredClasses.length > 0) {
        activeSuggestionIndex = (activeSuggestionIndex + 1) % currentFilteredClasses.length;
        selectedClassObj = currentFilteredClasses[activeSuggestionIndex];
        updateClassModalUI();
        renderSuggestionsList(classSearchInput.value);
      }
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      if (currentFilteredClasses.length > 0) {
        activeSuggestionIndex = (activeSuggestionIndex - 1 + currentFilteredClasses.length) % currentFilteredClasses.length;
        selectedClassObj = currentFilteredClasses[activeSuggestionIndex];
        updateClassModalUI();
        renderSuggestionsList(classSearchInput.value);
      }
    } else if (e.key === "Enter") {
      e.preventDefault();
      confirmClassSelection();
    } else if (e.key === "Escape") {
      e.preventDefault();
      closeClassSelectModal(true);
    }
  });
}

if (btnClearClassSearch) {
  btnClearClassSearch.addEventListener("click", () => {
    classSearchInput.value = "";
    btnClearClassSearch.style.display = "none";
    filterAndRenderSuggestions("");
    classSearchInput.focus();
  });
}

if (btnClassModalConfirm) {
  btnClassModalConfirm.addEventListener("click", confirmClassSelection);
}
if (btnClassModalCancel) {
  btnClassModalCancel.addEventListener("click", () => closeClassSelectModal(true));
}
if (btnClassModalClose) {
  btnClassModalClose.addEventListener("click", () => closeClassSelectModal(true));
}
if (classSelectModal) {
  classSelectModal.addEventListener("click", (e) => {
    if (e.target === classSelectModal) {
      closeClassSelectModal(true);
    }
  });
}

// Nút [✏️ Đổi] class trong cột thông tin bên phải
if (btnEditOrigClass) {
  btnEditOrigClass.addEventListener("click", () => {
    if (!activeFinding) return;
    const currentClassName = activeFinding.details?.original_class || "Car";
    openClassSelectModal({
      title: "Đổi lớp (Class) cho Bounding Box",
      initialClass: currentClassName,
      onConfirm: (selectedClass) => {
        if (!activeFinding.details) activeFinding.details = {};
        activeFinding.details.original_class = selectedClass.name;
        activeFinding.reviewer_edited_class = selectedClass.name;
        if (metaOrigClass) metaOrigClass.innerText = selectedClass.name;
        markFindingAsEdited();
        redrawVisualizerCanvas();
        showToast(`Đã đổi class thành "${selectedClass.name}" (mã ${selectedClass.id})! Bấm "Duyệt sửa" để lưu.`);
      },
      onCancel: () => {}
    });
  });
}
