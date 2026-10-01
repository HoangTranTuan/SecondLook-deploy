// =============================================================
// Module 6: Canvas Zoom, Pan, Drawing & Box Annotation Controller
// File: src/backend/06-canvas.js
// Depends on: 01-state.js, 03-class-modal.js
// =============================================================

// --- Zoom & Pan Engine State ---
let panX = 0;
let panY = 0;
let isPanning = false;
let startMouseX = 0;
let startMouseY = 0;
let activeCanvasImage = null;

// --- Tool Modes & Box Editing State ---
let currentToolMode = "select"; // 'select' | 'draw'
let isDrawingNewBox = false;
let drawTempBox = null;
let drawStartImgX = 0;
let drawStartImgY = 0;

let isDraggingBox = false;
let isResizingBox = false;
let activeHandleName = null;
let dragStartImgX = 0;
let dragStartImgY = 0;
let dragStartBox = null;

function setToolMode(mode) {
  currentToolMode = mode;
  if (btnToolSelect) btnToolSelect.classList.toggle("active", mode === "select");
  if (btnToolDraw) btnToolDraw.classList.toggle("active", mode === "draw");
  if (canvas) {
    if (mode === "draw") {
      canvas.style.cursor = "crosshair";
    } else {
      canvas.style.cursor = canvasZoom > 1.05 ? "grab" : "default";
    }
  }
}

function updateBoxEditStatus(statusText, badgeClass) {
  if (boxEditStatus) {
    boxEditStatus.innerText = statusText;
    boxEditStatus.className = "toolbar-status-badge " + (badgeClass || "");
  }
}

function markFindingAsEdited() {
  if (activeFinding) {
    activeFinding.review_status = "edited";
    if (activeFinding.original_box && activeFinding.original_box.length === 4) {
      activeFinding.reviewer_edited_box = [...activeFinding.original_box];
    }
  }
  updateBoxEditStatus("Đã sửa", "edited");
  if (typeof updateMetaStatus === "function") updateMetaStatus("edited");
  const targetBtn = btnConfirmLabel || btnSaveEdit;
  if (targetBtn) {
    targetBtn.classList.add("highlight");
  }
}

function updateZoomBadge() {
  if (zoomLevelBadge) {
    zoomLevelBadge.innerText = `${Math.round(canvasZoom * 100)}%`;
  }
  if (canvas && currentToolMode === "select") {
    if (canvasZoom > 1.05) {
      canvas.classList.add("can-pan");
    } else {
      canvas.classList.remove("can-pan");
    }
  }
}

function clampPan() {
  if (!canvas) return;
  if (canvasZoom <= 1.0) {
    canvasZoom = 1.0;
    panX = 0;
    panY = 0;
    return;
  }
  // Giới hạn để ảnh không bị kéo mất khỏi khung nhìn
  const minPanX = canvas.width * (1 - canvasZoom) - canvas.width * 0.12;
  const maxPanX = canvas.width * 0.12;
  panX = Math.min(maxPanX, Math.max(minPanX, panX));

  const minPanY = canvas.height * (1 - canvasZoom) - canvas.height * 0.12;
  const maxPanY = canvas.height * 0.12;
  panY = Math.min(maxPanY, Math.max(minPanY, panY));
}

function applyZoom(newZoom, centerX, centerY) {
  if (!canvas || !activeCanvasImage) return;

  newZoom = Math.min(8.0, Math.max(1.0, newZoom));
  if (centerX === undefined || centerY === undefined) {
    centerX = canvas.width / 2;
    centerY = canvas.height / 2;
  }

  // Zoom tương đối theo điểm con trỏ chuột
  panX = centerX - (centerX - panX) * (newZoom / canvasZoom);
  panY = centerY - (centerY - panY) * (newZoom / canvasZoom);
  canvasZoom = newZoom;

  clampPan();
  updateZoomBadge();
  redrawVisualizerCanvas();
}

function resetZoom() {
  canvasZoom = 1.0;
  panX = 0;
  panY = 0;
  updateZoomBadge();
  redrawVisualizerCanvas();
}

function focusOnFindingBox() {
  if (!canvas || !activeFinding || !activeCanvasImage) return;
  const box = activeFinding.suggestion_box || activeFinding.original_box;
  if (!box || box.length !== 4) {
    resetZoom();
    return;
  }

  const [x1, y1, x2, y2] = box;
  const boxW = Math.max(10, x2 - x1);
  const boxH = Math.max(10, y2 - y1);
  const centerX = (x1 + x2) / 2;
  const centerY = (y1 + y2) / 2;

  // Tính mức zoom phù hợp để đối tượng chiếm khoảng 30% khung nhìn
  let targetZoom = Math.min(canvas.width / (boxW * 3.2), canvas.height / (boxH * 3.2));
  targetZoom = Math.min(6.0, Math.max(1.8, targetZoom));

  canvasZoom = targetZoom;
  panX = (canvas.width / 2) - (centerX * canvasZoom);
  panY = (canvas.height / 2) - (centerY * canvasZoom);

  clampPan();
  updateZoomBadge();
  redrawVisualizerCanvas();
}

function getMouseImageCoords(e) {
  const rect = canvas.getBoundingClientRect();
  const canvasX = (e.clientX - rect.left) * (canvas.width / rect.width);
  const canvasY = (e.clientY - rect.top) * (canvas.height / rect.height);
  const imgX = (canvasX - panX) / canvasZoom;
  const imgY = (canvasY - panY) / canvasZoom;
  return {
    imgX: Math.max(0, Math.min(canvas.width, imgX)),
    imgY: Math.max(0, Math.min(canvas.height, imgY)),
    canvasX,
    canvasY
  };
}

function getHandleAt(imgX, imgY, box) {
  if (!box || box.length !== 4) return null;
  const [x1, y1, x2, y2] = box;
  const hitDist = 12 / Math.sqrt(canvasZoom);
  const dist = (px, py) => Math.hypot(imgX - px, imgY - py);

  // 4 góc
  if (dist(x1, y1) <= hitDist) return { type: "handle", name: "tl", cursor: "nwse-resize" };
  if (dist(x2, y1) <= hitDist) return { type: "handle", name: "tr", cursor: "nesw-resize" };
  if (dist(x2, y2) <= hitDist) return { type: "handle", name: "br", cursor: "nwse-resize" };
  if (dist(x1, y2) <= hitDist) return { type: "handle", name: "bl", cursor: "nesw-resize" };

  // 4 tâm cạnh
  if (dist((x1 + x2) / 2, y1) <= hitDist) return { type: "handle", name: "tc", cursor: "ns-resize" };
  if (dist((x1 + x2) / 2, y2) <= hitDist) return { type: "handle", name: "bc", cursor: "ns-resize" };
  if (dist(x1, (y1 + y2) / 2) <= hitDist) return { type: "handle", name: "lc", cursor: "ew-resize" };
  if (dist(x2, (y1 + y2) / 2) <= hitDist) return { type: "handle", name: "rc", cursor: "ew-resize" };

  // Thân box để di chuyển
  if (imgX >= x1 && imgX <= x2 && imgY >= y1 && imgY <= y2) {
    return { type: "body", name: "move", cursor: "move" };
  }

  return null;
}

function redrawVisualizerCanvas() {
  if (!activeCanvasImage || !activeFinding || !canvas || !ctx) return;

  const img = activeCanvasImage;
  canvas.width = img.naturalWidth || 1242;
  canvas.height = img.naturalHeight || 375;

  ctx.clearRect(0, 0, canvas.width, canvas.height);

  ctx.save();
  // Áp dụng phép dời hình và phóng to thu nhỏ
  ctx.translate(panX, panY);
  ctx.scale(canvasZoom, canvasZoom);

  // 1. Vẽ ảnh gốc KITTI
  ctx.drawImage(img, 0, 0, canvas.width, canvas.height);

  // Độ dày viền tự động điều chỉnh theo tỉ lệ zoom
  const adaptiveLineWidth = Math.max(2, 3.5 / Math.sqrt(canvasZoom));

  // 2. Nhãn Annotator -> Màu đỏ (#ef4444)
  if (activeFinding.original_box && activeFinding.original_box.length === 4) {
    const [x1, y1, x2, y2] = activeFinding.original_box;
    const w = x2 - x1;
    const h = y2 - y1;

    ctx.save();
    // Nền mờ đỏ trong box
    ctx.fillStyle = "rgba(239, 68, 68, 0.08)";
    ctx.fillRect(x1, y1, w, h);

    // Viền đỏ nét liền
    ctx.strokeStyle = "#ef4444";
    ctx.lineWidth = adaptiveLineWidth;
    ctx.setLineDash([]);
    ctx.strokeRect(x1, y1, w, h);

    // Vẽ 8 điểm điều khiển (handles) khi ở chế độ Chọn & Di chuyển
    if (currentToolMode === "select") {
      const handleSize = Math.max(6, 8 / Math.sqrt(canvasZoom));
      const halfH = handleSize / 2;
      const handles = [
        [x1, y1], [x2, y1], [x2, y2], [x1, y2], // 4 góc
        [(x1 + x2) / 2, y1], [(x1 + x2) / 2, y2], // cạnh trên/dưới
        [x1, (y1 + y2) / 2], [x2, (y1 + y2) / 2]  // cạnh trái/phải
      ];

      ctx.fillStyle = "#ffffff";
      ctx.strokeStyle = "#ef4444";
      ctx.lineWidth = Math.max(1.5, 2 / Math.sqrt(canvasZoom));

      handles.forEach(([hx, hy]) => {
        ctx.fillRect(hx - halfH, hy - halfH, handleSize, handleSize);
        ctx.strokeRect(hx - halfH, hy - halfH, handleSize, handleSize);
      });
    }
    ctx.restore();
  }

  // 3. Khung vẽ tạm thời khi đang Tạo Box Mới
  if (isDrawingNewBox && drawTempBox) {
    const [dx1, dy1, dx2, dy2] = drawTempBox;
    ctx.save();
    ctx.fillStyle = "rgba(239, 68, 68, 0.18)";
    ctx.fillRect(dx1, dy1, dx2 - dx1, dy2 - dy1);
    ctx.strokeStyle = "#ef4444";
    ctx.lineWidth = adaptiveLineWidth;
    ctx.setLineDash([6 / canvasZoom, 3 / canvasZoom]);
    ctx.strokeRect(dx1, dy1, dx2 - dx1, dy2 - dy1);
    ctx.restore();
  }

  // 4. Dự đoán YOLO -> Màu xanh (#22c55e) nét đứt
  // Không ghi chữ/tag lên box YOLO để tránh rối và không che khuất vật thể
  if (activeFinding.suggestion_box && activeFinding.suggestion_box.length === 4) {
    const [x1, y1, x2, y2] = activeFinding.suggestion_box;
    const w = x2 - x1;
    const h = y2 - y1;

    ctx.save();
    ctx.strokeStyle = "#22c55e"; // Xanh YOLO nét đứt
    ctx.lineWidth = adaptiveLineWidth;
    ctx.setLineDash([8 / canvasZoom, 4 / canvasZoom]);
    ctx.strokeRect(x1, y1, w, h);
    ctx.restore();
  }

  ctx.restore();
}

function renderCanvasWithBoxes(finding) {
  const img = new Image();
  img.crossOrigin = "anonymous";
  img.src = `/api/frames/${finding.frame_id}/image`;

  img.onload = () => {
    activeCanvasImage = img;
    redrawVisualizerCanvas();
  };

  img.onerror = () => {
    console.error("Không thể tải ảnh cho frame:", finding.frame_id);
  };
}

// --- Annotation Tools Buttons Listeners ---
if (btnToolSelect) {
  btnToolSelect.addEventListener("click", () => setToolMode("select"));
}

if (btnToolDraw) {
  btnToolDraw.addEventListener("click", () => {
    setToolMode("draw");
    showToast("Chế độ vẽ: Kéo thả chuột trên ảnh để tạo box mới.");
  });
}

if (btnToolDelete) {
  btnToolDelete.addEventListener("click", () => {
    if (!activeFinding || !activeFinding.original_box) {
      showToast("Không có box annotator nào để xóa!");
      return;
    }
    activeFinding.original_box = null;
    updateBoxEditStatus("Đã xóa", "deleted");
    markFindingAsEdited();
    redrawVisualizerCanvas();
    showToast("Đã xóa box annotator. Bấm 'Khôi phục' nếu muốn hoàn tác.");
  });
}

if (btnToolRevert) {
  btnToolRevert.addEventListener("click", () => {
    if (!activeFinding) return;
    activeFinding.original_box = initialOriginalBox ? [...initialOriginalBox] : null;
    updateBoxEditStatus("Gốc", "");
    redrawVisualizerCanvas();
    showToast("Đã khôi phục lại box ban đầu!");
  });
}

// --- Zoom Buttons Event Listeners ---
if (btnZoomIn) {
  btnZoomIn.addEventListener("click", () => applyZoom(canvasZoom * 1.3));
}
if (btnZoomOut) {
  btnZoomOut.addEventListener("click", () => applyZoom(canvasZoom / 1.3));
}
if (btnZoomFocus) {
  btnZoomFocus.addEventListener("click", focusOnFindingBox);
}
if (btnZoomReset) {
  btnZoomReset.addEventListener("click", resetZoom);
}

// --- Canvas Wheel & Mouse Events ---
if (canvas) {
  // Cuộn chuột để Zoom mượt mà vào vị trí con trỏ
  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    if (!activeCanvasImage) return;

    const rect = canvas.getBoundingClientRect();
    const mouseCanvasX = (e.clientX - rect.left) * (canvas.width / rect.width);
    const mouseCanvasY = (e.clientY - rect.top) * (canvas.height / rect.height);

    const zoomFactor = e.deltaY < 0 ? 1.18 : 0.85;
    applyZoom(canvasZoom * zoomFactor, mouseCanvasX, mouseCanvasY);
  }, { passive: false });

  // Chuột xuống (Mousedown)
  canvas.addEventListener("mousedown", (e) => {
    if (e.button !== 0 || !activeCanvasImage) return;

    const { imgX, imgY } = getMouseImageCoords(e);

    // Chế độ 1: Vẽ box mới
    if (currentToolMode === "draw") {
      isDrawingNewBox = true;
      drawStartImgX = imgX;
      drawStartImgY = imgY;
      drawTempBox = [imgX, imgY, imgX, imgY];
      return;
    }

    // Chế độ 2: Chọn & di chuyển/sửa box
    if (currentToolMode === "select") {
      const target = getHandleAt(imgX, imgY, activeFinding?.original_box);
      if (target) {
        if (target.type === "handle") {
          isResizingBox = true;
          activeHandleName = target.name;
          dragStartImgX = imgX;
          dragStartImgY = imgY;
          dragStartBox = [...activeFinding.original_box];
          return;
        } else if (target.type === "body") {
          isDraggingBox = true;
          dragStartImgX = imgX;
          dragStartImgY = imgY;
          dragStartBox = [...activeFinding.original_box];
          return;
        }
      }

      // Bấm ngoài box khi đang zoom: Kéo góc nhìn (Pan)
      if (canvasZoom > 1.05) {
        isPanning = true;
        startMouseX = e.clientX;
        startMouseY = e.clientY;
        canvas.classList.add("dragging");
      }
    }
  });

  // Double-click to toggle focus / reset
  canvas.addEventListener("dblclick", () => {
    if (canvasZoom > 1.05) {
      resetZoom();
    } else {
      focusOnFindingBox();
    }
  });
}

// Rê chuột (Mousemove) trên toàn màn hình
window.addEventListener("mousemove", (e) => {
  if (!activeCanvasImage || !canvas) return;

  const { imgX, imgY } = getMouseImageCoords(e);

  // 1. Đang vẽ box mới
  if (isDrawingNewBox) {
    const x1 = Math.min(drawStartImgX, imgX);
    const y1 = Math.min(drawStartImgY, imgY);
    const x2 = Math.max(drawStartImgX, imgX);
    const y2 = Math.max(drawStartImgY, imgY);
    drawTempBox = [x1, y1, x2, y2];
    redrawVisualizerCanvas();
    return;
  }

  // 2. Đang di chuyển box Annotator
  if (isDraggingBox && dragStartBox && activeFinding) {
    const dx = imgX - dragStartImgX;
    const dy = imgY - dragStartImgY;
    const boxW = dragStartBox[2] - dragStartBox[0];
    const boxH = dragStartBox[3] - dragStartBox[1];

    let nx1 = Math.max(0, Math.min(canvas.width - boxW, dragStartBox[0] + dx));
    let ny1 = Math.max(0, Math.min(canvas.height - boxH, dragStartBox[1] + dy));
    activeFinding.original_box = [nx1, ny1, nx1 + boxW, ny1 + boxH];

    markFindingAsEdited();
    redrawVisualizerCanvas();
    return;
  }

  // 3. Đang thay đổi kích thước box qua các điểm điều khiển (Resize)
  if (isResizingBox && dragStartBox && activeHandleName && activeFinding) {
    const dx = imgX - dragStartImgX;
    const dy = imgY - dragStartImgY;

    let nx1 = dragStartBox[0];
    let ny1 = dragStartBox[1];
    let nx2 = dragStartBox[2];
    let ny2 = dragStartBox[3];

    if (activeHandleName.includes("l")) nx1 = Math.min(dragStartBox[0] + dx, dragStartBox[2] - 5);
    if (activeHandleName.includes("r")) nx2 = Math.max(dragStartBox[2] + dx, dragStartBox[0] + 5);
    if (activeHandleName.includes("t")) ny1 = Math.min(dragStartBox[1] + dy, dragStartBox[3] - 5);
    if (activeHandleName.includes("b")) ny2 = Math.max(dragStartBox[3] + dy, dragStartBox[1] + 5);

    nx1 = Math.max(0, nx1);
    ny1 = Math.max(0, ny1);
    nx2 = Math.min(canvas.width, nx2);
    ny2 = Math.min(canvas.height, ny2);

    activeFinding.original_box = [nx1, ny1, nx2, ny2];
    markFindingAsEdited();
    redrawVisualizerCanvas();
    return;
  }

  // 4. Đang kéo ảnh (Pan)
  if (isPanning) {
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;

    const dx = (e.clientX - startMouseX) * scaleX;
    const dy = (e.clientY - startMouseY) * scaleY;

    panX += dx;
    panY += dy;

    startMouseX = e.clientX;
    startMouseY = e.clientY;

    clampPan();
    redrawVisualizerCanvas();
    return;
  }

  // 5. Cập nhật con trỏ chuột khi hover
  if (currentToolMode === "draw") {
    canvas.style.cursor = "crosshair";
  } else if (currentToolMode === "select") {
    const target = getHandleAt(imgX, imgY, activeFinding?.original_box);
    if (target) {
      canvas.style.cursor = target.cursor;
    } else {
      canvas.style.cursor = canvasZoom > 1.05 ? "grab" : "default";
    }
  }
});

// Thả chuột (Mouseup)
window.addEventListener("mouseup", () => {
  // Kết thúc vẽ box mới
  if (isDrawingNewBox) {
    isDrawingNewBox = false;
    if (drawTempBox && (drawTempBox[2] - drawTempBox[0] >= 6) && (drawTempBox[3] - drawTempBox[1] >= 6)) {
      const newCoords = [...drawTempBox];
      drawTempBox = null;
      redrawVisualizerCanvas();

      // Mở modal yêu cầu chọn class cho box mới vẽ
      openClassSelectModal({
        title: "Chọn lớp (Class) cho Box mới tạo",
        initialClass: activeFinding.details?.original_class || "Car",
        onConfirm: (selectedClass) => {
          activeFinding.original_box = newCoords;
          if (!activeFinding.details) activeFinding.details = {};
          activeFinding.details.original_class = selectedClass.name;
          activeFinding.reviewer_edited_class = selectedClass.name;
          if (metaOrigClass) metaOrigClass.innerText = selectedClass.name;

          setToolMode("select");
          updateBoxEditStatus("Đã tạo mới", "created");
          markFindingAsEdited();
          redrawVisualizerCanvas();
          showToast(`Đã tạo box mới với class "${selectedClass.name}" (mã ${selectedClass.id})! Bấm "Duyệt sửa" để lưu.`);
        },
        onCancel: () => {
          setToolMode("select");
          redrawVisualizerCanvas();
          showToast("Đã hủy tạo box.");
        }
      });
      return;
    }
    drawTempBox = null;
    redrawVisualizerCanvas();
  }

  if (isDraggingBox || isResizingBox) {
    isDraggingBox = false;
    isResizingBox = false;
    activeHandleName = null;
    dragStartBox = null;
  }

  if (isPanning) {
    isPanning = false;
    if (canvas) canvas.classList.remove("dragging");
  }
});

// Phím tắt bàn phím tiện ích
window.addEventListener("keydown", (e) => {
  // Tránh phím tắt khi đang nhập liệu trong ô search
  if (document.activeElement && (document.activeElement.tagName === "INPUT" || document.activeElement.tagName === "TEXTAREA")) {
    return;
  }

  // Phím Delete hoặc Backspace: Xóa box Annotator
  if (e.key === "Delete" || e.key === "Backspace") {
    if (viewDetail && viewDetail.style.display !== "none" && activeFinding && activeFinding.original_box) {
      activeFinding.original_box = null;
      updateBoxEditStatus("Đã xóa", "deleted");
      markFindingAsEdited();
      redrawVisualizerCanvas();
      showToast("Đã xóa box annotator qua phím tắt Delete.");
    }
  }

  // Phím Escape: Hủy vẽ box, về lại chế độ chọn
  if (e.key === "Escape") {
    setToolMode("select");
    isDrawingNewBox = false;
    drawTempBox = null;
    redrawVisualizerCanvas();
  }
});
