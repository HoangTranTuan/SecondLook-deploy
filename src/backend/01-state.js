// =============================================================
// Module 1: State Management, Constants & DOM Bindings
// File: src/backend/01-state.js
// =============================================================

// --- Global Application State ---
let findingsList = [];
let activeFinding = null;
let currentFilter = "all";
let searchQuery = "";
let selectedFileToUpload = null;
let canvasZoom = 1.0;
let initialOriginalBox = null;

// --- Error Type Translation Mapping ---
const ERROR_MAP = {
  "box_perturbation": { label: "Box lệch", desc: "Khung nhãn lệch khỏi xe hoặc vật thể." },
  "class_mutation": { label: "Sai lớp", desc: "Lớp nhãn bị gán sai danh mục so với vật thể thực tế." },
  "missing_box": { label: "Thiếu vật thể", desc: "Phát hiện đối tượng chưa được gán nhãn trong khung hình." },
  "spurious_box": { label: "Box thừa", desc: "Khung nhãn thừa, không tương ứng với vật thể thực tế." },
  "annotation": { label: "Nhãn đối tượng", desc: "Đối tượng gán nhãn từ tập dữ liệu của annotator." }
};

// --- DOM Elements: Navigation & Views ---
const navData = document.getElementById("nav-data");
const navAlerts = document.getElementById("nav-alerts");
const navReview = document.getElementById("nav-review");
const navReports = document.getElementById("nav-reports");

const viewData = document.getElementById("view-data");
const viewList = document.getElementById("view-list");
const viewDetail = document.getElementById("view-detail");
const viewReports = document.getElementById("view-reports");

const cardsContainer = document.getElementById("cards-container");
const btnBack = document.getElementById("btn-back");
const searchInput = document.getElementById("search-input");
const filterButtons = document.querySelectorAll(".filter-btn");

// --- DOM Elements: Detail Panel ---
const detailHeading = document.getElementById("detail-heading");
const detailErrorBadge = document.getElementById("detail-error-badge");
const detailPriorityBadge = document.getElementById("detail-priority-badge");
const detailDescription = document.getElementById("detail-description");
const detailMiniImg = document.getElementById("detail-mini-img");
const metaScore = document.getElementById("meta-score");
const metaOrigClass = document.getElementById("meta-orig-class");
const metaRefClass = document.getElementById("meta-ref-class");
const metaConfidence = document.getElementById("meta-confidence");
const metaStatus = document.getElementById("meta-status");
const canvas = document.getElementById("visualizer-canvas");
const ctx = canvas.getContext("2d");

// --- DOM Elements: Annotation Tools ---
const btnToolSelect = document.getElementById("btn-tool-select");
const btnToolDraw = document.getElementById("btn-tool-draw");
const btnToolDelete = document.getElementById("btn-tool-delete");
const btnToolRevert = document.getElementById("btn-tool-revert");
const boxEditStatus = document.getElementById("box-edit-status");

// --- DOM Elements: Zoom Controls ---
const btnZoomIn = document.getElementById("btn-zoom-in");
const btnZoomOut = document.getElementById("btn-zoom-out");
const btnZoomFocus = document.getElementById("btn-zoom-focus");
const btnZoomReset = document.getElementById("btn-zoom-reset");
const zoomLevelBadge = document.getElementById("zoom-level-badge");

// --- DOM Elements: Decision Action Buttons ---
const btnUseYolo = document.getElementById("btn-use-yolo");
const btnConfirmLabel = document.getElementById("btn-confirm-label");

// Aliases for compatibility
const btnSaveEdit = btnConfirmLabel;
const btnKeepAnnotator = btnConfirmLabel;
const btnSendSuggestion = btnUseYolo;
const btnKeepOriginal = btnConfirmLabel;
const btnApproveEdit = btnConfirmLabel;
const btnRejectEdit = btnConfirmLabel;
const toast = document.getElementById("toast");

// --- DOM Elements: Data Management ---
const dropzone = document.getElementById("dropzone");
const jsonFileInput = document.getElementById("json-file-input");
const selectedFileInfo = document.getElementById("selected-file-info");
const selectedFileName = document.getElementById("selected-file-name");
const selectedFileSize = document.getElementById("selected-file-size");
const btnUploadSubmit = document.getElementById("btn-upload-submit");
const btnResetDataset = document.getElementById("btn-reset-dataset");
const trainImagesCount = document.getElementById("train-images-count");
const valImagesCount = document.getElementById("val-images-count");
const activeFilename = document.getElementById("active-filename");
const activeFindingsCount = document.getElementById("active-findings-count");

// --- DOM Elements: Class Selector Modal ---
const classSelectModal = document.getElementById("class-select-modal");
const classModalTitle = document.getElementById("class-modal-title");
const classSearchInput = document.getElementById("class-search-input");
const btnClearClassSearch = document.getElementById("btn-clear-class-search");
const classQuickChips = document.getElementById("class-quick-chips");
const classSuggestionsList = document.getElementById("class-suggestions-list");
const classPreviewBadge = document.getElementById("class-preview-badge");
const btnClassModalConfirm = document.getElementById("btn-class-modal-confirm");
const btnClassModalCancel = document.getElementById("btn-class-modal-cancel");
const btnClassModalClose = document.getElementById("btn-class-modal-close");
const btnEditOrigClass = document.getElementById("btn-edit-orig-class");

// --- KITTI Classes (source: configs/kitti_class_names.yaml) ---
let KITTI_CLASSES = [
  { id: 0, name: "Car" },
  { id: 1, name: "Van" },
  { id: 2, name: "Truck" },
  { id: 3, name: "Pedestrian" },
  { id: 4, name: "Person_sitting" },
  { id: 5, name: "Cyclist" },
  { id: 6, name: "Tram" }
];

// --- Toast Utility ---
let toastTimeout = null;
function showToast(msg) {
  toast.innerText = msg;
  toast.classList.add("show");
  if (toastTimeout) clearTimeout(toastTimeout);
  toastTimeout = setTimeout(() => {
    toast.classList.remove("show");
  }, 3500);
}

// --- HTML/Regex Escape Helpers ---
function escapeHtml(str) {
  return String(str).replace(/[&<>"']/g, m => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
  }[m]));
}

function escapeRegex(str) {
  return str.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}
