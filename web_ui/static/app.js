/**
 * Hospital Ward Monitor — HITL Studio (app.js)
 */
"use strict";

const S = {
  frameIdx: 0,
  totalFrames: 0,
  fps: 15,
  width: 1920,
  height: 1080,
  playing: false,
  speed: 1.0,
  activeBbox: null,
  drawingBbox: null,
  savedBoxes: [],
  classes: [],
  classCounts: {},
  videoLoaded: false,
  ws: null,
  frameLoadInProgress: false,
};

const D = {
  videoSelect: document.getElementById("video-select"),
  canvas: document.getElementById("video-canvas"),
  bboxSvg: document.getElementById("bbox-svg"),
  svgSaved: document.getElementById("svg-saved-layer"),
  svgManual: document.getElementById("svg-manual-layer"),
  svgDrawing: document.getElementById("svg-drawing-layer"),
  cropCanvas: document.getElementById("crop-canvas"),
  cropPlaceholder: document.getElementById("crop-placeholder"),
  noPH: document.getElementById("no-video-placeholder"),
  scrubber: document.getElementById("scrubber"),
  frameCur: document.getElementById("frame-current"),
  frameTotal: document.getElementById("frame-total"),
  timeCur: document.getElementById("time-current"),
  timeDuration: document.getElementById("time-duration"),
  btnPlay: document.getElementById("btn-play"),
  btnPrev5: document.getElementById("btn-prev5"),
  btnNext5: document.getElementById("btn-next5"),
  btnPrev30: document.getElementById("btn-prev30"),
  btnNext30: document.getElementById("btn-next30"),
  speedSelect: document.getElementById("speed-select"),
  modeBadge: document.getElementById("mode-badge"),
  frameBoxesBadge: document.getElementById("frame-boxes-badge"),
  btnUndoBox: document.getElementById("btn-undo-box"),
  btnClearFrame: document.getElementById("btn-clear-frame"),
  bboxCoords: document.getElementById("bbox-coords"),
  savedBoxesList: document.getElementById("saved-boxes-list"),
  classGrid: document.getElementById("class-grid"),
  hdrImgCount: document.getElementById("hdr-img-count"),
  hdrBoxCount: document.getElementById("hdr-box-count"),
  btnExport: document.getElementById("btn-export"),
  btnExportBottom: document.getElementById("btn-export-bottom"),
  exportInfo: document.getElementById("export-info"),
  btnLoadVideo: document.getElementById("btn-load-video"),
  modalVideo: document.getElementById("modal-video"),
  modalVideoPath: document.getElementById("modal-video-path"),
  btnModalCancel: document.getElementById("btn-modal-cancel"),
  btnModalLoad: document.getElementById("btn-modal-load"),
  toast: document.getElementById("toast"),
  qStatus: document.getElementById("q-status"),
  qBlurBar: document.getElementById("q-blur-bar"),
  qBlurVal: document.getElementById("q-blur-val"),
  qBriBar: document.getElementById("q-bri-bar"),
  qBriVal: document.getElementById("q-bri-val"),
  tabYolo: document.getElementById("tab-yolo"),
  tabZone: document.getElementById("tab-zone"),
  panelYolo: document.getElementById("panel-yolo"),
  panelZone: document.getElementById("panel-zone"),
  zoneType: document.getElementById("zone-type"),
  zoneTargetId: document.getElementById("zone-target-id"),
  zoneLabel: document.getElementById("zone-label"),
  btnSaveZone: document.getElementById("btn-save-zone"),
  zonesSummary: document.getElementById("zones-summary"),
};

let toastTimer = null;
function showToast(msg, type = "info", duration = 3500) {
  D.toast.textContent = msg;
  D.toast.className = `toast ${type}`;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => D.toast.classList.add("hidden"), duration);
}

async function api(method, path, body = null) {
  const opts = { method, headers: { "Content-Type": "application/json" } };
  if (body) opts.body = JSON.stringify(body);
  const r = await fetch(path, opts);
  if (!r.ok) {
    const err = await r.json().catch(() => ({ detail: r.statusText }));
    throw new Error(err.detail || r.statusText);
  }
  return r.json();
}

(async function init() {
  try {
    const cls = await api("GET", "/api/classes");
    S.classes = cls.classes || [];
    await refreshStats();
    await refreshVideoList();
    await refreshZones();
    const info = await api("GET", "/api/video/info");
    if (info.loaded) {
      applyVideoInfo(info);
      await loadFrame(0);
      await fetchSavedBoxes(0);
    }
  } catch (e) {
    console.warn("Init:", e);
  }
  bindEvents();
})();

async function refreshVideoList() {
  const data = await api("GET", "/api/videos");
  D.videoSelect.innerHTML = "";
  (data.videos || []).forEach((v) => {
    const opt = document.createElement("option");
    opt.value = v.path;
    opt.textContent = v.name;
    if (v.path === data.current_path) opt.selected = true;
    D.videoSelect.appendChild(opt);
  });
}

async function refreshStats() {
  const st = await api("GET", "/api/dataset/stats");
  S.classCounts = st.class_counts || {};
  D.hdrImgCount.textContent = `Images: ${st.total_images}`;
  D.hdrBoxCount.textContent = `Boxes: ${st.total_boxes}`;
  renderClassButtons();
}

function renderClassButtons() {
  D.classGrid.innerHTML = "";
  S.classes.forEach((c) => {
    const btn = document.createElement("button");
    btn.className = "cls-btn";
    const cnt = S.classCounts[c.name] || 0;
    btn.innerHTML = `<span>${c.name}</span><span class="cls-count">${cnt}</span>`;
    btn.addEventListener("click", () => saveCurrentBoxAs(c.name));
    D.classGrid.appendChild(btn);
  });
}

function applyVideoInfo(info) {
  S.videoLoaded = true;
  S.totalFrames = info.total_frames;
  S.fps = info.fps;
  S.width = info.width;
  S.height = info.height;
  S.frameIdx = 0;
  S.activeBbox = null;

  D.scrubber.max = Math.max(0, info.total_frames - 1);
  D.frameTotal.textContent = `/ ${info.total_frames}`;
  D.timeDuration.textContent = `/ ${info.duration_s.toFixed(1)}s`;
  D.noPH.style.display = "none";
  D.canvas.style.aspectRatio = `${info.width} / ${info.height}`;
  updateCropPreview();
}

async function loadFrame(idx) {
  if (!S.videoLoaded || S.frameLoadInProgress) return;
  S.frameLoadInProgress = true;
  idx = Math.max(0, Math.min(idx, S.totalFrames - 1));
  S.frameIdx = idx;

  return new Promise((resolve) => {
    const img = new Image();
    img.onload = () => {
      const ctx = D.canvas.getContext("2d");
      D.canvas.width = img.naturalWidth || S.width;
      D.canvas.height = img.naturalHeight || S.height;
      ctx.drawImage(img, 0, 0);
      updateScrubber();
      renderOverlay();
      S.frameLoadInProgress = false;
      resolve();
    };
    img.onerror = () => { S.frameLoadInProgress = false; resolve(); };
    img.src = `/api/frame/${idx}?t=${Date.now()}`;
  });
}

function updateScrubber() {
  D.scrubber.value = S.frameIdx;
  D.frameCur.textContent = S.frameIdx;
  D.timeCur.textContent = (S.frameIdx / Math.max(1, S.fps)).toFixed(1) + "s";
}

async function fetchSavedBoxes(frameIdx) {
  if (!S.videoLoaded) return;
  const data = await api("GET", `/api/labels/${frameIdx}`);
  S.savedBoxes = data.boxes || [];
  renderOverlay();
  renderSavedBoxesList();
}

function renderSavedBoxesList() {
  D.frameBoxesBadge.textContent = `${S.savedBoxes.length} saved box${S.savedBoxes.length !== 1 ? "es" : ""} on frame`;
  D.savedBoxesList.innerHTML = "";
  if (!S.savedBoxes.length) {
    D.savedBoxesList.innerHTML = `<li class="proposal-empty">No boxes saved on this frame yet</li>`;
    return;
  }
  S.savedBoxes.forEach((b) => {
    const li = document.createElement("li");
    li.className = "box-item";
    li.innerHTML = `<span><b>${b.class_name}</b></span><span class="muted">${b.x2 - b.x1}×${b.y2 - b.y1}</span>`;
    D.savedBoxesList.appendChild(li);
  });
}

function getScale() {
  const cw = D.canvas.offsetWidth, ch = D.canvas.offsetHeight;
  const sw = D.canvas.width || S.width, sh = D.canvas.height || S.height;
  return { sx: cw / sw, sy: ch / sh, cw, ch };
}

function renderOverlay() {
  D.svgSaved.innerHTML = "";
  D.svgManual.innerHTML = "";
  if (S.playing) return;
  const { sx, sy } = getScale();

  S.savedBoxes.forEach((b) => {
    const rect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    rect.setAttribute("x", Math.round(b.x1 * sx));
    rect.setAttribute("y", Math.round(b.y1 * sy));
    rect.setAttribute("width", Math.round((b.x2 - b.x1) * sx));
    rect.setAttribute("height", Math.round((b.y2 - b.y1) * sy));
    rect.setAttribute("class", "saved-box-rect");
    D.svgSaved.appendChild(rect);

    const txt = document.createElementNS("http://www.w3.org/2000/svg", "text");
    txt.setAttribute("x", Math.round(b.x1 * sx) + 3);
    txt.setAttribute("y", Math.max(14, Math.round(b.y1 * sy) - 4));
    txt.setAttribute("class", "saved-box-label");
    txt.textContent = b.class_name;
    D.svgSaved.appendChild(txt);
  });

  if (S.activeBbox) {
    const b = S.activeBbox;
    const rect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    rect.setAttribute("x", Math.round(b.x1 * sx));
    rect.setAttribute("y", Math.round(b.y1 * sy));
    rect.setAttribute("width", Math.round((b.x2 - b.x1) * sx));
    rect.setAttribute("height", Math.round((b.y2 - b.y1) * sy));
    rect.setAttribute("class", "manual-box-rect");
    D.svgManual.appendChild(rect);
  }
}

function updateCropPreview() {
  const ctx = D.cropCanvas.getContext("2d");
  ctx.clearRect(0, 0, D.cropCanvas.width, D.cropCanvas.height);
  if (!S.activeBbox || !S.videoLoaded) {
    D.cropPlaceholder.style.display = "flex";
    D.bboxCoords.textContent = "—";
    return;
  }
  D.cropPlaceholder.style.display = "none";
  const b = S.activeBbox;
  D.bboxCoords.textContent = `[${b.x1}, ${b.y1}, ${b.x2}, ${b.y2}] (${b.x2 - b.x1}×${b.y2 - b.y1})`;
  const bw = b.x2 - b.x1, bh = b.y2 - b.y1;
  const scale = Math.min(D.cropCanvas.width / bw, D.cropCanvas.height / bh);
  const dw = bw * scale, dh = bh * scale;
  ctx.drawImage(D.canvas, b.x1, b.y1, bw, bh, (D.cropCanvas.width - dw) / 2, (D.cropCanvas.height - dh) / 2, dw, dh);
  checkQuality(b);
}

async function checkQuality(b) {
  try {
    const q = await api("POST", "/api/quality", { frame_idx: S.frameIdx, bbox: [b.x1, b.y1, b.x2, b.y2] });
    const status = q.quality || "UNKNOWN";
    D.qStatus.textContent = status;
    D.qStatus.className = "q-badge q-" + status.toLowerCase();
    D.qBlurVal.textContent = Math.round(q.blur_score || 0);
    D.qBriVal.textContent = Math.round(q.brightness || 0);
    D.qBlurBar.style.width = Math.min(100, (q.blur_score || 0) / 3) + "%";
    D.qBriBar.style.width = Math.min(100, ((q.brightness || 0) / 255) * 100) + "%";
  } catch {}
}

async function saveCurrentBoxAs(className) {
  if (!S.activeBbox) {
    showToast("Draw a box on the frame first!", "warn");
    return;
  }
  const b = S.activeBbox;
  try {
    const res = await api("POST", "/api/label", {
      frame_idx: S.frameIdx,
      bbox: [b.x1, b.y1, b.x2, b.y2],
      class_name: className,
    });
    S.savedBoxes = res.boxes || [];
    S.activeBbox = null;
    S.classCounts = res.stats.class_counts || {};
    D.hdrImgCount.textContent = `Images: ${res.stats.total_images}`;
    D.hdrBoxCount.textContent = `Boxes: ${res.stats.total_boxes}`;
    renderClassButtons();
    renderOverlay();
    renderSavedBoxesList();
    updateCropPreview();
    showToast(res.message, "success");
  } catch (e) {
    showToast("Save failed: " + e.message, "error");
  }
}

async function refreshZones() {
  try {
    const z = await api("GET", "/api/zones");
    const dwLines = (z.doorways || []).map((d) => `${d.id}: ${d.zone_polygon && d.zone_polygon.length ? "✔ set" : "empty"}`);
    const bedLines = (z.beds || []).map((b) => `${b.bed_id}: ${(b.zones?.mattress?.polygon || []).length ? "✔ mattress" : "empty"}`);
    D.zonesSummary.innerHTML = `<b>Doorways:</b> ${dwLines.join(", ") || "none"}<br><b>Beds:</b> ${bedLines.join(", ") || "none"}`;
  } catch {}
}

function bindEvents() {
  // Video selector
  D.videoSelect.addEventListener("change", async () => {
    await switchVideo(D.videoSelect.value);
  });

  // Scrubber & step buttons
  D.scrubber.addEventListener("input", async () => {
    stopPlay();
    const idx = parseInt(D.scrubber.value, 10);
    await loadFrame(idx);
    await fetchSavedBoxes(idx);
  });
  D.btnPrev30.addEventListener("click", () => stepFrame(-30));
  D.btnPrev5.addEventListener("click", () => stepFrame(-5));
  D.btnNext5.addEventListener("click", () => stepFrame(5));
  D.btnNext30.addEventListener("click", () => stepFrame(30));
  D.btnPlay.addEventListener("click", () => (S.playing ? stopPlay() : startPlay()));

  // Undo & Clear
  D.btnUndoBox.addEventListener("click", async () => {
    const res = await api("DELETE", `/api/labels/${S.frameIdx}/last`);
    S.savedBoxes = res.boxes || [];
    await refreshStats();
    renderOverlay();
    renderSavedBoxesList();
    showToast("Removed last box", "info");
  });
  D.btnClearFrame.addEventListener("click", async () => {
    const res = await api("DELETE", `/api/labels/${S.frameIdx}`);
    S.savedBoxes = [];
    await refreshStats();
    renderOverlay();
    renderSavedBoxesList();
    showToast("Cleared frame labels", "info");
  });

  // Canvas drag-to-draw
  let dragging = false, startX = 0, startY = 0;
  D.bboxSvg.addEventListener("mousedown", (e) => {
    if (!S.videoLoaded || S.playing) return;
    const rect = D.bboxSvg.getBoundingClientRect();
    startX = e.clientX - rect.left;
    startY = e.clientY - rect.top;
    dragging = true;
  });
  window.addEventListener("mousemove", (e) => {
    if (!dragging) return;
    const rect = D.bboxSvg.getBoundingClientRect();
    const curX = Math.max(0, Math.min(e.clientX - rect.left, rect.width));
    const curY = Math.max(0, Math.min(e.clientY - rect.top, rect.height));
    D.svgDrawing.innerHTML = "";
    const r = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    r.setAttribute("x", Math.min(startX, curX));
    r.setAttribute("y", Math.min(startY, curY));
    r.setAttribute("width", Math.abs(curX - startX));
    r.setAttribute("height", Math.abs(curY - startY));
    r.setAttribute("class", "manual-box-rect");
    D.svgDrawing.appendChild(r);
  });
  window.addEventListener("mouseup", (e) => {
    if (!dragging) return;
    dragging = false;
    D.svgDrawing.innerHTML = "";
    const rect = D.bboxSvg.getBoundingClientRect();
    const endX = Math.max(0, Math.min(e.clientX - rect.left, rect.width));
    const endY = Math.max(0, Math.min(e.clientY - rect.top, rect.height));
    const { sx, sy } = getScale();
    const x1 = Math.round(Math.min(startX, endX) / sx);
    const y1 = Math.round(Math.min(startY, endY) / sy);
    const x2 = Math.round(Math.max(startX, endX) / sx);
    const y2 = Math.round(Math.max(startY, endY) / sy);
    if ((x2 - x1) >= 10 && (y2 - y1) >= 10) {
      S.activeBbox = { x1, y1, x2, y2 };
      renderOverlay();
      updateCropPreview();
    }
  });

  // Tabs
  D.tabYolo.addEventListener("click", () => {
    D.tabYolo.classList.add("active");
    D.tabZone.classList.remove("active");
    D.panelYolo.classList.remove("hidden-panel");
    D.panelZone.classList.add("hidden-panel");
  });
  D.tabZone.addEventListener("click", () => {
    D.tabZone.classList.add("active");
    D.tabYolo.classList.remove("active");
    D.panelZone.classList.remove("hidden-panel");
    D.panelYolo.classList.add("hidden-panel");
  });

  D.zoneType.addEventListener("change", () => {
    D.zoneTargetId.value = D.zoneType.value === "doorway" ? "DW_WARD_ENTRANCE" : "BED_01";
  });

  D.btnSaveZone.addEventListener("click", async () => {
    if (!S.activeBbox) {
      showToast("Draw a zone box on the frame first!", "warn");
      return;
    }
    const b = S.activeBbox;
    const res = await api("POST", "/api/zone", {
      zone_type: D.zoneType.value,
      target_id: D.zoneTargetId.value,
      label: D.zoneLabel.value,
      bbox: [b.x1, b.y1, b.x2, b.y2],
    });
    showToast(res.message, "success");
    await refreshZones();
  });

  // Export
  const doExport = async () => {
    try {
      const res = await api("POST", "/api/export");
      D.exportInfo.textContent = `${res.zip_name} (${res.n_images} imgs, ${res.n_boxes} boxes)`;
      showToast(res.message, "success", 5000);
    } catch (e) {
      showToast(e.message, "error");
    }
  };
  D.btnExport.addEventListener("click", doExport);
  D.btnExportBottom.addEventListener("click", doExport);

  // Modal Load Video Path
  D.btnLoadVideo.addEventListener("click", () => D.modalVideo.classList.remove("hidden"));
  D.btnModalCancel.addEventListener("click", () => D.modalVideo.classList.add("hidden"));
  D.btnModalLoad.addEventListener("click", async () => {
    await switchVideo(D.modalVideoPath.value);
    D.modalVideo.classList.add("hidden");
  });
}

async function switchVideo(path) {
  stopPlay();
  await api("POST", "/api/video/load", { path });
  const info = await api("GET", "/api/video/info");
  applyVideoInfo(info);
  await loadFrame(0);
  await fetchSavedBoxes(0);
  showToast(`Loaded ${info.name}`, "info");
}

async function stepFrame(delta) {
  stopPlay();
  const next = Math.max(0, Math.min(S.frameIdx + delta, S.totalFrames - 1));
  await loadFrame(next);
  await fetchSavedBoxes(next);
}

function startPlay() {
  if (!S.videoLoaded || S.playing) return;
  S.playing = true;
  D.btnPlay.textContent = "⏸";
  D.modeBadge.textContent = "PLAYING";
  D.modeBadge.className = "badge badge-playing";
  D.svgSaved.innerHTML = "";
  D.svgManual.innerHTML = "";

  const proto = location.protocol === "https:" ? "wss" : "ws";
  S.ws = new WebSocket(`${proto}://${location.host}/ws/stream`);
  S.ws.onopen = () => S.ws.send(JSON.stringify({ action: "play", frame_idx: S.frameIdx, speed: parseFloat(D.speedSelect.value) }));
  S.ws.onmessage = (ev) => {
    const data = JSON.parse(ev.data);
    if (data.event === "ended") { stopPlay(); return; }
    if (data.jpeg_b64) {
      S.frameIdx = data.frame_idx;
      const img = new Image();
      img.onload = () => {
        const ctx = D.canvas.getContext("2d");
        D.canvas.width = img.naturalWidth;
        D.canvas.height = img.naturalHeight;
        ctx.drawImage(img, 0, 0);
        updateScrubber();
      };
      img.src = "data:image/jpeg;base64," + data.jpeg_b64;
    }
  };
}

function stopPlay() {
  if (!S.playing) return;
  S.playing = false;
  D.btnPlay.textContent = "▶";
  D.modeBadge.textContent = "PAUSED";
  D.modeBadge.className = "badge badge-paused";
  if (S.ws) { try { S.ws.close(); } catch {} S.ws = null; }
  fetchSavedBoxes(S.frameIdx);
}
