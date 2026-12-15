/**
 * MNIST · Clean 3D Neural Network Controller
 * Connects the corner draw/MNIST pad, whole-network (N = 1,024) live τ connectivity
 * bar & cluster stat card, and the full-viewport Three.js 3D neural network chunk.
 */

import {
  ObservatoryStore,
  forwardMLP,
  analyzeWholeNetworkGraph,
  centerMNISTImage,
  parseUploadedImageToMNIST,
} from "./engine.js?v=3";
import { NeuralChunk3D } from "./scene3d.js?v=3";

const MODEL_ID = "d4_w256_s1";
const store = new ObservatoryStore("./data");

const state = {
  epoch: 20,
  bundle: null,
  wholeMeta: null,
  wholeGraph: null,
  activeCorrKey: null,
  pixels255: new Uint8Array(784),
  forwardRes: null,
  groundTruth: null,
  sourceLabel: "",
  showBonds: true,
  tau: 0.50,
  connMode: "residual", // "residual" (All Digits 2k val set, matches paper Table 1) | "digit" (per predicted digit)
  isDrawing: false,
  lastPt: null,
  digitCursor: new Int32Array(10),
  epochLoadSeq: 0,
  corrLoadSeq: 0,
};

const $ = (id) => document.getElementById(id);
const els = {
  viewport: $("viewport"),
  loader: $("loader"),
  loaderText: $("loader-text"),
  modelSubtitle: $("model-subtitle"),
  epochPills: $("epoch-pills"),
  btnBonds: $("btn-bonds"),
  btnResetCam: $("btn-reset-cam"),

  btnConnMode: $("btn-conn-mode"),
  clusterPct: $("cluster-pct"),
  clusterCount: $("cluster-count"),
  clusterBar: $("cluster-bar"),
  tauSlider: $("tau-slider"),
  tauVal: $("tau-val"),
  layerClusterMini: $("layer-cluster-mini"),

  padDropzone: $("pad-dropzone"),
  drawCanvas: $("draw-canvas"),
  padHint: $("pad-hint"),
  btnClear: $("btn-clear"),
  btnRandom: $("btn-random"),
  uploadInput: $("upload-input"),
  digitRow: $("digit-row"),
  sceneHint: $("scene-hint"),
  hoverTag: $("hover-tag"),
};

let chunk3D;

async function init() {
  try {
    els.loaderText.textContent = "Loading MNIST network & whole-layer bonds…";
    await Promise.all([
      store.init(),
      store.loadWholeMeta(MODEL_ID).then((m) => {
        state.wholeMeta = m;
      }),
    ]);

    chunk3D = new NeuralChunk3D(els.viewport, {
      onHoverNeuron: handleHover3D,
      onSelectNeuron: () => els.sceneHint.classList.add("faded"),
    });

    buildDigitButtons();
    bindEvents();

    await loadEpoch(20);

    // Load a crisp real MNIST Digit 8 immediately so the 3D chunk lights up on arrival
    loadDigitSample(8, 2);

    els.loader.classList.add("done");
    setTimeout(() => els.loader.classList.add("hidden"), 380);
  } catch (err) {
    console.error(err);
    els.loaderText.textContent = `Failed to load: ${err.message}`;
  }
}

async function loadEpoch(epoch) {
  const seq = ++state.epochLoadSeq;
  state.epoch = epoch;
  els.epochPills.querySelectorAll(".pill").forEach((b) => {
    b.classList.toggle("active", Number(b.dataset.epoch) === epoch);
  });

  const bundle = await store.loadModelEpoch(MODEL_ID, epoch);
  if (seq !== state.epochLoadSeq) return;
  state.bundle = bundle;

  const info = bundle.spec.epoch_info[String(epoch)];
  const acc =
    info.test_accuracy != null
      ? `${(info.test_accuracy * 100).toFixed(1)}% test acc`
      : info.val_accuracy != null
      ? `${(info.val_accuracy * 100).toFixed(1)}% val acc`
      : `Epoch ${epoch}`;
  els.modelSubtitle.textContent = `4-Layer MLP · 1,024 hidden neurons · ${epoch === 0 ? "Untrained Init" : `Ep ${epoch}`} (${acc})`;

  chunk3D.setModelBundle(bundle.model, bundle.analysis);
  runForward();
}

function runForward() {
  if (!state.bundle) return;
  state.forwardRes = forwardMLP(state.bundle.model, state.pixels255);
  chunk3D.updateActivations(state.pixels255, state.forwardRes);
  recomputeConnectivity();
}

function getActiveSlotInfo() {
  if (!state.wholeMeta) return null;
  const epEntry = state.wholeMeta.epochs[String(state.epoch)];
  if (!epEntry) return null;
  const pred = state.forwardRes ? state.forwardRes.pred : 8;
  const slotKey = state.connMode === "digit" ? `d${pred}` : "residual";
  const slotInfo = epEntry.slots[slotKey];
  if (!slotInfo) return null;
  return { slotKey, file: slotInfo.file };
}

function applyWholeCorrBuffer(u8Upper) {
  const quantScale = state.wholeMeta ? state.wholeMeta.quant_scale : 200;
  const g = analyzeWholeNetworkGraph(u8Upper, state.tau, quantScale, 1024);
  state.wholeGraph = g;
  chunk3D.setWholeGraph(state.tau, g);
  updateConnectivityUI();
}

function recomputeConnectivity() {
  if (!state.bundle || !state.forwardRes || !state.wholeMeta) return;
  const info = getActiveSlotInfo();
  if (!info) return;

  const pred = state.forwardRes.pred;
  els.btnConnMode.textContent = state.connMode === "digit" ? `Digit ${pred}` : "All Digits";

  if (store.wholeCorrCache.has(info.file)) {
    state.activeCorrKey = info.file;
    applyWholeCorrBuffer(store.wholeCorrCache.get(info.file));
    return;
  }

  // Lazy-fetch the 512 KB whole-network binary file for this (epoch, slot)
  const seq = ++state.corrLoadSeq;
  els.clusterCount.textContent = "loading bonds…";
  store
    .loadWholeCorr(info.file)
    .then((u8) => {
      if (seq !== state.corrLoadSeq) return;
      const latest = getActiveSlotInfo();
      if (!latest || latest.file !== info.file) return;
      state.activeCorrKey = info.file;
      applyWholeCorrBuffer(u8);
    })
    .catch((err) => {
      console.error(err);
      els.clusterCount.textContent = "load error";
    });
}

function updateConnectivityUI() {
  const pred = state.forwardRes ? state.forwardRes.pred : 8;
  els.btnConnMode.textContent = state.connMode === "digit" ? `Digit ${pred}` : "All Digits";

  const g = state.wholeGraph;
  if (g) {
    const allPct = g.allFrac * 100;
    const adjPct = g.adjFrac * 100;
    const witPct = g.withinFrac * 100;
    els.clusterPct.textContent = `${allPct.toFixed(1)}%`;
    els.clusterCount.textContent = `${g.allGiantSize} / 1,024 neurons`;
    els.clusterBar.style.width = `${Math.min(100, allPct).toFixed(1)}%`;

    els.layerClusterMini.innerHTML =
      `<div class="lcm-cell"><span class="lcm-l">Within</span><span class="lcm-v">${witPct.toFixed(1)}%</span></div>` +
      `<div class="lcm-cell"><span class="lcm-l">Adjacent</span><span class="lcm-v">${adjPct.toFixed(1)}%</span></div>` +
      `<div class="lcm-cell primary"><span class="lcm-l">All Pairs</span><span class="lcm-v">${allPct.toFixed(1)}%</span></div>`;
  } else {
    els.clusterPct.textContent = "—";
    els.clusterCount.textContent = "loading…";
    els.clusterBar.style.width = "0%";
    els.layerClusterMini.innerHTML =
      `<div class="lcm-cell"><span class="lcm-l">Within</span><span class="lcm-v">…</span></div>` +
      `<div class="lcm-cell"><span class="lcm-l">Adjacent</span><span class="lcm-v">…</span></div>` +
      `<div class="lcm-cell primary"><span class="lcm-l">All Pairs</span><span class="lcm-v">…</span></div>`;
  }
}

function renderPixelsToPad(pixels255) {
  const off = document.createElement("canvas");
  off.width = 28;
  off.height = 28;
  const octx = off.getContext("2d");
  const img = octx.createImageData(28, 28);
  for (let i = 0; i < 784; i++) {
    const v = pixels255[i];
    img.data[i * 4] = v;
    img.data[i * 4 + 1] = v;
    img.data[i * 4 + 2] = Math.min(255, Math.round(v * 1.05));
    img.data[i * 4 + 3] = 255;
  }
  octx.putImageData(img, 0, 0);

  const ctx = els.drawCanvas.getContext("2d");
  ctx.imageSmoothingEnabled = false;
  ctx.clearRect(0, 0, els.drawCanvas.width, els.drawCanvas.height);
  ctx.drawImage(off, 0, 0, els.drawCanvas.width, els.drawCanvas.height);
  els.padHint.classList.add("hidden");
}

function extractPadToMNIST() {
  const off = document.createElement("canvas");
  off.width = 28;
  off.height = 28;
  const octx = off.getContext("2d");
  octx.imageSmoothingEnabled = true;
  octx.imageSmoothingQuality = "high";
  octx.drawImage(els.drawCanvas, 0, 0, 28, 28);
  const rgba = octx.getImageData(0, 0, 28, 28).data;
  const raw = new Uint8Array(784);
  for (let i = 0; i < 784; i++) raw[i] = rgba[i * 4];
  return centerMNISTImage(raw);
}

function clearPad() {
  const ctx = els.drawCanvas.getContext("2d");
  ctx.fillStyle = "#000000";
  ctx.fillRect(0, 0, els.drawCanvas.width, els.drawCanvas.height);
  els.padHint.classList.remove("hidden");
  state.pixels255 = new Uint8Array(784);
  state.groundTruth = null;
  state.sourceLabel = "Blank canvas";
  syncDigitHighlight(-1);
  runForward();
}

function loadDigitSample(digit, offset = null) {
  const matches = store.galleryMeta.items.filter((it) => it.label === digit);
  if (!matches.length) return;
  const pos = offset !== null ? offset % matches.length : state.digitCursor[digit]++ % matches.length;
  const item = matches[pos];
  state.pixels255 = new Uint8Array(store.getGalleryImage(item.index));
  state.groundTruth = item.label;
  state.sourceLabel = `MNIST #${item.test_id}`;
  renderPixelsToPad(state.pixels255);
  syncDigitHighlight(digit);
  runForward();
}

function loadRandomSample() {
  const idx = Math.floor(Math.random() * store.galleryMeta.count);
  const item = store.galleryMeta.items[idx];
  state.pixels255 = new Uint8Array(store.getGalleryImage(idx));
  state.groundTruth = item.label;
  state.sourceLabel = `MNIST #${item.test_id}`;
  renderPixelsToPad(state.pixels255);
  syncDigitHighlight(item.label);
  runForward();
}

function syncDigitHighlight(activeDigit) {
  els.digitRow.querySelectorAll(".d-btn").forEach((b) => {
    b.classList.toggle("active", Number(b.dataset.digit) === activeDigit);
  });
}

function buildDigitButtons() {
  els.digitRow.innerHTML = "";
  for (let d = 0; d < 10; d++) {
    const b = document.createElement("button");
    b.className = "d-btn";
    b.dataset.digit = String(d);
    b.textContent = String(d);
    b.addEventListener("click", () => loadDigitSample(d));
    els.digitRow.appendChild(b);
  }
}

function handleHover3D(hit, cx, cy) {
  if (!hit || !state.forwardRes || !state.bundle) {
    els.hoverTag.classList.add("hidden");
    return;
  }
  els.sceneHint.classList.add("faded");

  if (hit.layer === "out") {
    const p = state.forwardRes.probs[hit.index] * 100;
    const logit = state.forwardRes.logits[hit.index];
    els.hoverTag.innerHTML = `<strong>Digit ${hit.index}</strong><span class="ht-sub">${p.toFixed(1)}% · logit ${logit.toFixed(2)}</span>`;
  } else {
    const act = state.forwardRes.activations[hit.layer][hit.index];
    const g = state.wholeGraph;
    const gId = (hit.layer << 8) + hit.index;
    const degAll = g ? g.degAll[gId] : 0;
    const degCross = g ? g.degCross[gId] : 0;
    const inGC = g && g.inGiantAll[gId] === 1;
    els.hoverTag.innerHTML = `<strong>L${hit.layer + 1} · #${hit.index}</strong><span class="ht-sub">act ${act.toFixed(2)} · ${degAll} bonds (${degCross} cross-layer)${inGC ? " · Giant" : ""}</span>`;
  }

  els.hoverTag.classList.remove("hidden");
  const pad = 16;
  const w = els.hoverTag.offsetWidth || 180;
  const left = cx + pad + w > window.innerWidth - 10 ? cx - w - pad : cx + pad;
  const top = Math.max(12, Math.min(window.innerHeight - 40, cy - 12));
  els.hoverTag.style.left = `${left}px`;
  els.hoverTag.style.top = `${top}px`;
}

function handleUploadedImage(file) {
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => {
    const img = new Image();
    img.onload = () => {
      state.pixels255 = parseUploadedImageToMNIST(img, true);
      state.groundTruth = null;
      state.sourceLabel = file.name.slice(0, 14);
      renderPixelsToPad(state.pixels255);
      syncDigitHighlight(-1);
      runForward();
    };
    img.src = reader.result;
  };
  reader.readAsDataURL(file);
}

function bindEvents() {
  // Epoch pills
  els.epochPills.querySelectorAll(".pill").forEach((btn) => {
    btn.addEventListener("click", () => loadEpoch(Number(btn.dataset.epoch)));
  });

  // Swarm correlation bonds toggle
  els.btnBonds.addEventListener("click", () => {
    state.showBonds = !state.showBonds;
    els.btnBonds.classList.toggle("active", state.showBonds);
    chunk3D.setShowBonds(state.showBonds);
  });

  // Reset camera
  els.btnResetCam.addEventListener("click", () => chunk3D.resetCamera());

  // Tau threshold slider (live connectivity metric + 3D bonds!)
  els.tauSlider.addEventListener("input", () => {
    state.tau = Number(els.tauSlider.value);
    els.tauVal.textContent = state.tau.toFixed(2);
    recomputeConnectivity();
  });

  // Toggle between current predicted Digit graph and global Class-Residual graph
  els.btnConnMode.addEventListener("click", () => {
    state.connMode = state.connMode === "digit" ? "residual" : "digit";
    recomputeConnectivity();
  });

  // Smooth drawing pad
  const getPt = (e) => {
    const r = els.drawCanvas.getBoundingClientRect();
    return {
      x: ((e.clientX - r.left) / r.width) * els.drawCanvas.width,
      y: ((e.clientY - r.top) / r.height) * els.drawCanvas.height,
    };
  };

  const stroke = (p0, p1) => {
    const ctx = els.drawCanvas.getContext("2d");
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.lineWidth = 17;
    ctx.strokeStyle = "#FFFFFF";
    ctx.beginPath();
    ctx.moveTo(p0.x, p0.y);
    ctx.lineTo(p1.x, p1.y);
    ctx.stroke();

    els.padHint.classList.add("hidden");
    state.pixels255 = extractPadToMNIST();
    state.groundTruth = null;
    state.sourceLabel = "Hand-drawn";
    syncDigitHighlight(-1);
    runForward();
  };

  els.drawCanvas.addEventListener("pointerdown", (e) => {
    if (state.groundTruth !== null) {
      const ctx = els.drawCanvas.getContext("2d");
      ctx.fillStyle = "#000000";
      ctx.fillRect(0, 0, els.drawCanvas.width, els.drawCanvas.height);
    }
    state.isDrawing = true;
    els.drawCanvas.setPointerCapture(e.pointerId);
    const p = getPt(e);
    state.lastPt = p;
    stroke(p, { x: p.x + 0.1, y: p.y + 0.1 });
  });
  els.drawCanvas.addEventListener("pointermove", (e) => {
    if (!state.isDrawing) return;
    const p = getPt(e);
    stroke(state.lastPt, p);
    state.lastPt = p;
  });
  const endDraw = (e) => {
    state.isDrawing = false;
    state.lastPt = null;
    if (els.drawCanvas.hasPointerCapture(e.pointerId)) els.drawCanvas.releasePointerCapture(e.pointerId);
  };
  els.drawCanvas.addEventListener("pointerup", endDraw);
  els.drawCanvas.addEventListener("pointercancel", endDraw);

  els.btnClear.addEventListener("click", clearPad);
  els.btnRandom.addEventListener("click", loadRandomSample);
  els.uploadInput.addEventListener("change", () => handleUploadedImage(els.uploadInput.files[0]));

  els.padDropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    els.padDropzone.classList.add("dragover");
  });
  els.padDropzone.addEventListener("dragleave", () => els.padDropzone.classList.remove("dragover"));
  els.padDropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    els.padDropzone.classList.remove("dragover");
    handleUploadedImage(e.dataTransfer.files[0]);
  });

  els.viewport.addEventListener("pointerdown", () => els.sceneHint.classList.add("faded"), { once: true });
}

init();
