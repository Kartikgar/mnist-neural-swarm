/**
 * MNIST · Clean 3D Neural Network Controller
 * Connects the corner draw/MNIST pad, live τ connectivity bar & cluster stat card,
 * and the full-viewport Three.js 3D neural network chunk.
 */

import {
  ObservatoryStore,
  forwardMLP,
  getCorrSlot,
  analyzeThresholdGraph,
  centerMNISTImage,
  parseUploadedImageToMNIST,
} from "./engine.js";
import { NeuralChunk3D } from "./scene3d.js";

const MODEL_ID = "d4_w256_s1";
const store = new ObservatoryStore("./data");

const state = {
  epoch: 20,
  bundle: null,
  corrBuffers: [null, null, null, null], // raw ArrayBuffers for L1..L4
  layerGraphs: [null, null, null, null], // analyzeThresholdGraph results
  pixels255: new Uint8Array(784),
  forwardRes: null,
  groundTruth: null,
  sourceLabel: "",
  showBonds: true,
  tau: 0.50,
  connMode: "digit", // "digit" (per predicted digit) | "residual" (global class-residual)
  isDrawing: false,
  lastPt: null,
  digitCursor: new Int32Array(10),
  epochLoadSeq: 0,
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
  predDigit: $("pred-digit"),
  predPct: $("pred-pct"),
  predMeta: $("pred-meta"),
  probBars: $("prob-bars"),
  hoverTag: $("hover-tag"),
};

let chunk3D;

async function init() {
  try {
    els.loaderText.textContent = "Loading MNIST weights & samples…";
    await store.init();

    chunk3D = new NeuralChunk3D(els.viewport, {
      onHoverNeuron: handleHover3D,
      onSelectNeuron: () => els.sceneHint.classList.add("faded"),
    });

    buildDigitButtons();
    buildProbSpectrum();
    bindEvents();

    await loadEpoch(20);

    // Load a crisp real MNIST Digit 8 immediately so the 3D chunk and L4 cluster stat (71.9%) light up on arrival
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
  els.modelSubtitle.textContent = `4-Layer MLP · 28×28 → 256×4 → 10 · ${epoch === 0 ? "Untrained Init" : `Ep ${epoch}`} (${acc})`;

  // Load L4 (primary last hidden layer) immediately so stats are instant, then fill L1..L3 in background
  const layers = bundle.analysis.layers;
  const l4Buf = await store.loadLayerCorr(layers[3].corr_file);
  if (seq !== state.epochLoadSeq) return;
  state.corrBuffers = [null, null, null, l4Buf];

  chunk3D.setModelBundle(bundle.model, bundle.analysis, [null, null, null, null]);
  runForward();

  // Fetch L1..L3 correlation matrices asynchronously for full 4-layer cluster stats & 3D bonds
  Promise.all([
    store.loadLayerCorr(layers[0].corr_file),
    store.loadLayerCorr(layers[1].corr_file),
    store.loadLayerCorr(layers[2].corr_file),
  ]).then(([b0, b1, b2]) => {
    if (seq !== state.epochLoadSeq) return;
    state.corrBuffers = [b0, b1, b2, l4Buf];
    recomputeConnectivity();
  });
}

function runForward() {
  if (!state.bundle) return;
  state.forwardRes = forwardMLP(state.bundle.model, state.pixels255);
  chunk3D.updateActivations(state.pixels255, state.forwardRes);
  updatePredictionUI();
  recomputeConnectivity();
}

function recomputeConnectivity() {
  if (!state.bundle || !state.forwardRes) return;
  const layers = state.bundle.analysis.layers;
  const pred = state.forwardRes.pred;
  const isDigit = state.connMode === "digit";
  const slot = isDigit ? 2 + pred : 0; // slot 2..11 = per-digit, slot 0 = class-residual

  const slices = [null, null, null, null];
  const graphs = [null, null, null, null];

  for (let l = 0; l < 4; l++) {
    const buf = state.corrBuffers[l];
    if (!buf) continue;
    const lay = layers[l];
    const slice = getCorrSlot(buf, slot, lay.corr_pairs);
    const activeMask = isDigit ? lay.active_digits[pred] : lay.active_residual;
    // Exact strict threshold graph r > tau matching audited study metrics
    const g = analyzeThresholdGraph(slice, lay.width, activeMask, state.tau, null, 280);
    slices[l] = slice;
    graphs[l] = g;
  }

  state.layerGraphs = graphs;
  chunk3D.setConnectivityState(state.tau, slices, graphs);
  updateConnectivityUI();
}

function updateConnectivityUI() {
  const pred = state.forwardRes ? state.forwardRes.pred : 0;
  els.btnConnMode.textContent = state.connMode === "digit" ? `Digit ${pred}` : "Class-Resid";

  const g4 = state.layerGraphs[3];
  if (g4) {
    const pct = g4.fMaxWidth * 100;
    els.clusterPct.textContent = `${pct.toFixed(1)}%`;
    els.clusterCount.textContent = `${g4.giantSize} / 256 neurons`;
    els.clusterBar.style.width = `${Math.min(100, pct).toFixed(1)}%`;
  } else {
    els.clusterPct.textContent = "—";
    els.clusterCount.textContent = "loading…";
    els.clusterBar.style.width = "0%";
  }

  // Mini 4-layer cluster percentage row (L1 .. L4)
  let html = "";
  for (let l = 0; l < 4; l++) {
    const g = state.layerGraphs[l];
    const val = g ? `${Math.round(g.fMaxWidth * 100)}%` : "…";
    html += `<div class="lcm-cell${l === 3 ? " primary" : ""}"><span class="lcm-l">L${l + 1}</span><span class="lcm-v">${val}</span></div>`;
  }
  els.layerClusterMini.innerHTML = html;
}

function updatePredictionUI() {
  const res = state.forwardRes;
  els.predDigit.textContent = String(res.pred);
  els.predPct.textContent = `${(res.confidence * 100).toFixed(1)}%`;

  if (state.groundTruth !== null) {
    const ok = res.pred === state.groundTruth;
    els.predMeta.textContent = `${state.sourceLabel} · ${ok ? "Match ✓" : `True ${state.groundTruth}`}`;
  } else {
    els.predMeta.textContent = state.sourceLabel || "Hand-drawn";
  }

  const cols = els.probBars.children;
  for (let d = 0; d < 10; d++) {
    const col = cols[d];
    const bar = col.firstElementChild.firstElementChild;
    const pct = Math.max(2, res.probs[d] * 100);
    bar.style.height = `${pct.toFixed(1)}%`;
    col.classList.toggle("top", d === res.pred);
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

function buildProbSpectrum() {
  els.probBars.innerHTML = "";
  for (let d = 0; d < 10; d++) {
    const col = document.createElement("div");
    col.className = "ps-col";
    col.innerHTML = `<div class="ps-track"><div class="ps-bar" style="height:2%"></div></div><span class="ps-lbl">${d}</span>`;
    els.probBars.appendChild(col);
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
    const pref = state.bundle.analysis.layers[hit.layer].preferred_digit[hit.index];
    const g = state.layerGraphs[hit.layer];
    const inGC = g && g.compRank[hit.index] === 0;
    els.hoverTag.innerHTML = `<strong>L${hit.layer + 1} · #${hit.index}</strong><span class="ht-sub">act ${act.toFixed(2)}${pref >= 0 ? ` · prefers ${pref}` : ""}${inGC ? " · Giant" : ""}</span>`;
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
