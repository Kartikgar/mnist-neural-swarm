/**
 * Neural Swarm · Interactive MNIST Pattern Observatory
 * Main application controller wiring input studio, real-time MLP inference,
 * live backpropagation, constellation/flow/analysis renderers, and ablation lab.
 */

import {
  ObservatoryStore,
  forwardMLP,
  computeInputGradient,
  getCorrSlot,
  analyzeThresholdGraph,
  getTopNeighbors,
  computeDigitProfileSimilarities,
  compareActivations,
  centerMNISTImage,
  transformMNISTImage,
  morphMNISTImages,
  parseUploadedImageToMNIST,
} from "./engine.js";

import {
  DIGIT_COLORS,
  renderPixelMap,
  ConstellationRenderer,
  NetworkFlowRenderer,
  CorrelationMatrixRenderer,
  PercolationChartRenderer,
  SelectivityBarcodeRenderer,
} from "./visualizers.js";

const store = new ObservatoryStore("./data");

const state = {
  modelId: "d4_w256_s1",
  epoch: 20,
  layerIndex: 3,

  bundle: null,         // { spec, analysis, model }
  corrBuffer: null,     // ArrayBuffer for active layer

  // Input state
  inputTab: "draw",     // "draw" | "mnist" | "upload" | "morph"
  inputSource: "mnist", // "draw" | "mnist" | "upload" | "morph"
  galleryIndex: -1,
  groundTruth: null,    // 0..9 or null
  basePixels255: new Uint8Array(784),
  effectivePixels255: new Uint8Array(784),
  autoCenter: true,

  // Drawing brush state
  drawTool: "pen",      // "pen" | "eraser"
  brushSize: 17,
  isDrawing: false,
  lastDrawPt: null,

  // Gallery filters
  digitFilter: -1,      // -1 = all, 0..9
  tagFilter: "all",     // "all" | "typical" | "varied" | "tricky"

  // Compare / Morph state
  morphA: new Uint8Array(784),
  morphB: new Uint8Array(784),
  morphALabel: "Digit 0",
  morphBLabel: "Digit 8",
  morphAlpha: 0,
  morphPlaying: false,
  morphRaf: null,

  // Perturbations
  perturb: { shiftX: 0, shiftY: 0, rotateDeg: 0, noise: 0 },

  // Inference & Graph state
  forwardRes: null,
  intactRes: null,
  forwardA: null,
  forwardB: null,
  saliencyDigit: -1,    // -1 = auto (predicted digit)
  currentGraph: null,

  // Center Stage view state
  activeView: "constellation", // "constellation" | "flow" | "analysis"
  graphMode: "active",         // "active" | "digit" | "residual" | "diff"
  pinnedDigit: -1,             // -1 = auto (predicted)
  threshold: 0.50,
  showEdges: true,
  showDigitRings: false,
  flowOrder: "seriation",      // "seriation" | "selectivity"
  corrSlotMode: "residual",    // "residual" | "pooled" | "digit"

  // Selection & Ablation
  selectedNeuron: -1,
  rfMode: "grad",              // "grad" | "ixg" | "overlay"
  ablatedByLayer: [],          // Array<Set<number>>

  // Epoch animation
  epochPlaying: false,
  epochTimer: null,
};

// DOM elements
const $ = (id) => document.getElementById(id);

const els = {
  loadingOverlay: $("loading-overlay"),
  loadingStatus: $("loading-status"),
  modelSelect: $("model-select"),
  epochPills: $("epoch-pills"),
  layerPills: $("layer-pills"),
  btnPlayEpochs: $("btn-play-epochs"),
  btnGuide: $("btn-guide"),
  guideModal: $("guide-modal"),
  btnCloseGuide: $("btn-close-guide"),

  inputSourceTag: $("input-source-tag"),
  drawCanvas: $("draw-canvas"),
  drawHint: $("draw-hint"),
  preview28: $("preview-28"),
  previewSaliency: $("preview-saliency"),
  saliencyLabel: $("saliency-label"),
  drawTools: $("draw-tools"),
  btnPen: $("btn-pen"),
  btnEraser: $("btn-eraser"),
  btnClear: $("btn-clear"),
  btnRandomMnist: $("btn-random-mnist"),
  brushSize: $("brush-size"),
  chkAutoCenter: $("chk-autocenter"),
  quickDigitBtns: $("quick-digit-btns"),

  tabMnist: $("tab-mnist"),
  tabUpload: $("tab-upload"),
  tabMorph: $("tab-morph"),
  digitFilterPills: $("digit-filter-pills"),
  galleryGrid: $("mnist-gallery-grid"),

  uploadDropzone: $("upload-dropzone"),
  uploadInput: $("upload-input"),
  btnInvertInput: $("btn-invert-input"),
  btnCenterNow: $("btn-center-now"),

  morphCanvasA: $("morph-canvas-a"),
  morphCanvasB: $("morph-canvas-b"),
  morphALbl: $("morph-a-lbl"),
  morphBLbl: $("morph-b-lbl"),
  btnSetACurrent: $("btn-set-a-current"),
  btnSetBCurrent: $("btn-set-b-current"),
  btnRandA: $("btn-rand-a"),
  btnRandB: $("btn-rand-b"),
  btnSwapAB: $("btn-swap-ab"),
  morphSlider: $("morph-slider"),
  morphAlphaVal: $("morph-alpha-val"),
  btnPlayMorph: $("btn-play-morph"),
  cmpCosine: $("cmp-cosine"),
  cmpJaccard: $("cmp-jaccard"),
  cmpOverlap: $("cmp-overlap"),

  perturbBadge: $("perturb-badge"),
  pShiftX: $("p-shift-x"),
  pShiftY: $("p-shift-y"),
  pRotate: $("p-rotate"),
  pNoise: $("p-noise"),
  valShiftX: $("val-shift-x"),
  valShiftY: $("val-shift-y"),
  valRotate: $("val-rotate"),
  valNoise: $("val-noise"),
  btnResetPerturb: $("btn-reset-perturb"),

  predDigitBadge: $("pred-digit-badge"),
  predDigitText: $("pred-digit-text"),
  predGtBadge: $("pred-gt-badge"),
  predConf: $("pred-conf"),
  predEntropy: $("pred-entropy"),
  ablationDeltaBanner: $("ablation-delta-banner"),
  probBars: $("prob-bars"),

  modelAccuracyPill: $("model-accuracy-pill"),
  pinDigitSelect: $("pin-digit-select"),
  tauSlider: $("tau-slider"),
  tauVal: $("tau-val"),
  chkEdges: $("chk-edges"),
  chkDigitRings: $("chk-digit-rings"),
  btnResetZoom: $("btn-reset-zoom"),

  constellationCanvas: $("constellation-canvas"),
  constellationTitle: $("constellation-title"),
  constellationSubtitle: $("constellation-subtitle"),
  constellationStats: $("constellation-stats"),
  constellationLegend: $("constellation-legend"),

  flowCanvas: $("flow-canvas"),
  layerTelemetryStrip: $("layer-telemetry-strip"),

  corrMatrixCanvas: $("corr-matrix-canvas"),
  percolationCanvas: $("percolation-canvas"),
  percTauBadge: $("perc-tau-badge"),
  selectivityCanvas: $("selectivity-canvas"),

  btnDeselectNeuron: $("btn-deselect-neuron"),
  neuronDetailCard: $("neuron-detail-card"),
  layerOverviewCard: $("layer-overview-card"),
  ndTitle: $("nd-title"),
  ndTags: $("nd-tags"),
  ndActVal: $("nd-act-val"),
  rfTitle: $("rf-title"),
  rfCaption: $("rf-caption"),
  neuronRfCanvas: $("neuron-rf-canvas"),
  btnToggleSilenceSelected: $("btn-toggle-silence-selected"),
  ndDigitBars: $("nd-digit-bars"),
  ndPeers: $("nd-peers"),
  topFiringLayer: $("top-firing-layer"),
  topFiringList: $("top-firing-list"),
  digitSimBars: $("digit-sim-bars"),
  gcOverlapNote: $("gc-overlap-note"),

  ablationCountPill: $("ablation-count-pill"),
  btnAblateTop: $("btn-ablate-top"),
  btnAblateGc: $("btn-ablate-gc"),
  btnAblateRand: $("btn-ablate-rand"),
  btnAblateReset: $("btn-ablate-reset"),

  tooltip: $("canvas-tooltip"),
};

// Renderers
let constellationRenderer;
let flowRenderer;
let corrMatrixRenderer;
let percolationRenderer;
let selectivityRenderer;

// =============================================================================
// INITIALIZATION
// =============================================================================

async function bootstrap() {
  try {
    els.loadingStatus.textContent = "Loading manifest & 200 real MNIST test digits…";
    await store.init();

    populateModelSelector();
    buildQuickDigitBar();
    buildDigitFilters();
    renderGalleryGrid();
    initVisualizers();
    bindUIEvents();

    // Load default hero model (d4_w256_s1, Epoch 20)
    els.loadingStatus.textContent = "Loading d4×w256 trained weights & correlation web…";
    await selectModelEpoch("d4_w256_s1", 20, 3);

    // Initialize Compare/Morph pair (Digit 0 vs Digit 8 — the classic bimodal vs global web contrast!)
    setMorphPairByDigits(0, 8);

    // Start with a crisp real MNIST Digit 8 loaded on the canvas so visitors see live patterns instantly
    const initDigit8 = findGalleryIndexByDigit(8, 2);
    loadGalleryDigit(initDigit8);

    els.loadingOverlay.classList.add("fade-out");
    setTimeout(() => els.loadingOverlay.classList.add("hidden"), 300);
  } catch (err) {
    console.error(err);
    els.loadingStatus.textContent = `Error: ${err.message}. Serve web/ over HTTP (e.g. python3 -m http.server).`;
  }
}

function initVisualizers() {
  constellationRenderer = new ConstellationRenderer(els.constellationCanvas, {
    onHover: (idx, cx, cy) => {
      if (idx < 0 || !state.bundle || !state.forwardRes) {
        hideTooltip();
        return;
      }
      const layer = state.bundle.analysis.layers[state.layerIndex];
      const act = state.forwardRes.activations[state.layerIndex][idx];
      const pref = layer.preferred_digit[idx];
      const gcN = layer.giant_participation[idx];
      const deg = state.currentGraph ? state.currentGraph.degree[idx] : 0;
      const rank = state.currentGraph ? state.currentGraph.compRank[idx] : -2;
      const compName =
        rank === 0 ? "Giant Component" : rank === 1 ? "2nd Component" : rank >= 2 ? `Cluster #${rank + 1}` : rank === -1 ? "Singleton" : "Dormant/Const";
      showTooltip(
        cx,
        cy,
        `<strong>L${state.layerIndex + 1} · Neuron #${idx}</strong> · Act <strong>${act.toFixed(2)}</strong>`,
        `${compName} · Deg ${deg} · Pref ${pref >= 0 ? `Digit ${pref}` : "Dead"} · GC ${gcN}/10`
      );
    },
    onSelect: (idx) => {
      state.selectedNeuron = idx === state.selectedNeuron ? -1 : idx;
      updateInspector();
      renderActiveStage();
    },
  });

  flowRenderer = new NetworkFlowRenderer(els.flowCanvas, {
    onHoverNeuron: (hit, cx, cy) => {
      if (!hit || !state.bundle || !state.forwardRes) {
        hideTooltip();
        return;
      }
      const layer = state.bundle.analysis.layers[hit.layerIndex];
      const act = state.forwardRes.activations[hit.layerIndex][hit.neuronIndex];
      const pref = layer.preferred_digit[hit.neuronIndex];
      showTooltip(
        cx,
        cy,
        `<strong>L${hit.layerIndex + 1} · Neuron #${hit.neuronIndex}</strong> · Act <strong>${act.toFixed(2)}</strong>`,
        `Preferred: ${pref >= 0 ? `Digit ${pref}` : "Dead"} · Click to inspect ∂a/∂x`
      );
    },
    onSelectNeuron: async (layerIdx, neuronIdx) => {
      if (layerIdx !== state.layerIndex) {
        await selectLayer(layerIdx);
      }
      state.selectedNeuron = neuronIdx;
      updateInspector();
      renderActiveStage();
    },
  });

  corrMatrixRenderer = new CorrelationMatrixRenderer(els.corrMatrixCanvas, {
    onHover: (info, cx, cy) => {
      if (!info) {
        hideTooltip();
        return;
      }
      showTooltip(
        cx,
        cy,
        `<strong>Neuron #${info.u} ↔ #${info.v}</strong>`,
        `Pearson r = <strong>${info.r >= 0 ? "+" : ""}${info.r.toFixed(3)}</strong> (click to inspect #${info.u})`
      );
    },
    onSelect: (nIdx) => {
      state.selectedNeuron = nIdx;
      updateInspector();
      renderActiveStage();
    },
  });

  percolationRenderer = new PercolationChartRenderer(els.percolationCanvas, {
    onChangeTau: (tau) => {
      state.threshold = tau;
      els.tauSlider.value = tau.toFixed(2);
      els.tauVal.textContent = tau.toFixed(2);
      recomputeGraphAndRender();
      updateInspector();
    },
  });

  selectivityRenderer = new SelectivityBarcodeRenderer(els.selectivityCanvas, {
    onHover: (nIdx, cx, cy) => {
      if (nIdx < 0 || !state.bundle || !state.forwardRes) {
        hideTooltip();
        return;
      }
      const layer = state.bundle.analysis.layers[state.layerIndex];
      const act = state.forwardRes.activations[state.layerIndex][nIdx];
      const pref = layer.preferred_digit[nIdx];
      const gc = layer.giant_participation[nIdx];
      showTooltip(
        cx,
        cy,
        `<strong>L${state.layerIndex + 1} · Neuron #${nIdx}</strong> · Live Act <strong>${act.toFixed(2)}</strong>`,
        `Prefers Digit ${pref >= 0 ? pref : "None"} · In Giant Cluster for ${gc}/10 digits`
      );
    },
    onSelect: (nIdx) => {
      state.selectedNeuron = nIdx;
      updateInspector();
      renderActiveStage();
    },
  });

  // Re-render smoothly on window resize
  let resizeTimer = null;
  window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => renderActiveStage(), 60);
  });
}

// =============================================================================
// MODEL, EPOCH & LAYER SWITCHING
// =============================================================================

function populateModelSelector() {
  els.modelSelect.innerHTML = "";
  for (const m of store.manifest.models) {
    const opt = document.createElement("option");
    opt.value = m.id;
    opt.textContent = m.label;
    els.modelSelect.appendChild(opt);
  }
}

function renderEpochPills(modelSpec) {
  els.epochPills.innerHTML = "";
  for (const ep of modelSpec.epochs) {
    const btn = document.createElement("button");
    btn.className = `pill-btn${ep === state.epoch ? " active" : ""}`;
    btn.textContent = ep === 0 ? "Init" : `Ep ${ep}`;
    btn.title = ep === 0 ? "Epoch 0 (Untrained random initialization)" : `Epoch ${ep}`;
    btn.addEventListener("click", () => {
      stopEpochPlayback();
      selectModelEpoch(state.modelId, ep, state.layerIndex);
    });
    els.epochPills.appendChild(btn);
  }
}

function renderLayerPills(depth) {
  els.layerPills.innerHTML = "";
  for (let i = 0; i < depth; i++) {
    const btn = document.createElement("button");
    btn.className = `pill-btn${i === state.layerIndex ? " active" : ""}`;
    btn.textContent = `L${i + 1}`;
    btn.addEventListener("click", () => selectLayer(i));
    els.layerPills.appendChild(btn);
  }
}

async function selectModelEpoch(modelId, epoch, desiredLayer = null) {
  const spec = store.manifest.models.find((m) => m.id === modelId);
  if (!spec) return;
  const targetEpoch = spec.epochs.includes(epoch) ? epoch : spec.default_epoch;
  const modelChanged = modelId !== state.modelId || !state.bundle;

  state.modelId = modelId;
  state.epoch = targetEpoch;
  els.modelSelect.value = modelId;

  const bundle = await store.loadModelEpoch(modelId, targetEpoch);
  state.bundle = bundle;

  if (modelChanged) {
    state.ablatedByLayer = Array.from({ length: bundle.analysis.depth }, () => new Set());
    state.selectedNeuron = -1;
    state.layerIndex = desiredLayer !== null
      ? Math.min(desiredLayer, bundle.analysis.depth - 1)
      : bundle.analysis.depth - 1;
    constellationRenderer.resetView();
  } else if (desiredLayer !== null) {
    state.layerIndex = Math.min(desiredLayer, bundle.analysis.depth - 1);
  }

  renderEpochPills(spec);
  renderLayerPills(bundle.analysis.depth);
  updateModelStatusPill();

  await loadCurrentLayerCorr();
  runInferenceAndRender();
}

async function selectLayer(layerIdx) {
  if (!state.bundle) return;
  state.layerIndex = Math.max(0, Math.min(layerIdx, state.bundle.analysis.depth - 1));
  state.selectedNeuron = -1;
  renderLayerPills(state.bundle.analysis.depth);
  await loadCurrentLayerCorr();
  recomputeGraphAndRender();
  updateInspector();
}

async function loadCurrentLayerCorr() {
  const layer = state.bundle.analysis.layers[state.layerIndex];
  state.corrBuffer = await store.loadLayerCorr(layer.corr_file);
}

function updateModelStatusPill() {
  const { spec } = state.bundle;
  const epInfo = spec.epoch_info[String(state.epoch)];
  const pill = els.modelAccuracyPill;
  if (spec.is_control) {
    pill.classList.add("control");
    const tr = epInfo.train_accuracy != null ? `${(epInfo.train_accuracy * 100).toFixed(1)}%` : "—";
    const va = epInfo.val_accuracy != null ? `${(epInfo.val_accuracy * 100).toFixed(1)}%` : "—";
    pill.textContent = `Random-Label Control · Val ${va} · Train ${tr}`;
  } else {
    pill.classList.remove("control");
    if (epInfo.test_accuracy != null) {
      pill.textContent = `Ep ${state.epoch} · Test Acc ${(epInfo.test_accuracy * 100).toFixed(2)}%`;
    } else if (epInfo.val_accuracy != null) {
      pill.textContent = `Ep ${state.epoch} · Val Acc ${(epInfo.val_accuracy * 100).toFixed(1)}%`;
    } else {
      pill.textContent = `Ep ${state.epoch}`;
    }
  }
}

// =============================================================================
// INPUT STUDIO: DRAWING, REAL MNIST GALLERY, UPLOAD & COMPARE/MORPH
// =============================================================================

function renderBaseToDrawCanvas(pixels255) {
  const ctx = els.drawCanvas.getContext("2d");
  renderPixelMap(els.drawCanvas, pixels255, "mnist");
  els.drawHint.classList.add("hidden");
  ctx.imageSmoothingEnabled = true;
}

function extractDrawCanvasTo28x28() {
  const off = document.createElement("canvas");
  off.width = 28;
  off.height = 28;
  const octx = off.getContext("2d");
  octx.imageSmoothingEnabled = true;
  octx.imageSmoothingQuality = "high";
  octx.drawImage(els.drawCanvas, 0, 0, 28, 28);
  const rgba = octx.getImageData(0, 0, 28, 28).data;
  const out = new Uint8Array(784);
  for (let i = 0; i < 784; i++) {
    out[i] = rgba[i * 4]; // grayscale white on black
  }
  return out;
}

function clearDrawCanvas() {
  const ctx = els.drawCanvas.getContext("2d");
  ctx.fillStyle = "#000000";
  ctx.fillRect(0, 0, els.drawCanvas.width, els.drawCanvas.height);
  els.drawHint.classList.remove("hidden");
  state.basePixels255 = new Uint8Array(784);
  state.inputSource = "draw";
  state.galleryIndex = -1;
  state.groundTruth = null;
  els.inputSourceTag.textContent = "Blank Canvas";
  updateGallerySelection();
  runInferenceAndRender();
}

function paintStroke(x0, y0, x1, y1) {
  const ctx = els.drawCanvas.getContext("2d");
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.lineWidth = state.brushSize;
  ctx.strokeStyle = state.drawTool === "pen" ? "#FFFFFF" : "#000000";
  ctx.beginPath();
  ctx.moveTo(x0, y0);
  ctx.lineTo(x1, y1);
  ctx.stroke();

  els.drawHint.classList.add("hidden");
  const raw28 = extractDrawCanvasTo28x28();
  state.basePixels255 = state.autoCenter ? centerMNISTImage(raw28) : raw28;
  state.inputSource = "draw";
  state.galleryIndex = -1;
  state.groundTruth = null;
  els.inputSourceTag.textContent = state.autoCenter ? "Hand-Drawn (Centered)" : "Hand-Drawn";
  updateGallerySelection();
  runInferenceAndRender();
}

function findGalleryIndexByDigit(digit, offset = 0) {
  const matches = store.galleryMeta.items.filter((it) => it.label === digit);
  if (!matches.length) return 0;
  return matches[offset % matches.length].index;
}

function loadGalleryDigit(index) {
  const item = store.galleryMeta.items[index];
  if (!item) return;
  const px = new Uint8Array(store.getGalleryImage(index));
  state.basePixels255 = px;
  state.inputSource = "mnist";
  state.galleryIndex = index;
  state.groundTruth = item.label;
  renderBaseToDrawCanvas(px);
  const tagText = item.tag === "tricky" ? "Tricky" : item.tag === "varied" ? "Stylized" : "Test";
  els.inputSourceTag.textContent = `MNIST #${item.test_id} (${tagText})`;
  updateGallerySelection();
  runInferenceAndRender();
}

const quickDigitCursor = new Int32Array(10);

function buildQuickDigitBar() {
  els.quickDigitBtns.innerHTML = "";
  for (let d = 0; d < 10; d++) {
    const btn = document.createElement("button");
    btn.className = "qd-btn";
    btn.textContent = String(d);
    btn.dataset.qdigit = String(d);
    btn.title = `Load real MNIST digit ${d} (click again for next handwriting sample)`;
    btn.addEventListener("click", () => {
      stopMorphPlayback();
      const idx = findGalleryIndexByDigit(d, quickDigitCursor[d]++);
      loadGalleryDigit(idx);
    });
    els.quickDigitBtns.appendChild(btn);
  }
}

function updateQuickDigitHighlight() {
  els.quickDigitBtns.querySelectorAll(".qd-btn").forEach((b) => {
    b.classList.toggle("active", state.groundTruth === Number(b.dataset.qdigit));
  });
}

function buildDigitFilters() {
  els.digitFilterPills.innerHTML = "";
  const makeBtn = (lbl, val) => {
    const b = document.createElement("button");
    b.className = `digit-pill${state.digitFilter === val ? " active" : ""}`;
    b.textContent = lbl;
    b.addEventListener("click", () => {
      state.digitFilter = val;
      buildDigitFilters();
      renderGalleryGrid();
    });
    return b;
  };
  els.digitFilterPills.appendChild(makeBtn("★", -1));
  for (let d = 0; d < 10; d++) {
    els.digitFilterPills.appendChild(makeBtn(String(d), d));
  }
}

function renderGalleryGrid() {
  els.galleryGrid.innerHTML = "";
  const items = store.galleryMeta.items.filter((it) => {
    if (state.digitFilter >= 0 && it.label !== state.digitFilter) return false;
    if (state.tagFilter !== "all" && it.tag !== state.tagFilter) return false;
    return true;
  });

  for (const item of items) {
    const card = document.createElement("div");
    card.className = `gallery-item${item.index === state.galleryIndex ? " selected" : ""}`;
    card.dataset.gidx = String(item.index);
    card.title = `MNIST Test #${item.test_id} · True: ${item.label} · d4 Pred: ${item.d4_pred} (${(item.d4_conf * 100).toFixed(1)}%)`;

    const c = document.createElement("canvas");
    c.width = 28;
    c.height = 28;
    renderPixelMap(c, store.getGalleryImage(item.index), "mnist");
    card.appendChild(c);

    const badge = document.createElement("span");
    badge.className = "g-badge";
    badge.textContent = String(item.label);
    card.appendChild(badge);

    if (item.tag === "tricky") {
      const dot = document.createElement("span");
      dot.className = "g-tricky";
      card.appendChild(dot);
    }

    card.addEventListener("click", () => {
      stopMorphPlayback();
      loadGalleryDigit(item.index);
    });
    els.galleryGrid.appendChild(card);
  }
}

function updateGallerySelection() {
  const cards = els.galleryGrid.querySelectorAll(".gallery-item");
  for (const c of cards) {
    c.classList.toggle("selected", Number(c.dataset.gidx) === state.galleryIndex);
  }
  updateQuickDigitHighlight();
}

function setMorphPairByDigits(digA, digB) {
  const idxA = findGalleryIndexByDigit(digA, 1);
  const idxB = findGalleryIndexByDigit(digB, 2);
  state.morphA = new Uint8Array(store.getGalleryImage(idxA));
  state.morphB = new Uint8Array(store.getGalleryImage(idxB));
  state.morphALabel = `MNIST ${digA}`;
  state.morphBLabel = `MNIST ${digB}`;
  refreshMorphSlotsUI();
  if (state.inputTab === "morph") {
    applyMorphBlend();
  } else {
    recomputeCompareForward();
  }
}

function refreshMorphSlotsUI() {
  renderPixelMap(els.morphCanvasA, state.morphA, "mnist");
  renderPixelMap(els.morphCanvasB, state.morphB, "mnist");
  els.morphALbl.textContent = state.morphALabel;
  els.morphBLbl.textContent = state.morphBLabel;
}

function applyMorphBlend() {
  const alpha = state.morphAlpha;
  const blended = morphMNISTImages(state.morphA, state.morphB, alpha);
  state.basePixels255 = blended;
  state.inputSource = "morph";
  state.galleryIndex = -1;
  state.groundTruth = null;
  renderBaseToDrawCanvas(blended);
  els.inputSourceTag.textContent = `Morph ${Math.round(alpha * 100)}% (${state.morphALabel} → ${state.morphBLabel})`;
  runInferenceAndRender();
}

function recomputeCompareForward() {
  if (!state.bundle) return;
  state.forwardA = forwardMLP(state.bundle.model, state.morphA, state.ablatedByLayer);
  state.forwardB = forwardMLP(state.bundle.model, state.morphB, state.ablatedByLayer);
  const cmp = compareActivations(
    state.forwardA.activations[state.layerIndex],
    state.forwardB.activations[state.layerIndex]
  );
  els.cmpCosine.textContent = cmp.cosine.toFixed(3);
  els.cmpJaccard.textContent = `${(cmp.jaccard * 100).toFixed(1)}%`;
  els.cmpOverlap.textContent = `${cmp.sharedActive} / ${cmp.onlyA} / ${cmp.onlyB}`;
}

function stopMorphPlayback() {
  state.morphPlaying = false;
  if (state.morphRaf) cancelAnimationFrame(state.morphRaf);
  state.morphRaf = null;
  els.btnPlayMorph.textContent = "▶";
}

function stopEpochPlayback() {
  state.epochPlaying = false;
  if (state.epochTimer) clearInterval(state.epochTimer);
  state.epochTimer = null;
  els.btnPlayEpochs.classList.remove("playing");
  els.btnPlayEpochs.textContent = "▶ Evolve";
}

// =============================================================================
// LIVE INFERENCE, GRAPH ANALYSIS & RENDER PIPELINE
// =============================================================================

function hasAnyAblation() {
  return state.ablatedByLayer.some((s) => s.size > 0);
}

function totalAblatedInCurrentLayer() {
  return state.ablatedByLayer[state.layerIndex]?.size || 0;
}

function runInferenceAndRender() {
  if (!state.bundle) return;

  // Apply live perturbations (shift, rotate, noise)
  const p = state.perturb;
  const isPerturbed = p.shiftX !== 0 || p.shiftY !== 0 || p.rotateDeg !== 0 || p.noise !== 0;
  els.perturbBadge.classList.toggle("hidden", !isPerturbed);
  state.effectivePixels255 = transformMNISTImage(state.basePixels255, p);

  // Forward pass (with ablations if any, plus intact baseline if ablated)
  const ablated = hasAnyAblation();
  state.forwardRes = forwardMLP(
    state.bundle.model,
    state.effectivePixels255,
    ablated ? state.ablatedByLayer : null
  );
  state.intactRes = ablated
    ? forwardMLP(state.bundle.model, state.effectivePixels255, null)
    : state.forwardRes;

  // Also refresh Compare A & B activations so Diff mode & Compare stats stay fresh
  recomputeCompareForward();

  // Render 28x28 model input preview + live saliency preview
  renderPixelMap(els.preview28, state.effectivePixels255, "mnist");
  renderInputSaliencyPreview();

  // Render prediction & softmax bars
  renderPredictionCard();

  // Compute graph & render center stage + right inspector
  recomputeGraphAndRender();
  updateInspector();
}

function renderInputSaliencyPreview() {
  const targetDigit = state.saliencyDigit >= 0 ? state.saliencyDigit : state.forwardRes.pred;
  const { grad } = computeInputGradient(
    state.bundle.model,
    state.forwardRes,
    { type: "logit", digit: targetDigit },
    hasAnyAblation() ? state.ablatedByLayer : null
  );
  els.saliencyLabel.textContent = `∂Logit(${targetDigit})/∂x`;
  renderPixelMap(els.previewSaliency, state.effectivePixels255, "overlay", grad);
}

function renderPredictionCard() {
  const res = state.forwardRes;
  els.predDigitBadge.textContent = String(res.pred);
  els.predDigitBadge.style.borderColor = DIGIT_COLORS[res.pred];
  els.predDigitText.textContent = String(res.pred);
  els.predConf.textContent = `${(res.confidence * 100).toFixed(1)}%`;
  els.predEntropy.textContent = res.entropy.toFixed(2);

  if (state.groundTruth !== null) {
    const ok = res.pred === state.groundTruth;
    els.predGtBadge.className = `gt-badge${ok ? "" : " wrong"}`;
    els.predGtBadge.textContent = ok ? `True: ${state.groundTruth} ✓` : `True: ${state.groundTruth} ✕`;
  } else {
    els.predGtBadge.className = "gt-badge neutral";
    els.predGtBadge.textContent = state.inputSource === "morph" ? "Morph Blend" : "Custom Input";
  }

  // Ablation delta banner
  const nAbl = state.ablatedByLayer.reduce((acc, s) => acc + s.size, 0);
  if (nAbl > 0 && state.intactRes) {
    const orig = state.intactRes;
    const dConf = (res.probs[orig.pred] - orig.probs[orig.pred]) * 100;
    const flipped = orig.pred !== res.pred;
    els.ablationDeltaBanner.classList.remove("hidden");
    els.ablationDeltaBanner.textContent = flipped
      ? `⚡ Ablation flipped ${orig.pred} (${(orig.confidence * 100).toFixed(0)}%) → ${res.pred} (${(res.confidence * 100).toFixed(0)}%)`
      : `Ablated ${nAbl} unit${nAbl > 1 ? "s" : ""}: P(${orig.pred}) ${dConf >= 0 ? "+" : ""}${dConf.toFixed(1)} pp`;
  } else {
    els.ablationDeltaBanner.classList.add("hidden");
  }

  // Softmax bars (click to inspect saliency for that digit)
  els.probBars.innerHTML = "";
  for (let d = 0; d < 10; d++) {
    const p = res.probs[d];
    const row = document.createElement("div");
    const isTop = d === res.pred;
    const isSal = state.saliencyDigit === d;
    row.className = `prob-row${isTop ? " top" : ""}${isSal ? " saliency-target" : ""}`;
    row.title = `Click to inspect ∂Logit(${d})/∂x saliency`;
    row.innerHTML = `
      <span class="prob-digit">${d}</span>
      <div class="prob-track"><div class="prob-fill" style="width:${(p * 100).toFixed(2)}%"></div></div>
      <span class="prob-pct">${(p * 100).toFixed(1)}%</span>
    `;
    row.addEventListener("click", () => {
      state.saliencyDigit = state.saliencyDigit === d ? -1 : d;
      renderInputSaliencyPreview();
      renderPredictionCard();
    });
    els.probBars.appendChild(row);
  }
}

function getCurrentCorrSlotAndMask() {
  const layer = state.bundle.analysis.layers[state.layerIndex];
  const predDigit = state.forwardRes.pred;
  const dig = state.pinnedDigit >= 0 ? state.pinnedDigit : predDigit;

  if (state.graphMode === "digit") {
    return {
      slot: 2 + dig,
      activeMask: layer.active_digits[dig],
      firingFilter: null,
      label: `Digit ${dig} Constellation (200-img)`,
    };
  }
  if (state.graphMode === "residual") {
    return {
      slot: 0,
      activeMask: layer.active_residual,
      firingFilter: null,
      label: "Class-Residual Collective (2,000-img)",
    };
  }
  if (state.graphMode === "diff") {
    // Use pooled correlation web filtered to neurons active in either A or B
    const actA = state.forwardA.activations[state.layerIndex];
    const actB = state.forwardB.activations[state.layerIndex];
    const unionFire = new Float32Array(layer.width);
    for (let i = 0; i < layer.width; i++) unionFire[i] = Math.max(actA[i], actB[i]);
    return {
      slot: 1,
      activeMask: layer.active_pooled,
      firingFilter: unionFire,
      label: `Compare Diff: ${state.morphALabel} vs ${state.morphBLabel}`,
    };
  }
  // Default: "active" — Live Co-Firing Web (pooled learned correlation graph restricted to currently firing neurons!)
  return {
    slot: 1,
    activeMask: layer.active_pooled,
    firingFilter: state.forwardRes.activations[state.layerIndex],
    label: "Live Co-Firing Sub-Constellation",
  };
}

function recomputeGraphAndRender() {
  if (!state.bundle || !state.corrBuffer || !state.forwardRes) return;
  const layer = state.bundle.analysis.layers[state.layerIndex];
  const { slot, activeMask, firingFilter, label } = getCurrentCorrSlotAndMask();
  const corrSlice = getCorrSlot(state.corrBuffer, slot, layer.corr_pairs);

  state.currentGraph = analyzeThresholdGraph(
    corrSlice,
    layer.width,
    activeMask,
    state.threshold,
    firingFilter
  );

  // Update Constellation HUD titles, stats & legend
  els.constellationTitle.textContent = `L${state.layerIndex + 1} (${layer.width}u) · ${label}`;
  els.constellationSubtitle.textContent =
    state.graphMode === "diff"
      ? "Same fixed coordinates · Gold = shared superposed units, Cyan = A, Rose = B"
      : `Epoch ${state.epoch} · Fixed PCA coordinates · Scroll to zoom, drag to pan, click any star`;

  updateConstellationHUD();
  renderActiveStage();
}

function updateConstellationHUD() {
  const layer = state.bundle.analysis.layers[state.layerIndex];
  const g = state.currentGraph;
  const liveAct = state.forwardRes.activations[state.layerIndex];
  let firingCount = 0;
  for (let i = 0; i < liveAct.length; i++) if (liveAct[i] > 1e-4) firingCount++;

  if (state.graphMode === "diff" && state.forwardA && state.forwardB) {
    const cmp = compareActivations(
      state.forwardA.activations[state.layerIndex],
      state.forwardB.activations[state.layerIndex]
    );
    els.constellationStats.innerHTML = `
      <span>Cosine <span class="st-em">${cmp.cosine.toFixed(3)}</span></span>
      <span>Jaccard <span class="st-em">${(cmp.jaccard * 100).toFixed(1)}%</span></span>
      <span>Shared <span class="st-em">${cmp.sharedActive}</span></span>
      <span>A-only <span class="st-cyan">${cmp.onlyA}</span> · B-only <span style="color:#fb7185;font-weight:700">${cmp.onlyB}</span></span>
    `;
    els.constellationLegend.innerHTML = `
      <span class="leg-dot"><i style="background:#facc15"></i>Shared (Superposed)</span>
      <span class="leg-dot"><i style="background:#38bdf8"></i>Input A Stronger</span>
      <span class="leg-dot"><i style="background:#fb7185"></i>Input B Stronger</span>
      <span class="leg-dot"><i style="background:#243045"></i>Both Silent</span>
    `;
    return;
  }

  const fPct = (g.fMaxWidth * 100).toFixed(1);
  const tau05 = layer.metrics.tau_05_residual != null ? layer.metrics.tau_05_residual.toFixed(2) : "—";
  els.constellationStats.innerHTML = `
    <span>f<sub>max</sub>(${state.threshold.toFixed(2)}) <span class="st-em">${fPct}%</span> (${g.giantSize}/${layer.width})</span>
    ${g.secondSize >= 2 ? `<span>2nd <span class="st-cyan">${g.secondSize}</span></span>` : ""}
    <span>Firing <span class="st-em">${firingCount}/${layer.width}</span></span>
    <span>Edges <span class="st-cyan">${g.totalEdges}</span></span>
    <span>Resid τ<sub>0.5</sub>=${tau05}</span>
  `;

  els.constellationLegend.innerHTML =
    state.graphMode === "active"
      ? `
      <span class="leg-dot"><i style="background:#f97316"></i>Active Giant Web</span>
      <span class="leg-dot"><i style="background:#38bdf8"></i>2nd Cluster</span>
      <span class="leg-dot"><i style="background:#a78bfa"></i>3rd+ Cluster</span>
      <span class="leg-dot"><i style="background:#94a3b8"></i>Firing Singleton</span>
      <span class="leg-dot"><i style="background:#243045"></i>Silent (a=0)</span>
    `
      : `
      <span class="leg-dot"><i style="background:#f97316"></i>Giant Cluster</span>
      <span class="leg-dot"><i style="background:#38bdf8"></i>2nd Island</span>
      <span class="leg-dot"><i style="background:#a78bfa"></i>3rd+</span>
      <span class="leg-dot"><i style="background:#fff;border:1px solid #0b1120"></i>White Ring = Firing Now</span>
      <span class="leg-dot"><i style="background:#243045"></i>Const / Excl</span>
    `;
}

function renderActiveStage() {
  if (!state.bundle || !state.forwardRes || !state.corrBuffer) return;
  const layer = state.bundle.analysis.layers[state.layerIndex];
  const liveAct = state.forwardRes.activations[state.layerIndex];

  if (state.activeView === "constellation") {
    constellationRenderer.render({
      coords: layer.coords,
      graph: state.currentGraph,
      liveAct,
      actA: state.forwardA ? state.forwardA.activations[state.layerIndex] : null,
      actB: state.forwardB ? state.forwardB.activations[state.layerIndex] : null,
      mode: state.graphMode,
      threshold: state.threshold,
      selectedNeuron: state.selectedNeuron,
      ablatedSet: state.ablatedByLayer[state.layerIndex],
      preferredDigit: layer.preferred_digit,
      showEdges: state.showEdges,
      showDigitRings: state.showDigitRings,
      inputPixels255: state.effectivePixels255,
      insetLabel: `Pred ${state.forwardRes.pred} (${(state.forwardRes.confidence * 100).toFixed(0)}%)`,
      predDigit: state.forwardRes.pred,
      meanProf: layer.mean_prof,
      pinnedDigit: state.pinnedDigit,
    });
  } else if (state.activeView === "flow") {
    flowRenderer.render({
      model: state.bundle.model,
      analysis: state.bundle.analysis,
      forwardRes: state.forwardRes,
      inputPixels255: state.effectivePixels255,
      selectedLayer: state.layerIndex,
      selectedNeuron: state.selectedNeuron,
      ablatedByLayer: state.ablatedByLayer,
      orderMode: state.flowOrder,
    });
    renderLayerTelemetryStrip();
  } else if (state.activeView === "analysis") {
    // 1. Seriated Correlation Matrix
    let cSlot = 0;
    let cOrder = layer.seriation_residual;
    if (state.corrSlotMode === "pooled") {
      cSlot = 1;
      cOrder = layer.seriation_pooled;
    } else if (state.corrSlotMode === "digit") {
      cSlot = 2 + state.forwardRes.pred;
      cOrder = layer.seriation_pooled;
    }
    const corrSlice = getCorrSlot(state.corrBuffer, cSlot, layer.corr_pairs);
    corrMatrixRenderer.render({
      corrSlice,
      width: layer.width,
      order: cOrder,
      liveAct,
      selectedNeuron: state.selectedNeuron,
    });

    // 2. Percolation Curve
    els.percTauBadge.textContent = `τ₀.₅ = ${(layer.metrics.tau_05_residual ?? 0).toFixed(2)}`;
    percolationRenderer.render({
      percolation: layer.percolation,
      predDigit: state.forwardRes.pred,
      threshold: state.threshold,
      pinnedDigit: state.pinnedDigit,
    });

    // 3. Selectivity & Shared Backbone Barcode
    selectivityRenderer.render({
      meanProf: layer.mean_prof,
      selectivityOrder: layer.selectivity_order,
      giantParticipation: layer.giant_participation,
      liveAct,
      selectedNeuron: state.selectedNeuron,
      predDigit: state.forwardRes.pred,
    });
  }
}

function renderLayerTelemetryStrip() {
  els.layerTelemetryStrip.innerHTML = "";
  const layers = state.bundle.analysis.layers;
  for (let l = 0; l < layers.length; l++) {
    const lay = layers[l];
    const act = state.forwardRes.activations[l];
    let firing = 0, maxA = 0;
    for (let i = 0; i < act.length; i++) {
      if (act[i] > 1e-4) firing++;
      if (act[i] > maxA) maxA = act[i];
    }
    const m = lay.metrics;
    const card = document.createElement("div");
    card.className = `tel-card${l === state.layerIndex ? " active" : ""}`;
    card.innerHTML = `
      <div class="t-title"><span>Layer ${l + 1} (${lay.width})</span><span>${Math.round((firing / lay.width) * 100)}% on</span></div>
      <div class="t-vals">τ₀.₅=${(m.tau_05_residual ?? 0).toFixed(2)} · E=${m.modularity_excess != null ? (m.modularity_excess >= 0 ? "+" : "") + m.modularity_excess.toFixed(2) : "—"} · Rank=${m.effective_rank != null ? m.effective_rank.toFixed(1) : "—"}</div>
    `;
    card.addEventListener("click", () => selectLayer(l));
    els.layerTelemetryStrip.appendChild(card);
  }
}

// =============================================================================
// RIGHT PANEL: DEEP NEURON INSPECTOR & ABLATION LAB
// =============================================================================

function updateInspector() {
  if (!state.bundle || !state.forwardRes) return;
  const layer = state.bundle.analysis.layers[state.layerIndex];
  const liveAct = state.forwardRes.activations[state.layerIndex];
  const ablatedSet = state.ablatedByLayer[state.layerIndex];

  // Update ablation count pill
  const nAbl = ablatedSet.size;
  els.ablationCountPill.textContent = `${nAbl} silenced (L${state.layerIndex + 1})`;
  els.ablationCountPill.classList.toggle("muted", nAbl === 0);

  // Selected neuron vs Overview
  const idx = state.selectedNeuron;
  if (idx >= 0 && idx < layer.width) {
    els.btnDeselectNeuron.classList.remove("hidden");
    els.neuronDetailCard.classList.remove("hidden");
    els.layerOverviewCard.classList.add("hidden");
    renderNeuronDetail(idx, layer, liveAct, ablatedSet);
  } else {
    els.btnDeselectNeuron.classList.add("hidden");
    els.neuronDetailCard.classList.add("hidden");
    els.layerOverviewCard.classList.remove("hidden");
    renderTopFiringList(layer, liveAct);
  }

  // Canonical digit pattern cosine similarity
  renderDigitPatternSimilarity(layer, liveAct);
}

function renderNeuronDetail(idx, layer, liveAct, ablatedSet) {
  const act = liveAct[idx];
  const pref = layer.preferred_digit[idx];
  const gcN = layer.giant_participation[idx];
  const rank = state.currentGraph ? state.currentGraph.compRank[idx] : -2;
  const isSilenced = ablatedSet.has(idx);

  els.ndTitle.textContent = `L${state.layerIndex + 1} · Neuron #${idx}`;
  els.ndActVal.textContent = isSilenced ? "OFF" : act.toFixed(2);
  els.ndActVal.style.color = isSilenced ? "#ef4444" : act > 1e-4 ? "#facc15" : "#64748b";

  const compTag =
    rank === 0
      ? `<span class="nd-tag giant">Giant Cluster</span>`
      : rank === 1
      ? `<span class="nd-tag sec">2nd Cluster</span>`
      : rank >= 2
      ? `<span class="nd-tag">Cluster #${rank + 1}</span>`
      : `<span class="nd-tag">${act > 1e-4 ? "Singleton" : "Silent"}</span>`;
  els.ndTags.innerHTML = `
    ${compTag}
    <span class="nd-tag">Pref: ${pref >= 0 ? `Digit ${pref}` : "Dead"}</span>
    <span class="nd-tag">GC: ${gcN}/10 digits</span>
  `;

  // Receptive field / live backpropagated gradient ∂a_k / ∂x
  const isL1 = state.layerIndex === 0;
  let map784;
  if (isL1 && state.rfMode === "grad") {
    // Exact learned 28x28 weight template W_0[idx]
    const w0 = state.bundle.model.hidden[0].weight;
    map784 = w0.subarray(idx * 784, (idx + 1) * 784);
    els.rfTitle.textContent = "L1 Learned Weight Filter (W₀)";
    els.rfCaption.textContent =
      "Direct 28×28 weight template connecting input pixels to this L1 neuron (coral = positive, cyan = negative).";
    renderPixelMap(els.neuronRfCanvas, map784, "diverging");
  } else {
    const { grad, inputXGrad } = computeInputGradient(
      state.bundle.model,
      state.forwardRes,
      { type: "neuron", layerIndex: state.layerIndex, neuronIndex: idx },
      hasAnyAblation() ? state.ablatedByLayer : null
    );
    if (state.rfMode === "ixg") {
      els.rfTitle.textContent = "Input × Gradient (x ⊙ ∂a/∂x)";
      els.rfCaption.textContent =
        "Pixels on your current image actively pushing this neuron up (coral) or down (cyan).";
      renderPixelMap(els.neuronRfCanvas, inputXGrad, "diverging");
    } else if (state.rfMode === "overlay") {
      els.rfTitle.textContent = "Sensitivity Overlay on Digit";
      els.rfCaption.textContent =
        "Live backpropagated sensitivity ∂a/∂x overlaid directly onto your current 28×28 input.";
      renderPixelMap(els.neuronRfCanvas, state.effectivePixels255, "overlay", grad);
    } else {
      els.rfTitle.textContent = `Live Sensitivity (∂a / ∂x)`;
      els.rfCaption.textContent =
        "Exact ReLU gradient backpropagated from this neuron to pixels: warm strokes excite, cyan strokes inhibit.";
      renderPixelMap(els.neuronRfCanvas, grad, "diverging");
    }
  }

  // Silence toggle button
  els.btnToggleSilenceSelected.textContent = isSilenced ? `Restore Neuron #${idx}` : `Silence Neuron #${idx}`;
  els.btnToggleSilenceSelected.classList.toggle("active", isSilenced);

  // Digit selectivity bar chart (0..9)
  const prof = layer.mean_prof[idx];
  const maxP = Math.max(1e-6, ...prof);
  els.ndDigitBars.innerHTML = "";
  for (let d = 0; d < 10; d++) {
    const hPct = Math.round((prof[d] / maxP) * 100);
    const col = document.createElement("div");
    col.className = "mdb-col";
    col.title = `Digit ${d}: mean act = ${prof[d].toFixed(2)}`;
    const barCol = d === state.forwardRes.pred ? "#facc15" : d === pref ? "#f97316" : "#38bdf8";
    col.innerHTML = `
      <div class="mdb-bar" style="height:${Math.max(4, hPct)}%;background:${barCol}"></div>
      <span class="mdb-lbl">${d}</span>
    `;
    els.ndDigitBars.appendChild(col);
  }

  // Top correlated peers in current correlation slot
  if (state.corrBuffer) {
    const { slot, activeMask } = getCurrentCorrSlotAndMask();
    const corrSlice = getCorrSlot(state.corrBuffer, slot, layer.corr_pairs);
    const peers = getTopNeighbors(corrSlice, layer.width, idx, activeMask, 8);
    els.ndPeers.innerHTML = "";
    if (!peers.length) {
      els.ndPeers.innerHTML = `<span class="tiny-desc">Constant/excluded in this graph mode.</span>`;
    } else {
      for (const peer of peers) {
        const chip = document.createElement("button");
        chip.className = "peer-chip";
        chip.innerHTML = `#${peer.index}<span class="pr">${peer.r >= 0 ? "+" : ""}${peer.r.toFixed(2)}</span>`;
        chip.addEventListener("click", () => {
          state.selectedNeuron = peer.index;
          updateInspector();
          renderActiveStage();
        });
        els.ndPeers.appendChild(chip);
      }
    }
  }
}

function renderTopFiringList(layer, liveAct) {
  els.topFiringLayer.textContent = `L${state.layerIndex + 1}`;
  const ranked = Array.from({ length: layer.width }, (_, i) => [i, liveAct[i]])
    .filter((p) => p[1] > 1e-4)
    .sort((a, b) => b[1] - a[1])
    .slice(0, 14);

  els.topFiringList.innerHTML = "";
  if (!ranked.length) {
    els.topFiringList.innerHTML = `<div class="tiny-desc">No neurons firing in this layer (draw a digit or restore ablated units).</div>`;
    return;
  }
  const maxV = ranked[0][1];
  for (const [nIdx, val] of ranked) {
    const pref = layer.preferred_digit[nIdx];
    const row = document.createElement("div");
    row.className = "tf-row";
    row.innerHTML = `
      <span class="tf-id">#${nIdx}</span>
      <div class="tf-bar-track"><div class="tf-bar-fill" style="width:${((val / maxV) * 100).toFixed(1)}%"></div></div>
      <span class="tf-val">${val.toFixed(2)}</span>
      <span class="tf-pref" style="color:${pref >= 0 ? DIGIT_COLORS[pref] : "#64748b"}">${pref >= 0 ? `D${pref}` : "—"}</span>
    `;
    row.addEventListener("click", () => {
      state.selectedNeuron = nIdx;
      updateInspector();
      renderActiveStage();
    });
    els.topFiringList.appendChild(row);
  }
}

function renderDigitPatternSimilarity(layer, liveAct) {
  const sims = computeDigitProfileSimilarities(liveAct, layer.mean_prof);
  let bestD = 0;
  for (let d = 1; d < 10; d++) if (sims[d] > sims[bestD]) bestD = d;

  els.digitSimBars.innerHTML = "";
  for (let d = 0; d < 10; d++) {
    const v = Math.max(0, sims[d]);
    const item = document.createElement("div");
    item.className = `sim-item${d === bestD ? " best" : ""}`;
    item.innerHTML = `
      <span class="sim-dig">${d}</span>
      <div class="sim-track"><div class="sim-fill" style="width:${(v * 100).toFixed(1)}%"></div></div>
      <span class="sim-val">${v.toFixed(2)}</span>
    `;
    els.digitSimBars.appendChild(item);
  }

  // Compute how many currently firing neurons belong to the predicted digit's Giant Cluster at current tau
  if (state.corrBuffer) {
    const pred = state.forwardRes.pred;
    const digCorr = getCorrSlot(state.corrBuffer, 2 + pred, layer.corr_pairs);
    const digGraph = analyzeThresholdGraph(
      digCorr,
      layer.width,
      layer.active_digits[pred],
      state.threshold,
      null,
      10
    );
    let firingTotal = 0;
    let firingInGC = 0;
    for (let i = 0; i < layer.width; i++) {
      if (liveAct[i] > 1e-4) {
        firingTotal++;
        if (digGraph.compRank[i] === 0) firingInGC++;
      }
    }
    const pct = firingTotal > 0 ? Math.round((firingInGC / firingTotal) * 100) : 0;
    els.gcOverlapNote.textContent =
      `Digit ${pred} Giant Cluster (τ=${state.threshold.toFixed(2)}): ${firingInGC}/${firingTotal} firing neurons (${pct}%) sit inside the ${digGraph.giantSize}-unit giant collective.`;
  }
}

// =============================================================================
// TOOLTIP HELPERS
// =============================================================================

function showTooltip(clientX, clientY, mainHtml, subHtml) {
  els.tooltip.innerHTML = `<div>${mainHtml}</div><div class="tt-sub">${subHtml}</div>`;
  els.tooltip.classList.remove("hidden");
  const pad = 14;
  let left = clientX + pad;
  let top = clientY + pad;
  const tw = els.tooltip.offsetWidth || 200;
  const th = els.tooltip.offsetHeight || 48;
  if (left + tw > window.innerWidth - 10) left = clientX - tw - pad;
  if (top + th > window.innerHeight - 10) top = clientY - th - pad;
  els.tooltip.style.left = `${left}px`;
  els.tooltip.style.top = `${top}px`;
}

function hideTooltip() {
  els.tooltip.classList.add("hidden");
}

// =============================================================================
// UI EVENT BINDINGS
// =============================================================================

function bindUIEvents() {
  // Model selector
  els.modelSelect.addEventListener("change", () => {
    stopEpochPlayback();
    const spec = store.manifest.models.find((m) => m.id === els.modelSelect.value);
    selectModelEpoch(spec.id, spec.default_epoch, spec.depth - 1);
  });

  // Epoch playback ("▶ Evolve")
  els.btnPlayEpochs.addEventListener("click", () => {
    if (state.epochPlaying) {
      stopEpochPlayback();
      return;
    }
    const spec = state.bundle.spec;
    if (spec.epochs.length <= 1) return;
    state.epochPlaying = true;
    els.btnPlayEpochs.classList.add("playing");
    els.btnPlayEpochs.textContent = "■ Stop";

    let stepIdx = 0;
    const advance = async () => {
      if (!state.epochPlaying) return;
      const ep = spec.epochs[stepIdx];
      await selectModelEpoch(state.modelId, ep, state.layerIndex);
      stepIdx = (stepIdx + 1) % spec.epochs.length;
    };
    advance();
    state.epochTimer = setInterval(advance, 950);
  });

  // Guide Modal
  els.btnGuide.addEventListener("click", () => els.guideModal.classList.remove("hidden"));
  els.btnCloseGuide.addEventListener("click", () => els.guideModal.classList.add("hidden"));
  els.guideModal.addEventListener("click", (e) => {
    if (e.target === els.guideModal) els.guideModal.classList.add("hidden");
  });

  // Left Panel Input Mode Tabs
  document.querySelectorAll("[data-input-tab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const tab = btn.dataset.inputTab;
      state.inputTab = tab;
      document.querySelectorAll("[data-input-tab]").forEach((b) => b.classList.toggle("active", b === btn));
      els.tabMnist.classList.toggle("hidden", tab !== "mnist");
      els.tabUpload.classList.toggle("hidden", tab !== "upload");
      els.tabMorph.classList.toggle("hidden", tab !== "morph");
      if (tab === "morph") {
        refreshMorphSlotsUI();
        recomputeCompareForward();
      } else {
        stopMorphPlayback();
      }
    });
  });

  // Drawing Canvas Pointer Events
  const getCanvasPt = (e) => {
    const rect = els.drawCanvas.getBoundingClientRect();
    return {
      x: ((e.clientX - rect.left) / rect.width) * els.drawCanvas.width,
      y: ((e.clientY - rect.top) / rect.height) * els.drawCanvas.height,
    };
  };

  els.drawCanvas.addEventListener("pointerdown", (e) => {
    stopMorphPlayback();
    state.isDrawing = true;
    els.drawCanvas.setPointerCapture(e.pointerId);
    const pt = getCanvasPt(e);
    state.lastDrawPt = pt;
    paintStroke(pt.x, pt.y, pt.x + 0.1, pt.y + 0.1);
  });
  els.drawCanvas.addEventListener("pointermove", (e) => {
    if (!state.isDrawing) return;
    const pt = getCanvasPt(e);
    paintStroke(state.lastDrawPt.x, state.lastDrawPt.y, pt.x, pt.y);
    state.lastDrawPt = pt;
  });
  const endDraw = (e) => {
    state.isDrawing = false;
    state.lastDrawPt = null;
    if (els.drawCanvas.hasPointerCapture(e.pointerId)) {
      els.drawCanvas.releasePointerCapture(e.pointerId);
    }
  };
  els.drawCanvas.addEventListener("pointerup", endDraw);
  els.drawCanvas.addEventListener("pointercancel", endDraw);

  // Pen / Eraser / Clear / Random / Brush / Auto-Center
  els.btnPen.addEventListener("click", () => {
    state.drawTool = "pen";
    els.btnPen.classList.add("active");
    els.btnEraser.classList.remove("active");
  });
  els.btnEraser.addEventListener("click", () => {
    state.drawTool = "eraser";
    els.btnEraser.classList.add("active");
    els.btnPen.classList.remove("active");
  });
  els.btnClear.addEventListener("click", clearDrawCanvas);
  els.btnRandomMnist.addEventListener("click", () => {
    stopMorphPlayback();
    const randIdx = Math.floor(Math.random() * store.galleryMeta.count);
    loadGalleryDigit(randIdx);
  });
  els.brushSize.addEventListener("input", () => {
    state.brushSize = Number(els.brushSize.value);
  });
  els.chkAutoCenter.addEventListener("change", () => {
    state.autoCenter = els.chkAutoCenter.checked;
    if (state.inputSource === "draw") {
      const raw28 = extractDrawCanvasTo28x28();
      state.basePixels255 = state.autoCenter ? centerMNISTImage(raw28) : raw28;
      runInferenceAndRender();
    }
  });

  // Gallery subfilter chips (All / Clean / Stylized / Tricky)
  document.querySelectorAll("[data-tag-filter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.tagFilter = btn.dataset.tagFilter;
      document.querySelectorAll("[data-tag-filter]").forEach((b) => b.classList.toggle("active", b === btn));
      renderGalleryGrid();
    });
  });

  // Upload dropzone & file input
  const handleUploadFile = (file) => {
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      const img = new Image();
      img.onload = () => {
        const px = parseUploadedImageToMNIST(img, state.autoCenter);
        state.basePixels255 = px;
        state.inputSource = "upload";
        state.galleryIndex = -1;
        state.groundTruth = null;
        renderBaseToDrawCanvas(px);
        els.inputSourceTag.textContent = `Uploaded: ${file.name.slice(0, 14)}`;
        updateGallerySelection();
        runInferenceAndRender();
      };
      img.src = reader.result;
    };
    reader.readAsDataURL(file);
  };
  els.uploadInput.addEventListener("change", () => handleUploadFile(els.uploadInput.files[0]));
  els.uploadDropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    els.uploadDropzone.classList.add("dragover");
  });
  els.uploadDropzone.addEventListener("dragleave", () => els.uploadDropzone.classList.remove("dragover"));
  els.uploadDropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    els.uploadDropzone.classList.remove("dragover");
    handleUploadFile(e.dataTransfer.files[0]);
  });
  els.btnInvertInput.addEventListener("click", () => {
    for (let i = 0; i < 784; i++) state.basePixels255[i] = 255 - state.basePixels255[i];
    renderBaseToDrawCanvas(state.basePixels255);
    runInferenceAndRender();
  });
  els.btnCenterNow.addEventListener("click", () => {
    state.basePixels255 = centerMNISTImage(state.basePixels255);
    renderBaseToDrawCanvas(state.basePixels255);
    runInferenceAndRender();
  });

  // Compare / Morph Controls
  els.btnSetACurrent.addEventListener("click", () => {
    state.morphA = new Uint8Array(state.effectivePixels255);
    state.morphALabel = `Pred ${state.forwardRes.pred}`;
    refreshMorphSlotsUI();
    recomputeCompareForward();
    renderActiveStage();
  });
  els.btnSetBCurrent.addEventListener("click", () => {
    state.morphB = new Uint8Array(state.effectivePixels255);
    state.morphBLabel = `Pred ${state.forwardRes.pred}`;
    refreshMorphSlotsUI();
    recomputeCompareForward();
    renderActiveStage();
  });
  els.btnRandA.addEventListener("click", () => {
    const idx = Math.floor(Math.random() * store.galleryMeta.count);
    const it = store.galleryMeta.items[idx];
    state.morphA = new Uint8Array(store.getGalleryImage(idx));
    state.morphALabel = `MNIST ${it.label}`;
    refreshMorphSlotsUI();
    applyMorphBlend();
  });
  els.btnRandB.addEventListener("click", () => {
    const idx = Math.floor(Math.random() * store.galleryMeta.count);
    const it = store.galleryMeta.items[idx];
    state.morphB = new Uint8Array(store.getGalleryImage(idx));
    state.morphBLabel = `MNIST ${it.label}`;
    refreshMorphSlotsUI();
    applyMorphBlend();
  });
  els.btnSwapAB.addEventListener("click", () => {
    [state.morphA, state.morphB] = [state.morphB, state.morphA];
    [state.morphALabel, state.morphBLabel] = [state.morphBLabel, state.morphALabel];
    refreshMorphSlotsUI();
    applyMorphBlend();
  });
  els.morphSlider.addEventListener("input", () => {
    stopMorphPlayback();
    state.morphAlpha = Number(els.morphSlider.value) / 100.0;
    els.morphAlphaVal.textContent = `${els.morphSlider.value}%`;
    applyMorphBlend();
  });
  els.btnPlayMorph.addEventListener("click", () => {
    if (state.morphPlaying) {
      stopMorphPlayback();
      return;
    }
    state.morphPlaying = true;
    els.btnPlayMorph.textContent = "■";
    let dir = 1;
    let lastT = performance.now();
    const tick = (now) => {
      if (!state.morphPlaying) return;
      const dt = Math.min(0.05, (now - lastT) / 1000);
      lastT = now;
      state.morphAlpha += dir * dt * 0.36;
      if (state.morphAlpha >= 1) { state.morphAlpha = 1; dir = -1; }
      if (state.morphAlpha <= 0) { state.morphAlpha = 0; dir = 1; }
      const pct = Math.round(state.morphAlpha * 100);
      els.morphSlider.value = String(pct);
      els.morphAlphaVal.textContent = `${pct}%`;
      applyMorphBlend();
      state.morphRaf = requestAnimationFrame(tick);
    };
    state.morphRaf = requestAnimationFrame(tick);
  });
  document.querySelectorAll("[data-pair]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const [a, b] = btn.dataset.pair.split(",").map(Number);
      setMorphPairByDigits(a, b);
    });
  });

  // Live Perturbations
  const onPerturb = () => {
    state.perturb.shiftX = Number(els.pShiftX.value);
    state.perturb.shiftY = Number(els.pShiftY.value);
    state.perturb.rotateDeg = Number(els.pRotate.value);
    state.perturb.noise = Number(els.pNoise.value);
    els.valShiftX.textContent = `${state.perturb.shiftX}`;
    els.valShiftY.textContent = `${state.perturb.shiftY}`;
    els.valRotate.textContent = `${state.perturb.rotateDeg}°`;
    els.valNoise.textContent = `${state.perturb.noise}%`;
    runInferenceAndRender();
  };
  [els.pShiftX, els.pShiftY, els.pRotate, els.pNoise].forEach((el) => el.addEventListener("input", onPerturb));
  els.btnResetPerturb.addEventListener("click", () => {
    els.pShiftX.value = "0";
    els.pShiftY.value = "0";
    els.pRotate.value = "0";
    els.pNoise.value = "0";
    onPerturb();
  });

  // Center Stage View Tabs
  document.querySelectorAll("[data-view-tab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.activeView = btn.dataset.viewTab;
      document.querySelectorAll("[data-view-tab]").forEach((b) => b.classList.toggle("active", b === btn));
      document.querySelectorAll(".stage-view").forEach((v) => v.classList.remove("active"));
      $(`view-${state.activeView}`).classList.add("active");
      requestAnimationFrame(() => renderActiveStage());
    });
  });

  // Constellation Graph Overlay Modes
  document.querySelectorAll("[data-gmode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.graphMode = btn.dataset.gmode;
      document.querySelectorAll("[data-gmode]").forEach((b) => b.classList.toggle("active", b === btn));
      els.pinDigitSelect.classList.toggle("hidden", state.graphMode !== "digit");
      if (state.graphMode === "diff") recomputeCompareForward();
      recomputeGraphAndRender();
    });
  });

  els.pinDigitSelect.addEventListener("change", () => {
    state.pinnedDigit = Number(els.pinDigitSelect.value);
    recomputeGraphAndRender();
  });

  els.tauSlider.addEventListener("input", () => {
    state.threshold = Number(els.tauSlider.value);
    els.tauVal.textContent = state.threshold.toFixed(2);
    recomputeGraphAndRender();
    updateInspector();
  });

  els.chkEdges.addEventListener("change", () => {
    state.showEdges = els.chkEdges.checked;
    renderActiveStage();
  });
  els.chkDigitRings.addEventListener("change", () => {
    state.showDigitRings = els.chkDigitRings.checked;
    renderActiveStage();
  });
  els.btnResetZoom.addEventListener("click", () => constellationRenderer.resetView());

  // Flow Order Toggle
  document.querySelectorAll("[data-forder]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.flowOrder = btn.dataset.forder;
      document.querySelectorAll("[data-forder]").forEach((b) => b.classList.toggle("active", b === btn));
      renderActiveStage();
    });
  });

  // Analysis Correlation Slot Toggle
  document.querySelectorAll("[data-cslot]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.corrSlotMode = btn.dataset.cslot;
      document.querySelectorAll("[data-cslot]").forEach((b) => b.classList.toggle("active", b === btn));
      renderActiveStage();
    });
  });

  // Neuron Inspector Controls
  els.btnDeselectNeuron.addEventListener("click", () => {
    state.selectedNeuron = -1;
    updateInspector();
    renderActiveStage();
  });

  document.querySelectorAll("[data-rfmode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.rfMode = btn.dataset.rfmode;
      document.querySelectorAll("[data-rfmode]").forEach((b) => b.classList.toggle("active", b === btn));
      updateInspector();
    });
  });

  els.btnToggleSilenceSelected.addEventListener("click", () => {
    if (state.selectedNeuron < 0) return;
    const set = state.ablatedByLayer[state.layerIndex];
    if (set.has(state.selectedNeuron)) set.delete(state.selectedNeuron);
    else set.add(state.selectedNeuron);
    runInferenceAndRender();
  });

  // Ablation Lab Buttons
  els.btnAblateTop.addEventListener("click", () => {
    const act = state.forwardRes.activations[state.layerIndex];
    const top15 = Array.from({ length: act.length }, (_, i) => [i, act[i]])
      .filter((p) => p[1] > 1e-4)
      .sort((a, b) => b[1] - a[1])
      .slice(0, 15);
    const set = state.ablatedByLayer[state.layerIndex];
    for (const [i] of top15) set.add(i);
    runInferenceAndRender();
  });

  els.btnAblateGc.addEventListener("click", () => {
    if (!state.currentGraph || !state.currentGraph.components.length) return;
    const giant = state.currentGraph.components[0];
    const set = state.ablatedByLayer[state.layerIndex];
    for (const u of giant) set.add(u);
    runInferenceAndRender();
  });

  els.btnAblateRand.addEventListener("click", () => {
    const width = state.bundle.analysis.layers[state.layerIndex].width;
    const set = state.ablatedByLayer[state.layerIndex];
    const pool = [];
    for (let i = 0; i < width; i++) if (!set.has(i)) pool.push(i);
    const k = Math.max(1, Math.round(width * 0.2));
    for (let j = 0; j < k && pool.length > 0; j++) {
      const r = Math.floor(Math.random() * pool.length);
      set.add(pool.splice(r, 1)[0]);
    }
    runInferenceAndRender();
  });

  els.btnAblateReset.addEventListener("click", () => {
    for (const s of state.ablatedByLayer) s.clear();
    runInferenceAndRender();
  });
}

bootstrap();
