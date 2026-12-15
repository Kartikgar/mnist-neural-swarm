/**
 * Neural Swarm — Interactive High-DPI Canvas 2D Visualizers
 *
 * Includes:
 *  - PixelMapRenderer: 28x28 MNIST, Inferno, Diverging Saliency/Weight, Overlay
 *  - ConstellationRenderer: Fixed-coordinate midnight-slate neural constellation
 *    with quadratic-Bezier bundled filaments, hub halos, zoom/pan, ego highlight,
 *    and A-vs-B differential superposition view
 *  - NetworkFlowRenderer: Full Input -> L1..Ld -> Output signal flow & layer grids
 *  - CorrelationMatrixRenderer: Seriated RdBu_r correlation heatmap + live firing ticks
 *  - PercolationChartRenderer: Interactive f_max(tau) curve with draggable tau cursor
 *  - SelectivityBarcodeRenderer: Figure 2B selectivity matrix + live firing column
 */

import { pairIndex } from "./engine.js";

export const DIGIT_COLORS = [
  "#38BDF8", // 0 - sky
  "#818CF8", // 1 - indigo
  "#34D399", // 2 - emerald
  "#FBBF24", // 3 - amber
  "#F472B6", // 4 - pink
  "#A78BFA", // 5 - violet
  "#2DD4BF", // 6 - teal
  "#FB923C", // 7 - orange
  "#FB7185", // 8 - rose
  "#60A5FA", // 9 - blue
];

function lerp(a, b, t) {
  return a + (b - a) * t;
}

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

/**
 * Multi-stop star-glow colormap (#E11D48 -> #F97316 -> #FACC15 -> #FEF08A)
 */
function starGlowRGB(t) {
  t = clamp(t, 0, 1);
  const stops = [
    [225, 29, 72],   // #E11D48 rose
    [249, 115, 22],  // #F97316 orange
    [250, 204, 21],  // #FACC15 gold
    [254, 240, 138], // #FEF08A pale gold
  ];
  const scaled = t * (stops.length - 1);
  const idx = Math.min(stops.length - 2, Math.floor(scaled));
  const f = scaled - idx;
  const c0 = stops[idx];
  const c1 = stops[idx + 1];
  return [
    Math.round(lerp(c0[0], c1[0], f)),
    Math.round(lerp(c0[1], c1[1], f)),
    Math.round(lerp(c0[2], c1[2], f)),
  ];
}

/**
 * Inferno-inspired colormap for 28x28 digit insets & selectivity barcode
 */
function infernoRGB(t) {
  t = clamp(t, 0, 1);
  const stops = [
    [10, 14, 30],
    [66, 15, 110],
    [147, 38, 103],
    [221, 81, 58],
    [251, 164, 10],
    [252, 255, 164],
  ];
  const scaled = t * (stops.length - 1);
  const idx = Math.min(stops.length - 2, Math.floor(scaled));
  const f = scaled - idx;
  const c0 = stops[idx];
  const c1 = stops[idx + 1];
  return [
    Math.round(lerp(c0[0], c1[0], f)),
    Math.round(lerp(c0[1], c1[1], f)),
    Math.round(lerp(c0[2], c1[2], f)),
  ];
}

/**
 * Viridis-inspired colormap for # Digits in GC (0..10)
 */
function viridisRGB(t) {
  t = clamp(t, 0, 1);
  const stops = [
    [30, 41, 59],
    [59, 82, 139],
    [33, 145, 140],
    [94, 201, 98],
    [253, 231, 37],
  ];
  const scaled = t * (stops.length - 1);
  const idx = Math.min(stops.length - 2, Math.floor(scaled));
  const f = scaled - idx;
  const c0 = stops[idx];
  const c1 = stops[idx + 1];
  return [
    Math.round(lerp(c0[0], c1[0], f)),
    Math.round(lerp(c0[1], c1[1], f)),
    Math.round(lerp(c0[2], c1[2], f)),
  ];
}

/**
 * Diverging RdBu_r colormap (-1..+1): cyan/blue negative, slate-white zero, coral/crimson positive
 */
function rdbuRGB(val, darkCenter = false) {
  const t = clamp(val, -1, 1);
  if (darkCenter) {
    if (t >= 0) {
      const a = Math.pow(t, 0.85);
      return [
        Math.round(lerp(14, 251, a)),
        Math.round(lerp(22, 113, a)),
        Math.round(lerp(42, 60, a)),
      ];
    } else {
      const a = Math.pow(-t, 0.85);
      return [
        Math.round(lerp(14, 56, a)),
        Math.round(lerp(22, 189, a)),
        Math.round(lerp(42, 248, a)),
      ];
    }
  }
  if (t >= 0) {
    return [
      Math.round(lerp(241, 198, t)),
      Math.round(lerp(245, 34, t)),
      Math.round(lerp(249, 58, t)),
    ];
  } else {
    const u = -t;
    return [
      Math.round(lerp(241, 22, u)),
      Math.round(lerp(245, 92, u)),
      Math.round(lerp(249, 178, u)),
    ];
  }
}

export function setupHiDPICanvas(canvas) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(1, Math.round(rect.width));
  const h = Math.max(1, Math.round(rect.height));
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h, dpr };
}

// =============================================================================
// 1. 28×28 PIXEL & SALIENCY MAP RENDERER
// =============================================================================

export function renderPixelMap(canvas, values784, mode = "mnist", auxOverlay = null) {
  const ctx = canvas.getContext("2d");
  const W = canvas.width;
  const H = canvas.height;
  const off = document.createElement("canvas");
  off.width = 28;
  off.height = 28;
  const octx = off.getContext("2d");
  const img = octx.createImageData(28, 28);
  const d = img.data;

  if (mode === "mnist") {
    for (let i = 0; i < 784; i++) {
      const v = clamp(Math.round(values784[i]), 0, 255);
      d[i * 4] = v;
      d[i * 4 + 1] = v;
      d[i * 4 + 2] = Math.min(255, Math.round(v * 1.04));
      d[i * 4 + 3] = 255;
    }
  } else if (mode === "inferno") {
    for (let i = 0; i < 784; i++) {
      const [r, g, b] = infernoRGB(values784[i] / 255.0);
      d[i * 4] = r;
      d[i * 4 + 1] = g;
      d[i * 4 + 2] = b;
      d[i * 4 + 3] = 255;
    }
  } else if (mode === "diverging") {
    let maxAbs = 1e-8;
    for (let i = 0; i < 784; i++) {
      const a = Math.abs(values784[i]);
      if (a > maxAbs) maxAbs = a;
    }
    const scale = 1.0 / maxAbs;
    for (let i = 0; i < 784; i++) {
      const v = clamp(values784[i] * scale, -1, 1);
      const [r, g, b] = rdbuRGB(v, true);
      d[i * 4] = r;
      d[i * 4 + 1] = g;
      d[i * 4 + 2] = b;
      d[i * 4 + 3] = 255;
    }
  } else if (mode === "overlay" && auxOverlay) {
    let maxAbs = 1e-8;
    for (let i = 0; i < 784; i++) {
      const a = Math.abs(auxOverlay[i]);
      if (a > maxAbs) maxAbs = a;
    }
    const scale = 1.0 / maxAbs;
    for (let i = 0; i < 784; i++) {
      const base = values784[i] / 255.0;
      const s = clamp(auxOverlay[i] * scale, -1, 1);
      const [sr, sg, sb] = rdbuRGB(s, true);
      const mix = clamp(Math.abs(s) * 0.82, 0, 0.85);
      const gray = base * 225;
      d[i * 4] = Math.round(lerp(gray * 0.85 + 10, sr, mix));
      d[i * 4 + 1] = Math.round(lerp(gray * 0.88 + 14, sg, mix));
      d[i * 4 + 2] = Math.round(lerp(gray * 0.95 + 24, sb, mix));
      d[i * 4 + 3] = 255;
    }
  }

  octx.putImageData(img, 0, 0);
  ctx.imageSmoothingEnabled = mode !== "mnist";
  ctx.clearRect(0, 0, W, H);
  ctx.drawImage(off, 0, 0, W, H);
}

// =============================================================================
// 2. HERO FIXED-COORDINATE NEURAL CONSTELLATION RENDERER
// =============================================================================

export class ConstellationRenderer {
  constructor(canvas, callbacks = {}) {
    this.canvas = canvas;
    this.onHover = callbacks.onHover || (() => {});
    this.onSelect = callbacks.onSelect || (() => {});

    this.zoom = 1.0;
    this.panX = 0;
    this.panY = 0;
    this.dragging = false;
    this.dragMoved = false;
    this.lastX = 0;
    this.lastY = 0;
    this.hoveredNeuron = -1;

    this.lastState = null;
    this.screenCoords = []; // [{x, y, r}]
    this.bindEvents();
  }

  resetView() {
    this.zoom = 1.0;
    this.panX = 0;
    this.panY = 0;
    if (this.lastState) this.render(this.lastState);
  }

  bindEvents() {
    this.canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      const rect = this.canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      const factor = e.deltaY < 0 ? 1.14 : 0.88;
      const nextZoom = clamp(this.zoom * factor, 0.75, 5.0);
      const ratio = nextZoom / this.zoom;
      const cx = rect.width * 0.5;
      const cy = rect.height * 0.5;
      this.panX = (mx - cx) - ((mx - cx) - this.panX) * ratio;
      this.panY = (my - cy) - ((my - cy) - this.panY) * ratio;
      this.zoom = nextZoom;
      if (this.lastState) this.render(this.lastState);
    }, { passive: false });

    this.canvas.addEventListener("pointerdown", (e) => {
      this.dragging = true;
      this.dragMoved = false;
      this.lastX = e.clientX;
      this.lastY = e.clientY;
      this.canvas.setPointerCapture(e.pointerId);
    });

    this.canvas.addEventListener("pointermove", (e) => {
      const rect = this.canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;

      if (this.dragging) {
        const dx = e.clientX - this.lastX;
        const dy = e.clientY - this.lastY;
        if (Math.abs(dx) + Math.abs(dy) > 2) this.dragMoved = true;
        this.panX += dx;
        this.panY += dy;
        this.lastX = e.clientX;
        this.lastY = e.clientY;
        if (this.lastState) this.render(this.lastState);
        return;
      }

      const hit = this.pickNeuron(mx, my);
      if (hit !== this.hoveredNeuron) {
        this.hoveredNeuron = hit;
        this.canvas.style.cursor = hit >= 0 ? "pointer" : "grab";
        this.onHover(hit, e.clientX, e.clientY);
        if (this.lastState) this.render(this.lastState);
      } else if (hit >= 0) {
        this.onHover(hit, e.clientX, e.clientY);
      }
    });

    this.canvas.addEventListener("pointerup", (e) => {
      const wasDrag = this.dragMoved;
      this.dragging = false;
      if (this.canvas.hasPointerCapture(e.pointerId)) {
        this.canvas.releasePointerCapture(e.pointerId);
      }
      if (!wasDrag) {
        const rect = this.canvas.getBoundingClientRect();
        const hit = this.pickNeuron(e.clientX - rect.left, e.clientY - rect.top);
        this.onSelect(hit);
      }
    });

    this.canvas.addEventListener("pointerleave", () => {
      if (this.hoveredNeuron !== -1) {
        this.hoveredNeuron = -1;
        this.onHover(-1, 0, 0);
        if (this.lastState) this.render(this.lastState);
      }
    });
  }

  pickNeuron(mx, my) {
    let bestIdx = -1;
    let bestDistSq = 18 * 18;
    for (let i = 0; i < this.screenCoords.length; i++) {
      const p = this.screenCoords[i];
      const dx = mx - p.x;
      const dy = my - p.y;
      const d2 = dx * dx + dy * dy;
      const thresh = Math.max(10, p.r + 6);
      if (d2 <= thresh * thresh && d2 < bestDistSq) {
        bestDistSq = d2;
        bestIdx = i;
      }
    }
    return bestIdx;
  }

  render(state) {
    this.lastState = state;
    const { ctx, w, h } = setupHiDPICanvas(this.canvas);
    const {
      coords,
      graph,
      liveAct,
      actA,
      actB,
      mode, // "active" | "digit" | "residual" | "diff"
      threshold,
      selectedNeuron,
      ablatedSet,
      preferredDigit,
      showEdges,
      showDigitRings,
      inputPixels255,
      insetLabel,
      predDigit,
      meanProf,
      pinnedDigit,
    } = state;

    const N = coords.length;

    // 1. Midnight-slate cosmic backdrop
    ctx.fillStyle = "#080E1E";
    ctx.fillRect(0, 0, w, h);

    const cx = w * 0.5 + this.panX;
    const cy = h * 0.5 + this.panY;
    const radius = Math.min(w, h) * 0.43 * this.zoom;

    const bgGrad = ctx.createRadialGradient(cx, cy, radius * 0.08, cx, cy, radius * 1.35);
    bgGrad.addColorStop(0, "rgba(30, 58, 138, 0.14)");
    bgGrad.addColorStop(0.55, "rgba(15, 23, 42, 0.06)");
    bgGrad.addColorStop(1, "rgba(8, 14, 30, 0)");
    ctx.fillStyle = bgGrad;
    ctx.fillRect(0, 0, w, h);

    // Subtle dashed orbital containment ring (r = 0.96)
    ctx.save();
    ctx.strokeStyle = "rgba(51, 65, 85, 0.42)";
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 5]);
    ctx.beginPath();
    ctx.arc(cx, cy, radius * 0.96, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();

    // Project fixed coordinates to screen space
    const pts = new Array(N);
    for (let i = 0; i < N; i++) {
      pts[i] = {
        x: cx + coords[i][0] * radius,
        y: cy - coords[i][1] * radius, // flip Y to match Figure 2 orientation
      };
    }

    // Compute per-component centroids for graceful quadratic-Bezier edge bundling
    const centroids = new Map();
    for (let c = 0; c < graph.components.length; c++) {
      const comp = graph.components[c];
      if (comp.length < 2) break;
      let sx = 0, sy = 0;
      for (const u of comp) {
        sx += pts[u].x;
        sy += pts[u].y;
      }
      centroids.set(c, { x: sx / comp.length, y: sy / comp.length });
    }

    // Compute normalized firing intensity (robust 96th-percentile scale)
    const inten = new Float32Array(N);
    let maxVal = 0;
    const valsSorted = [];
    for (let i = 0; i < N; i++) {
      let v = 0;
      if (mode === "digit" && meanProf) {
        // Blend canonical digit mean intensity with live input firing!
        const dig = pinnedDigit >= 0 ? pinnedDigit : predDigit;
        v = meanProf[i][dig];
      } else {
        v = liveAct[i];
      }
      if (v > 0) {
        valsSorted.push(v);
        if (v > maxVal) maxVal = v;
      }
      inten[i] = v;
    }
    valsSorted.sort((a, b) => a - b);
    const p95 =
      valsSorted.length > 0
        ? valsSorted[Math.min(valsSorted.length - 1, Math.floor(valsSorted.length * 0.94))]
        : 1.0;
    const normScale = 1.0 / Math.max(p95, 1e-6);

    // Live firing normalization (always normalized to liveAct for overlay rings)
    let liveMax = 0;
    for (let i = 0; i < N; i++) if (liveAct[i] > liveMax) liveMax = liveAct[i];
    const liveNormScale = 1.0 / Math.max(liveMax * 0.85, 1e-6);

    // Ego focus node (hovered takes priority, else selected)
    const focusNode = this.hoveredNeuron >= 0 ? this.hoveredNeuron : selectedNeuron;
    const focusNeighbors = new Set();
    if (focusNode >= 0) {
      focusNeighbors.add(focusNode);
      for (const [u, v] of graph.edges) {
        if (u === focusNode) focusNeighbors.add(v);
        else if (v === focusNode) focusNeighbors.add(u);
      }
    }

    // Diff mode normalization (A vs B)
    let diffScale = 1.0;
    if (mode === "diff" && actA && actB) {
      let m = 1e-6;
      for (let i = 0; i < N; i++) {
        if (actA[i] > m) m = actA[i];
        if (actB[i] > m) m = actB[i];
      }
      diffScale = 1.0 / (m * 0.8);
    }

    // 2. Curved Quadratic-Bezier Correlation Filaments
    if (showEdges && graph.edges.length > 0) {
      const bundle = 0.28;
      const densityScale = Math.min(1.0, Math.sqrt(420.0 / Math.max(graph.edges.length, 1)));
      const hasFocus = focusNode >= 0;

      for (let eIdx = 0; eIdx < graph.edges.length; eIdx++) {
        const [u, v, weight] = graph.edges[eIdx];
        const p0 = pts[u];
        const p2 = pts[v];
        const isEgoEdge = hasFocus && (u === focusNode || v === focusNode);
        const dimFactor = hasFocus ? (isEgoEdge ? 1.85 : 0.14) : 1.0;

        const rU = graph.compRank[u];
        const rV = graph.compRank[v];
        const inGiant = rU === 0 && rV === 0;
        const cid = inGiant ? 0 : (rU >= 1 ? rU : rV);
        const cent = centroids.get(cid);
        const midX = (p0.x + p2.x) * 0.5;
        const midY = (p0.y + p2.y) * 0.5;
        const ctrlX = cent ? (1 - bundle) * midX + bundle * cent.x : midX;
        const ctrlY = cent ? (1 - bundle) * midY + bundle * cent.y : midY;

        const strength = clamp((weight - threshold) / Math.max(0.15, 0.95 - threshold), 0, 1);

        let strokeStyle;
        let lw = (0.45 + 0.85 * strength) * (isEgoEdge ? 1.9 : 1.0);

        if (mode === "diff" && actA && actB) {
          const aBoth = actA[u] > 1e-4 && actA[v] > 1e-4;
          const bBoth = actB[u] > 1e-4 && actB[v] > 1e-4;
          const alpha = clamp((0.12 + 0.34 * strength) * densityScale * dimFactor, 0.03, 0.88);
          if (aBoth && bBoth) {
            strokeStyle = `rgba(250, 204, 21, ${alpha})`;
          } else if (aBoth) {
            strokeStyle = `rgba(56, 189, 248, ${alpha})`;
          } else if (bBoth) {
            strokeStyle = `rgba(251, 113, 133, ${alpha})`;
          } else {
            strokeStyle = `rgba(148, 163, 184, ${alpha * 0.45})`;
          }
        } else if (inGiant) {
          const rC = Math.round(244 + 11 * strength);
          const gC = Math.round(96 + 120 * strength);
          const bC = Math.round(38 + 38 * strength);
          const alpha = clamp((0.10 + 0.32 * Math.pow(strength, 1.2)) * densityScale * dimFactor, 0.03, 0.90);
          strokeStyle = `rgba(${rC}, ${gC}, ${bC}, ${alpha})`;
        } else if (cid === 1) {
          const alpha = clamp((0.15 + 0.36 * strength) * Math.min(1.2, densityScale * 1.35) * dimFactor, 0.04, 0.90);
          strokeStyle = `rgba(56, 189, 248, ${alpha})`;
        } else {
          const alpha = clamp((0.15 + 0.34 * strength) * Math.min(1.2, densityScale * 1.35) * dimFactor, 0.04, 0.88);
          strokeStyle = `rgba(167, 139, 250, ${alpha})`;
        }

        ctx.strokeStyle = strokeStyle;
        ctx.lineWidth = lw;
        ctx.beginPath();
        ctx.moveTo(p0.x, p0.y);
        ctx.quadraticCurveTo(ctrlX, ctrlY, p2.x, p2.y);
        ctx.stroke();
      }
    }

    // 3. Draw Neurons in Z-order: inactive/dormant -> singletons -> secondary -> giant -> halos -> selected
    const baseRadius = (N <= 64 ? 6.2 : N <= 128 ? 4.8 : 3.6) * Math.pow(this.zoom, 0.45);
    this.screenCoords = new Array(N);

    const drawNode = (i, r, fill, alpha, stroke = "#0B1120", strokeW = 0.8, glowColor = null) => {
      const p = pts[i];
      this.screenCoords[i] = { x: p.x, y: p.y, r };

      if (glowColor) {
        const g = ctx.createRadialGradient(p.x, p.y, r * 0.3, p.x, p.y, r * 2.8);
        g.addColorStop(0, glowColor);
        g.addColorStop(1, "rgba(0,0,0,0)");
        ctx.fillStyle = g;
        ctx.beginPath();
        ctx.arc(p.x, p.y, r * 2.8, 0, Math.PI * 2);
        ctx.fill();
      }

      if (showDigitRings && preferredDigit && preferredDigit[i] >= 0 && alpha > 0.3) {
        ctx.strokeStyle = DIGIT_COLORS[preferredDigit[i]];
        ctx.globalAlpha = alpha * 0.55;
        ctx.lineWidth = 1.25;
        ctx.beginPath();
        ctx.arc(p.x, p.y, r + 2.2, 0, Math.PI * 2);
        ctx.stroke();
        ctx.globalAlpha = 1;
      }

      ctx.globalAlpha = alpha;
      ctx.fillStyle = fill;
      ctx.beginPath();
      ctx.arc(p.x, p.y, r, 0, Math.PI * 2);
      ctx.fill();
      if (strokeW > 0) {
        ctx.strokeStyle = stroke;
        ctx.lineWidth = strokeW;
        ctx.stroke();
      }
      ctx.globalAlpha = 1;

      // Ablated / silenced indicator
      if (ablatedSet && ablatedSet.has(i)) {
        ctx.strokeStyle = "#EF4444";
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.arc(p.x, p.y, r + 2.4, 0, Math.PI * 2);
        ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(p.x - r * 0.7, p.y - r * 0.7);
        ctx.lineTo(p.x + r * 0.7, p.y + r * 0.7);
        ctx.moveTo(p.x + r * 0.7, p.y - r * 0.7);
        ctx.lineTo(p.x - r * 0.7, p.y + r * 0.7);
        ctx.stroke();
      }
    };

    const hasFocus = focusNode >= 0;

    // Order nodes by visual priority so bright hubs render cleanly on top
    const order = Array.from({ length: N }, (_, i) => i).sort((a, b) => {
      const ka = graph.compRank[a] === 0 ? 3 : graph.compRank[a] >= 1 ? 2 : graph.compRank[a] === -1 ? 1 : 0;
      const kb = graph.compRank[b] === 0 ? 3 : graph.compRank[b] >= 1 ? 2 : graph.compRank[b] === -1 ? 1 : 0;
      if (ka !== kb) return ka - kb;
      return liveAct[a] - liveAct[b];
    });

    for (const i of order) {
      const rank = graph.compRank[i];
      const liveI = clamp(liveAct[i] * liveNormScale, 0, 1.25);
      const isFiring = liveAct[i] > 1e-4;
      const dim = hasFocus && !focusNeighbors.has(i) ? 0.24 : 1.0;

      if (mode === "diff" && actA && actB) {
        const aV = clamp(actA[i] * diffScale, 0, 1.2);
        const bV = clamp(actB[i] * diffScale, 0, 1.2);
        const fA = actA[i] > 1e-4;
        const fB = actB[i] > 1e-4;
        if (!fA && !fB) {
          drawNode(i, baseRadius * 0.65, "#243045", 0.45 * dim, "transparent", 0);
        } else if (fA && fB) {
          const mag = clamp((aV + bV) * 0.55, 0.15, 1.2);
          const diff = (bV - aV) / (aV + bV + 1e-6); // -1 (A) .. 0 (equal) .. +1 (B)
          let col = "#FACC15";
          let glow = "rgba(250, 204, 21, 0.28)";
          if (diff < -0.35) {
            col = "#7DD3FC";
            glow = "rgba(56, 189, 248, 0.25)";
          } else if (diff > 0.35) {
            col = "#FDA4AF";
            glow = "rgba(251, 113, 133, 0.25)";
          }
          drawNode(i, baseRadius * (0.95 + 0.95 * mag), col, 0.94 * dim, "#0B1120", 0.85, mag > 0.45 ? glow : null);
        } else if (fA) {
          drawNode(i, baseRadius * (0.9 + 0.9 * aV), "#38BDF8", 0.92 * dim, "#0B1120", 0.8, aV > 0.45 ? "rgba(56, 189, 248, 0.26)" : null);
        } else {
          drawNode(i, baseRadius * (0.9 + 0.9 * bV), "#FB7185", 0.92 * dim, "#0B1120", 0.8, bV > 0.45 ? "rgba(251, 113, 133, 0.26)" : null);
        }
        continue;
      }

      if (mode === "active") {
        if (!isFiring) {
          drawNode(i, baseRadius * 0.62, "#243045", 0.48 * dim, "transparent", 0);
        } else if (rank === 0) {
          const [rC, gC, bC] = starGlowRGB(liveI / 1.12);
          const rad = baseRadius * (0.95 + 1.1 * liveI);
          const glow = liveI > 0.48 ? `rgba(253, 224, 71, ${(0.22 + 0.14 * liveI) * dim})` : null;
          drawNode(i, rad, `rgb(${rC},${gC},${bC})`, 0.96 * dim, "#0B1120", 0.85, glow);
        } else if (rank === 1) {
          const rad = baseRadius * (0.9 + 0.95 * liveI);
          drawNode(i, rad, "#38BDF8", 0.92 * dim, "#0B1120", 0.8, liveI > 0.55 ? `rgba(56, 189, 248, ${0.24 * dim})` : null);
        } else if (rank >= 2) {
          const rad = baseRadius * (0.85 + 0.85 * liveI);
          drawNode(i, rad, "#A78BFA", 0.90 * dim, "#0B1120", 0.8);
        } else {
          const rad = baseRadius * (0.78 + 0.7 * liveI);
          drawNode(i, rad, "#94A3B8", 0.82 * dim, "#0F172A", 0.7);
        }
      } else {
        // "digit" or "residual" constellation mode: color by statistical cluster, highlight live firing!
        const normI = clamp(inten[i] * normScale, 0, 1.25);
        if (rank === -2) {
          drawNode(i, baseRadius * 0.62, "#243045", 0.50 * dim, "transparent", 0);
        } else if (rank === -1) {
          const rad = baseRadius * (0.72 + 0.62 * normI);
          drawNode(i, rad, "#94A3B8", (isFiring ? 0.92 : 0.45) * dim, "#0F172A", 0.65);
        } else if (rank === 1) {
          const rad = baseRadius * (0.88 + 0.88 * normI);
          drawNode(i, rad, "#38BDF8", (isFiring ? 0.96 : 0.62) * dim, "#0B1120", 0.8);
        } else if (rank >= 2) {
          const rad = baseRadius * (0.84 + 0.82 * normI);
          drawNode(i, rad, "#A78BFA", (isFiring ? 0.94 : 0.60) * dim, "#0B1120", 0.8);
        } else {
          // Giant component!
          const [rC, gC, bC] = starGlowRGB(normI / 1.15);
          const rad = baseRadius * (0.92 + 1.05 * normI);
          const glow = (isFiring && liveI > 0.35) || normI > 0.72
            ? `rgba(253, 224, 71, ${(0.20 + 0.14 * liveI) * dim})`
            : null;
          drawNode(i, rad, `rgb(${rC},${gC},${bC})`, (isFiring ? 0.98 : 0.62) * dim, "#0B1120", 0.85, glow);
        }

        // Crisp luminous firing ring on nodes firing for the user's EXACT input image!
        if (isFiring && rank !== -2) {
          const sc = this.screenCoords[i];
          ctx.strokeStyle = `rgba(255, 255, 255, ${clamp(0.32 + 0.6 * liveI, 0, 0.95) * dim})`;
          ctx.lineWidth = 1.2 + liveI * 0.9;
          ctx.beginPath();
          ctx.arc(sc.x, sc.y, sc.r + 1.8, 0, Math.PI * 2);
          ctx.stroke();
        }
      }
    }

    // 4. Crisp focus/selection highlight ring
    if (selectedNeuron >= 0 && this.screenCoords[selectedNeuron]) {
      const sc = this.screenCoords[selectedNeuron];
      ctx.strokeStyle = "#FFFFFF";
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      ctx.arc(sc.x, sc.y, sc.r + 4.5, 0, Math.PI * 2);
      ctx.stroke();
    }
    if (this.hoveredNeuron >= 0 && this.hoveredNeuron !== selectedNeuron && this.screenCoords[this.hoveredNeuron]) {
      const sc = this.screenCoords[this.hoveredNeuron];
      ctx.strokeStyle = "rgba(255, 255, 255, 0.85)";
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.arc(sc.x, sc.y, sc.r + 3.5, 0, Math.PI * 2);
      ctx.stroke();
    }

    // 5. Top-left 28×28 Inferno Input Inset (signature Figure 2A detail!)
    if (inputPixels255 && w > 280) {
      const box = 66;
      const pad = 14;
      const off = document.createElement("canvas");
      off.width = 28;
      off.height = 28;
      renderPixelMap(off, inputPixels255, "inferno");

      ctx.save();
      ctx.fillStyle = "rgba(15, 23, 42, 0.92)";
      ctx.fillRect(pad - 2, pad - 2, box + 4, box + 4);
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(off, pad, pad, box, box);
      ctx.strokeStyle = DIGIT_COLORS[predDigit] || "#38BDF8";
      ctx.lineWidth = 1.6;
      ctx.strokeRect(pad - 1, pad - 1, box + 2, box + 2);

      if (insetLabel) {
        ctx.font = "600 10px 'JetBrains Mono', monospace";
        ctx.fillStyle = "#CBD5E1";
        ctx.textAlign = "left";
        ctx.fillText(insetLabel, pad, pad + box + 14);
      }
      ctx.restore();
    }
  }
}

// =============================================================================
// 3. FULL NETWORK FLOW & LAYER ACTIVATION GRIDS RENDERER
// =============================================================================

export class NetworkFlowRenderer {
  constructor(canvas, callbacks = {}) {
    this.canvas = canvas;
    this.onSelectNeuron = callbacks.onSelectNeuron || (() => {});
    this.onHoverNeuron = callbacks.onHoverNeuron || (() => {});
    this.hitBoxes = []; // [{layerIndex, neuronIndex, x, y, size}]
    this.hovered = null;
    this.lastState = null;
    this.bindEvents();
  }

  bindEvents() {
    this.canvas.addEventListener("pointermove", (e) => {
      const rect = this.canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      let found = null;
      for (let i = 0; i < this.hitBoxes.length; i++) {
        const b = this.hitBoxes[i];
        if (mx >= b.x && mx <= b.x + b.size && my >= b.y && my <= b.y + b.size) {
          found = b;
          break;
        }
      }
      const changed =
        (found === null) !== (this.hovered === null) ||
        (found && this.hovered && (found.layerIndex !== this.hovered.layerIndex || found.neuronIndex !== this.hovered.neuronIndex));
      this.hovered = found;
      this.canvas.style.cursor = found ? "pointer" : "default";
      if (changed) {
        this.onHoverNeuron(found, e.clientX, e.clientY);
        if (this.lastState) this.render(this.lastState);
      } else if (found) {
        this.onHoverNeuron(found, e.clientX, e.clientY);
      }
    });

    this.canvas.addEventListener("pointerdown", (e) => {
      const rect = this.canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      for (const b of this.hitBoxes) {
        if (mx >= b.x && mx <= b.x + b.size && my >= b.y && my <= b.y + b.size) {
          this.onSelectNeuron(b.layerIndex, b.neuronIndex);
          return;
        }
      }
    });

    this.canvas.addEventListener("pointerleave", () => {
      if (this.hovered) {
        this.hovered = null;
        this.onHoverNeuron(null, 0, 0);
        if (this.lastState) this.render(this.lastState);
      }
    });
  }

  render(state) {
    this.lastState = state;
    const { ctx, w, h } = setupHiDPICanvas(this.canvas);
    const {
      model,
      analysis,
      forwardRes,
      inputPixels255,
      selectedLayer,
      selectedNeuron,
      ablatedByLayer,
      orderMode = "seriation", // "seriation" | "selectivity"
    } = state;

    ctx.fillStyle = "#080E1E";
    ctx.fillRect(0, 0, w, h);

    const depth = model.depth;
    const cols = depth + 2; // Input + depth hidden layers + Output
    const padX = 28;
    const padY = 44;
    const usableW = w - padX * 2;
    const usableH = h - padY * 2 - 18;
    const colGap = usableW / cols;

    this.hitBoxes = [];
    const layerTileCenters = []; // layerIndex -> Map(neuronIdx -> {x, y})

    // 1. Draw Input 28×28 box on far left
    const inSize = Math.min(112, colGap * 0.72, usableH * 0.48);
    const inX = padX + (colGap - inSize) * 0.5;
    const inY = padY + (usableH - inSize) * 0.5;

    const inOff = document.createElement("canvas");
    inOff.width = 28;
    inOff.height = 28;
    renderPixelMap(inOff, inputPixels255, "inferno");
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(inOff, inX, inY, inSize, inSize);
    ctx.strokeStyle = "#334155";
    ctx.lineWidth = 1.5;
    ctx.strokeRect(inX, inY, inSize, inSize);

    ctx.fillStyle = "#94A3B8";
    ctx.font = "600 11px 'Inter', sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("INPUT 28×28", inX + inSize * 0.5, padY - 16);
    ctx.font = "500 10px 'JetBrains Mono', monospace";
    ctx.fillStyle = "#64748B";
    ctx.fillText("784 px", inX + inSize * 0.5, inY + inSize + 18);

    // Precompute hidden layer grid geometry so we can draw pathways BEHIND tiles
    const layerLayouts = [];
    for (let l = 0; l < depth; l++) {
      const width = analysis.layers[l].width;
      const gCols = width === 256 ? 16 : width === 128 ? 8 : 8;
      const gRows = Math.ceil(width / gCols);
      const maxBoxW = Math.min(colGap * 0.76, 175);
      const maxBoxH = Math.min(usableH * 0.86, 290);
      const cell = Math.floor(Math.min(maxBoxW / gCols, maxBoxH / gRows));
      const boxW = cell * gCols;
      const boxH = cell * gRows;
      const bx = padX + (l + 1) * colGap + (colGap - boxW) * 0.5;
      const by = padY + (usableH - boxH) * 0.5;

      const order =
        orderMode === "selectivity"
          ? analysis.layers[l].selectivity_order
          : analysis.layers[l].seriation_residual;

      const centers = new Array(width);
      for (let pos = 0; pos < width; pos++) {
        const nIdx = order[pos];
        const r = Math.floor(pos / gCols);
        const c = pos % gCols;
        centers[nIdx] = {
          x: bx + c * cell + cell * 0.5,
          y: by + r * cell + cell * 0.5,
          rx: bx + c * cell,
          ry: by + r * cell,
        };
      }
      layerTileCenters.push(centers);
      layerLayouts.push({ l, width, gCols, gRows, cell, bx, by, boxW, boxH, order });
    }

    // Precompute Output 0..9 positions on far right
    const outColX = padX + (depth + 1) * colGap + colGap * 0.5;
    const outBoxH = Math.min(usableH * 0.90, 310);
    const outStartY = padY + (usableH - outBoxH) * 0.5;
    const outStep = outBoxH / 10;
    const outCenters = [];
    for (let d = 0; d < 10; d++) {
      outCenters.push({ x: outColX - 24, y: outStartY + (d + 0.5) * outStep });
    }

    // 2. Draw glowing top-K synaptic signal pathways between consecutive layers
    const drawCurve = (x0, y0, x1, y1, color, lw) => {
      const mx = (x0 + x1) * 0.5;
      ctx.strokeStyle = color;
      ctx.lineWidth = lw;
      ctx.beginPath();
      ctx.moveTo(x0, y0);
      ctx.bezierCurveTo(mx, y0, mx, y1, x1, y1);
      ctx.stroke();
    };

    // Input -> L1 top firing neurons
    const act0 = forwardRes.activations[0];
    const topL0 = Array.from({ length: act0.length }, (_, i) => [i, act0[i]])
      .filter((p) => p[1] > 0)
      .sort((a, b) => b[1] - a[1])
      .slice(0, 22);
    const maxA0 = topL0.length ? topL0[0][1] : 1;
    for (const [nIdx, val] of topL0) {
      const t = val / maxA0;
      const dst = layerTileCenters[0][nIdx];
      drawCurve(
        inX + inSize,
        inY + inSize * (0.2 + 0.6 * ((nIdx * 37) % 100) / 100),
        dst.x,
        dst.y,
        `rgba(251, 146, 60, ${0.08 + 0.28 * t})`,
        0.7 + 1.2 * t
      );
    }

    // Hidden l -> Hidden l+1 strongest active weighted signals (a_i * w_ji)
    for (let l = 0; l < depth - 1; l++) {
      const srcAct = forwardRes.activations[l];
      const dstAct = forwardRes.activations[l + 1];
      const { weight, wShape } = model.hidden[l + 1];
      const dstDim = wShape[0];
      const srcDim = wShape[1];

      // Find top active source & destination neurons (always including selectedNeuron!)
      const topSrc = Array.from({ length: srcDim }, (_, i) => [i, srcAct[i]])
        .filter((p) => p[1] > 0)
        .sort((a, b) => b[1] - a[1])
        .slice(0, 24);
      if (selectedLayer === l && selectedNeuron >= 0 && !topSrc.some((p) => p[0] === selectedNeuron)) {
        topSrc.push([selectedNeuron, Math.max(0.15, srcAct[selectedNeuron])]);
      }
      const topDst = Array.from({ length: dstDim }, (_, i) => [i, dstAct[i]])
        .filter((p) => p[1] > 0)
        .sort((a, b) => b[1] - a[1])
        .slice(0, 24);
      if (selectedLayer === l + 1 && selectedNeuron >= 0 && !topDst.some((p) => p[0] === selectedNeuron)) {
        topDst.push([selectedNeuron, Math.max(0.15, dstAct[selectedNeuron])]);
      }

      const links = [];
      for (const [sIdx, sVal] of topSrc) {
        for (const [dIdx] of topDst) {
          const wVal = weight[dIdx * srcDim + sIdx];
          const sig = sVal * wVal;
          const isSel =
            (selectedLayer === l && selectedNeuron === sIdx) ||
            (selectedLayer === l + 1 && selectedNeuron === dIdx);
          if (Math.abs(sig) > 0.05 || (isSel && Math.abs(wVal) > 0.08)) {
            links.push([sIdx, dIdx, sig, isSel]);
          }
        }
      }
      links.sort((a, b) => (b[3] ? 1 : 0) - (a[3] ? 1 : 0) || Math.abs(b[2]) - Math.abs(a[2]));
      const chosen = links.slice(0, 64);
      const maxSig = chosen.length ? Math.max(0.2, ...chosen.map((c) => Math.abs(c[2]))) : 1;

      for (const [sIdx, dIdx, sig, isSel] of chosen) {
        const norm = clamp(Math.abs(sig) / maxSig, 0.12, 1);
        const p0 = layerTileCenters[l][sIdx];
        const p1 = layerTileCenters[l + 1][dIdx];
        const col =
          sig >= 0
            ? `rgba(250, 176, 45, ${isSel ? 0.85 : 0.08 + 0.30 * norm})`
            : `rgba(56, 189, 248, ${isSel ? 0.78 : 0.06 + 0.22 * norm})`;
        drawCurve(p0.x, p0.y, p1.x, p1.y, col, isSel ? 2.0 : 0.55 + 1.15 * norm);
      }
    }

    // Last hidden layer -> Output digits (0..9)
    const lastL = depth - 1;
    const lastAct = forwardRes.activations[lastL];
    const { weight: ow, wShape: oShape } = model.output;
    const lastW = oShape[1];
    const outLinks = [];
    for (let d = 0; d < 10; d++) {
      const rowOff = d * lastW;
      for (let i = 0; i < lastW; i++) {
        if (lastAct[i] <= 0) continue;
        const sig = lastAct[i] * ow[rowOff + i];
        if (sig > 0.1) outLinks.push([i, d, sig]);
      }
    }
    outLinks.sort((a, b) => b[2] - a[2]);
    const topOut = outLinks.slice(0, 52);
    const maxOut = topOut.length ? topOut[0][2] : 1;
    for (const [nIdx, d, sig] of topOut) {
      const norm = sig / maxOut;
      const p0 = layerTileCenters[lastL][nIdx];
      const p1 = outCenters[d];
      const isPred = d === forwardRes.pred;
      const alpha = isPred ? 0.14 + 0.52 * norm : 0.05 + 0.16 * norm;
      const col = isPred ? `rgba(250, 204, 21, ${alpha})` : `rgba(148, 163, 184, ${alpha})`;
      drawCurve(p0.x, p0.y, p1.x, p1.y, col, isPred ? 0.8 + 1.6 * norm : 0.6);
    }

    // 3. Draw Hidden Layer Grids on top of ribbons
    for (const lay of layerLayouts) {
      const { l, width, cell, bx, by, boxW, boxH, order } = lay;
      const act = forwardRes.activations[l];
      const ablated = ablatedByLayer ? ablatedByLayer[l] : null;
      let maxA = 1e-6;
      let activeN = 0;
      for (let i = 0; i < width; i++) {
        if (act[i] > maxA) maxA = act[i];
        if (act[i] > 1e-4) activeN++;
      }

      // Layer frame
      ctx.fillStyle = "rgba(15, 23, 42, 0.92)";
      ctx.fillRect(bx - 4, by - 4, boxW + 8, boxH + 8);
      ctx.strokeStyle = l === selectedLayer ? "#F97316" : "#334155";
      ctx.lineWidth = l === selectedLayer ? 1.8 : 1.0;
      ctx.strokeRect(bx - 4, by - 4, boxW + 8, boxH + 8);

      // Draw each neuron tile
      const padTile = cell > 9 ? 1.2 : 0.7;
      for (let pos = 0; pos < width; pos++) {
        const nIdx = order[pos];
        const tile = layerTileCenters[l][nIdx];
        const v = act[nIdx];
        const isSel = l === selectedLayer && nIdx === selectedNeuron;
        const isHov = this.hovered && this.hovered.layerIndex === l && this.hovered.neuronIndex === nIdx;
        const isAbl = ablated && ablated.has(nIdx);

        if (isAbl) {
          ctx.fillStyle = "#450A0A";
        } else if (v <= 1e-4) {
          ctx.fillStyle = "#111A2E";
        } else {
          const t = clamp(v / (maxA * 0.88), 0, 1);
          const [rC, gC, bC] = starGlowRGB(t);
          ctx.fillStyle = `rgb(${rC},${gC},${bC})`;
        }

        const sz = cell - padTile * 2;
        ctx.fillRect(tile.rx + padTile, tile.ry + padTile, sz, sz);

        if (isAbl) {
          ctx.strokeStyle = "#EF4444";
          ctx.lineWidth = 1;
          ctx.strokeRect(tile.rx + padTile, tile.ry + padTile, sz, sz);
        } else if (isSel || isHov) {
          ctx.strokeStyle = "#FFFFFF";
          ctx.lineWidth = isSel ? 2.0 : 1.4;
          ctx.strokeRect(tile.rx + 0.5, tile.ry + 0.5, cell - 1, cell - 1);
        }

        this.hitBoxes.push({
          layerIndex: l,
          neuronIndex: nIdx,
          x: tile.rx,
          y: tile.ry,
          size: cell,
        });
      }

      // Labels above and below each layer
      const m = analysis.layers[l].metrics;
      ctx.textAlign = "center";
      ctx.font = "700 11.5px 'Inter', sans-serif";
      ctx.fillStyle = l === selectedLayer ? "#FDBA74" : "#E2E8F0";
      ctx.fillText(`LAYER ${l + 1} (${width})`, bx + boxW * 0.5, padY - 16);

      ctx.font = "500 10px 'JetBrains Mono', monospace";
      ctx.fillStyle = "#94A3B8";
      ctx.fillText(
        `${activeN}/${width} firing (${Math.round((activeN / width) * 100)}%)`,
        bx + boxW * 0.5,
        by + boxH + 18
      );
      ctx.fillStyle = "#64748B";
      const rankTxt = m.effective_rank != null ? `Rank ${m.effective_rank.toFixed(1)}` : "";
      const tauTxt = m.tau_05_residual != null ? `τ₀.₅ ${m.tau_05_residual.toFixed(2)}` : "";
      ctx.fillText([tauTxt, rankTxt].filter(Boolean).join(" · "), bx + boxW * 0.5, by + boxH + 32);
    }

    // 4. Draw Output Digits (0..9) column
    ctx.textAlign = "center";
    ctx.font = "700 11.5px 'Inter', sans-serif";
    ctx.fillStyle = "#E2E8F0";
    ctx.fillText("PREDICTION", outColX, padY - 16);

    for (let d = 0; d < 10; d++) {
      const p = forwardRes.probs[d];
      const cy = outCenters[d].y;
      const isPred = d === forwardRes.pred;
      const pillW = Math.min(82, colGap * 0.72);
      const pillH = Math.min(24, outStep - 4);
      const px = outColX - pillW * 0.5;
      const py = cy - pillH * 0.5;

      ctx.fillStyle = isPred ? "rgba(249, 115, 22, 0.22)" : "rgba(15, 23, 42, 0.9)";
      ctx.fillRect(px, py, pillW, pillH);

      // Probability fill bar
      ctx.fillStyle = isPred ? "#F97316" : "rgba(56, 189, 248, 0.45)";
      ctx.fillRect(px, py, pillW * p, pillH);

      ctx.strokeStyle = isPred ? "#FACC15" : "#334155";
      ctx.lineWidth = isPred ? 1.5 : 0.8;
      ctx.strokeRect(px, py, pillW, pillH);

      ctx.font = isPred ? "700 11px 'JetBrains Mono', monospace" : "500 10.5px 'JetBrains Mono', monospace";
      ctx.fillStyle = isPred ? "#FFFFFF" : "#CBD5E1";
      ctx.textAlign = "left";
      ctx.fillText(String(d), px + 7, cy + 4);
      ctx.textAlign = "right";
      ctx.fillText(`${(p * 100).toFixed(p >= 0.1 ? 0 : 1)}%`, px + pillW - 6, cy + 4);
    }
  }
}

// =============================================================================
// 4. SERIATED CORRELATION MATRIX RENDERER
// =============================================================================

export class CorrelationMatrixRenderer {
  constructor(canvas, callbacks = {}) {
    this.canvas = canvas;
    this.onHover = callbacks.onHover || (() => {});
    this.onSelect = callbacks.onSelect || (() => {});
    this.lastState = null;
    this.matRect = null;
    this.bindEvents();
  }

  bindEvents() {
    this.canvas.addEventListener("pointermove", (e) => {
      if (!this.lastState || !this.matRect) return;
      const rect = this.canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      const { x, y, size } = this.matRect;
      if (mx >= x && mx <= x + size && my >= y && my <= y + size) {
        const { order, corrSlice, width } = this.lastState;
        const rPos = Math.min(width - 1, Math.floor(((my - y) / size) * width));
        const cPos = Math.min(width - 1, Math.floor(((mx - x) / size) * width));
        const u = order[rPos];
        const v = order[cPos];
        const rVal = u === v ? 1.0 : corrSlice[pairIndex(u, v, width)] / 32767.0;
        this.canvas.style.cursor = "crosshair";
        this.onHover({ u, v, r: rVal }, e.clientX, e.clientY);
      } else {
        this.canvas.style.cursor = "default";
        this.onHover(null, 0, 0);
      }
    });

    this.canvas.addEventListener("pointerdown", (e) => {
      if (!this.lastState || !this.matRect) return;
      const rect = this.canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      const { x, y, size } = this.matRect;
      if (mx >= x && mx <= x + size && my >= y && my <= y + size) {
        const { order, width } = this.lastState;
        const rPos = Math.min(width - 1, Math.floor(((my - y) / size) * width));
        this.onSelect(order[rPos]);
      }
    });

    this.canvas.addEventListener("pointerleave", () => this.onHover(null, 0, 0));
  }

  render(state) {
    this.lastState = state;
    const { ctx, w, h } = setupHiDPICanvas(this.canvas);
    const { corrSlice, width, order, liveAct, selectedNeuron } = state;

    ctx.fillStyle = "#080E1E";
    ctx.fillRect(0, 0, w, h);

    const padTop = 22;
    const padLeft = 22;
    const padRight = 32;
    const padBottom = 16;
    const size = Math.max(40, Math.min(w - padLeft - padRight, h - padTop - padBottom));
    const ox = Math.floor((w - size - padRight + padLeft) * 0.5);
    const oy = Math.floor((h - size + padTop - padBottom) * 0.5);
    this.matRect = { x: ox, y: oy, size };

    // Build offscreen W×W pixel image
    const off = document.createElement("canvas");
    off.width = width;
    off.height = width;
    const octx = off.getContext("2d");
    const img = octx.createImageData(width, width);
    const d = img.data;

    for (let r = 0; r < width; r++) {
      const u = order[r];
      for (let c = 0; c < width; c++) {
        const v = order[c];
        const corrVal = u === v ? 1.0 : corrSlice[pairIndex(u, v, width)] / 32767.0;
        const [rc, gc, bc] = rdbuRGB(corrVal / 0.85, false);
        const p = (r * width + c) * 4;
        d[p] = rc;
        d[p + 1] = gc;
        d[p + 2] = bc;
        d[p + 3] = 255;
      }
    }
    octx.putImageData(img, 0, 0);

    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(off, ox, oy, size, size);
    ctx.strokeStyle = "#334155";
    ctx.lineWidth = 1;
    ctx.strokeRect(ox, oy, size, size);

    // Live firing ticks along top & left margins!
    let maxA = 1e-6;
    for (let i = 0; i < width; i++) if (liveAct[i] > maxA) maxA = liveAct[i];
    const step = size / width;

    for (let pos = 0; pos < width; pos++) {
      const nIdx = order[pos];
      const act = liveAct[nIdx];
      if (act > 1e-4) {
        const t = clamp(act / maxA, 0.2, 1);
        const [rc, gc, bc] = starGlowRGB(t);
        ctx.fillStyle = `rgb(${rc},${gc},${bc})`;
        // Top strip
        ctx.fillRect(ox + pos * step, oy - 9, Math.max(1.2, step), 6);
        // Left strip
        ctx.fillRect(ox - 9, oy + pos * step, 6, Math.max(1.2, step));
      }
      if (nIdx === selectedNeuron) {
        ctx.strokeStyle = "rgba(255, 255, 255, 0.78)";
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.moveTo(ox, oy + (pos + 0.5) * step);
        ctx.lineTo(ox + size, oy + (pos + 0.5) * step);
        ctx.moveTo(ox + (pos + 0.5) * step, oy);
        ctx.lineTo(ox + (pos + 0.5) * step, oy + size);
        ctx.stroke();
      }
    }

    // Mini RdBu_r colorbar on right
    const cbX = ox + size + 10;
    const cbW = 8;
    const grad = ctx.createLinearGradient(0, oy, 0, oy + size);
    grad.addColorStop(0, "rgb(198, 34, 58)");
    grad.addColorStop(0.5, "rgb(241, 245, 249)");
    grad.addColorStop(1, "rgb(22, 92, 178)");
    ctx.fillStyle = grad;
    ctx.fillRect(cbX, oy, cbW, size);
    ctx.font = "500 9px 'JetBrains Mono', monospace";
    ctx.fillStyle = "#94A3B8";
    ctx.textAlign = "left";
    ctx.fillText("+0.85", cbX - 2, oy - 4);
    ctx.fillText("-0.85", cbX - 2, oy + size + 10);
  }
}

// =============================================================================
// 5. INTERACTIVE PERCOLATION CURVE f_max(τ) RENDERER
// =============================================================================

export class PercolationChartRenderer {
  constructor(canvas, callbacks = {}) {
    this.canvas = canvas;
    this.onChangeTau = callbacks.onChangeTau || (() => {});
    this.dragging = false;
    this.plotRect = null;
    this.bindEvents();
  }

  bindEvents() {
    const updateFromClientX = (clientX) => {
      if (!this.plotRect) return;
      const rect = this.canvas.getBoundingClientRect();
      const mx = clientX - rect.left;
      const raw = (mx - this.plotRect.x) / this.plotRect.w;
      const tau = Math.round(clamp(raw, 0, 0.95) * 100) / 100;
      this.onChangeTau(tau);
    };

    this.canvas.addEventListener("pointerdown", (e) => {
      this.dragging = true;
      this.canvas.setPointerCapture(e.pointerId);
      updateFromClientX(e.clientX);
    });
    this.canvas.addEventListener("pointermove", (e) => {
      if (this.dragging) updateFromClientX(e.clientX);
    });
    this.canvas.addEventListener("pointerup", (e) => {
      this.dragging = false;
      if (this.canvas.hasPointerCapture(e.pointerId)) {
        this.canvas.releasePointerCapture(e.pointerId);
      }
    });
  }

  render(state) {
    const { ctx, w, h } = setupHiDPICanvas(this.canvas);
    const { percolation, predDigit, threshold, pinnedDigit } = state;

    ctx.fillStyle = "#080E1E";
    ctx.fillRect(0, 0, w, h);

    const padL = 42;
    const padR = 16;
    const padT = 18;
    const padB = 30;
    const pw = Math.max(40, w - padL - padR);
    const ph = Math.max(40, h - padT - padB);
    this.plotRect = { x: padL, y: padT, w: pw, h: ph };

    const xOf = (t) => padL + t * pw;
    const yOf = (f) => padT + (1 - f) * ph;

    // Grid lines
    ctx.strokeStyle = "rgba(51, 65, 85, 0.45)";
    ctx.lineWidth = 1;
    ctx.font = "500 9.5px 'JetBrains Mono', monospace";
    ctx.fillStyle = "#64748B";
    for (let v = 0; v <= 1.001; v += 0.25) {
      const yy = yOf(v);
      ctx.beginPath();
      ctx.moveTo(padL, yy);
      ctx.lineTo(padL + pw, yy);
      ctx.stroke();
      ctx.textAlign = "right";
      ctx.fillText(`${Math.round(v * 100)}%`, padL - 6, yy + 3);
    }
    for (let t = 0; t <= 1.001; t += 0.2) {
      const xx = xOf(t);
      ctx.beginPath();
      ctx.moveTo(xx, padT);
      ctx.lineTo(xx, padT + ph);
      ctx.stroke();
      ctx.textAlign = "center";
      ctx.fillText(t.toFixed(1), xx, padT + ph + 14);
    }

    // Half-component reference line (50%)
    ctx.save();
    ctx.setLineDash([3, 4]);
    ctx.strokeStyle = "rgba(148, 163, 184, 0.45)";
    ctx.beginPath();
    ctx.moveTo(padL, yOf(0.5));
    ctx.lineTo(padL + pw, yOf(0.5));
    ctx.stroke();
    ctx.restore();

    const taus = percolation.taus;
    const plotLine = (arr, color, lw, dashed = false) => {
      ctx.save();
      if (dashed) ctx.setLineDash([4, 3]);
      ctx.strokeStyle = color;
      ctx.lineWidth = lw;
      ctx.beginPath();
      for (let i = 0; i < taus.length; i++) {
        const px = xOf(taus[i]);
        const py = yOf(arr[i]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.restore();
    };

    // 1. All 10 digit curves in subtle slate
    const focusDigit = pinnedDigit >= 0 ? pinnedDigit : predDigit;
    for (let d = 0; d < 10; d++) {
      if (d === focusDigit) continue;
      plotLine(percolation.per_digit_width[d], "rgba(148, 163, 184, 0.24)", 1.15);
    }

    // 2. Shuffle null curve
    plotLine(percolation.shuffle_null_width, "#64748B", 1.5, true);

    // 3. Global Class-Residual curve (width-normalized)
    plotLine(percolation.class_residual_width, "#38BDF8", 2.0);

    // 4. Focused / Predicted Digit curve
    const digCol = DIGIT_COLORS[focusDigit] || "#F97316";
    plotLine(percolation.per_digit_width[focusDigit], digCol, 2.7);

    // 5. 200-image pooled control diamond at tau = 0.5
    if (percolation.pooled_200_control_05 != null) {
      const dx = xOf(0.5);
      const dy = yOf(percolation.pooled_200_control_05);
      ctx.fillStyle = "#F8FAFC";
      ctx.beginPath();
      ctx.moveTo(dx, dy - 5);
      ctx.lineTo(dx + 5, dy);
      ctx.lineTo(dx, dy + 5);
      ctx.lineTo(dx - 5, dy);
      ctx.closePath();
      ctx.fill();
    }

    // 6. Interactive vertical tau cursor
    const cx = xOf(threshold);
    ctx.strokeStyle = "#FACC15";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(cx, padT);
    ctx.lineTo(cx, padT + ph);
    ctx.stroke();

    ctx.fillStyle = "#FACC15";
    ctx.font = "700 9.5px 'JetBrains Mono', monospace";
    ctx.textAlign = threshold > 0.78 ? "right" : "left";
    ctx.fillText(`τ=${threshold.toFixed(2)}`, cx + (threshold > 0.78 ? -5 : 5), padT + 11);

    // Compact legend at bottom-left
    const lx = padL + 8;
    let ly = padT + ph - 38;
    ctx.font = "600 9.5px 'Inter', sans-serif";
    ctx.textAlign = "left";
    const items = [
      { c: digCol, lbl: `Digit ${focusDigit}` },
      { c: "#38BDF8", lbl: "Class-Residual" },
      { c: "#64748B", lbl: "Shuffle Null" },
    ];
    for (const it of items) {
      ctx.fillStyle = it.c;
      ctx.fillRect(lx, ly - 5, 10, 3);
      ctx.fillStyle = "#CBD5E1";
      ctx.fillText(it.lbl, lx + 14, ly);
      ly += 13;
    }

    ctx.fillStyle = "#94A3B8";
    ctx.font = "500 9.5px 'Inter', sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("Correlation threshold τ  (drag to scrub)", padL + pw * 0.5, h - 4);
  }
}

// =============================================================================
// 6. DIGIT SELECTIVITY & LIVE FIRING BARCODE (FIGURE 2B LIVE)
// =============================================================================

export class SelectivityBarcodeRenderer {
  constructor(canvas, callbacks = {}) {
    this.canvas = canvas;
    this.onSelect = callbacks.onSelect || (() => {});
    this.onHover = callbacks.onHover || (() => {});
    this.barRect = null;
    this.lastState = null;
    this.bindEvents();
  }

  bindEvents() {
    this.canvas.addEventListener("pointermove", (e) => {
      if (!this.lastState || !this.barRect) return;
      const rect = this.canvas.getBoundingClientRect();
      const my = e.clientY - rect.top;
      const mx = e.clientX - rect.left;
      const { y, h, x, totalW } = this.barRect;
      if (mx >= x && mx <= x + totalW && my >= y && my <= y + h) {
        const { selectivityOrder } = this.lastState;
        const row = clamp(Math.floor(((my - y) / h) * selectivityOrder.length), 0, selectivityOrder.length - 1);
        this.canvas.style.cursor = "pointer";
        this.onHover(selectivityOrder[row], e.clientX, e.clientY);
      } else {
        this.canvas.style.cursor = "default";
        this.onHover(-1, 0, 0);
      }
    });

    this.canvas.addEventListener("pointerdown", (e) => {
      if (!this.lastState || !this.barRect) return;
      const rect = this.canvas.getBoundingClientRect();
      const my = e.clientY - rect.top;
      const { y, h } = this.barRect;
      if (my >= y && my <= y + h) {
        const { selectivityOrder } = this.lastState;
        const row = clamp(Math.floor(((my - y) / h) * selectivityOrder.length), 0, selectivityOrder.length - 1);
        this.onSelect(selectivityOrder[row]);
      }
    });

    this.canvas.addEventListener("pointerleave", () => this.onHover(-1, 0, 0));
  }

  render(state) {
    this.lastState = state;
    const { ctx, w, h } = setupHiDPICanvas(this.canvas);
    const { meanProf, selectivityOrder, giantParticipation, liveAct, selectedNeuron, predDigit } = state;

    ctx.fillStyle = "#080E1E";
    ctx.fillRect(0, 0, w, h);

    const N = selectivityOrder.length;
    const padL = 28;
    const padT = 22;
    const padB = 22;
    const padR = 12;
    const availW = Math.max(80, w - padL - padR);
    const barH = Math.max(60, h - padT - padB);

    const liveColW = 24;
    const gcColW = 18;
    const gap = 8;
    const mainW = Math.max(50, availW - liveColW - gcColW - gap * 2);
    this.barRect = { x: padL, y: padT, h: barH, totalW: availW };

    // Draw W×10 selectivity heatmap via offscreen image
    const off = document.createElement("canvas");
    off.width = 10;
    off.height = N;
    const octx = off.getContext("2d");
    const img = octx.createImageData(10, N);
    const d = img.data;

    for (let row = 0; row < N; row++) {
      const nIdx = selectivityOrder[row];
      const prof = meanProf[nIdx];
      let rMax = 0;
      for (let dig = 0; dig < 10; dig++) if (prof[dig] > rMax) rMax = prof[dig];
      const inv = rMax > 1e-6 ? 1.0 / rMax : 0;
      for (let dig = 0; dig < 10; dig++) {
        const [rc, gc, bc] = infernoRGB(prof[dig] * inv);
        const p = (row * 10 + dig) * 4;
        d[p] = rc;
        d[p + 1] = gc;
        d[p + 2] = bc;
        d[p + 3] = 255;
      }
    }
    octx.putImageData(img, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(off, padL, padT, mainW, barH);
    ctx.strokeStyle = "#334155";
    ctx.lineWidth = 1;
    ctx.strokeRect(padL, padT, mainW, barH);

    // Highlight predicted digit column subtly
    const colW = mainW / 10;
    ctx.strokeStyle = "rgba(250, 204, 21, 0.55)";
    ctx.lineWidth = 1.2;
    ctx.strokeRect(padL + predDigit * colW, padT, colW, barH);

    // Column 2: # Digits in Giant Component (0..10)
    const gcX = padL + mainW + gap;
    const rowH = barH / N;
    for (let row = 0; row < N; row++) {
      const nIdx = selectivityOrder[row];
      const [rc, gc, bc] = viridisRGB(giantParticipation[nIdx] / 10.0);
      ctx.fillStyle = `rgb(${rc},${gc},${bc})`;
      ctx.fillRect(gcX, padT + row * rowH, gcColW, Math.max(1, rowH + 0.3));
    }
    ctx.strokeStyle = "#334155";
    ctx.strokeRect(gcX, padT, gcColW, barH);

    // Column 3: LIVE firing intensity on the user's current input image!
    const liveX = gcX + gcColW + gap;
    ctx.fillStyle = "#0F172A";
    ctx.fillRect(liveX, padT, liveColW, barH);
    let maxL = 1e-6;
    for (let i = 0; i < N; i++) if (liveAct[i] > maxL) maxL = liveAct[i];

    for (let row = 0; row < N; row++) {
      const nIdx = selectivityOrder[row];
      const val = liveAct[nIdx];
      if (val > 1e-4) {
        const t = clamp(val / maxL, 0.15, 1);
        const [rc, gc, bc] = starGlowRGB(t);
        ctx.fillStyle = `rgb(${rc},${gc},${bc})`;
        ctx.fillRect(liveX + 1, padT + row * rowH, (liveColW - 2) * t, Math.max(1.3, rowH + 0.3));
      }
      if (nIdx === selectedNeuron) {
        ctx.strokeStyle = "#FFFFFF";
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.moveTo(padL, padT + (row + 0.5) * rowH);
        ctx.lineTo(liveX + liveColW, padT + (row + 0.5) * rowH);
        ctx.stroke();
      }
    }
    ctx.strokeStyle = "#F97316";
    ctx.lineWidth = 1;
    ctx.strokeRect(liveX, padT, liveColW, barH);

    // Labels
    ctx.font = "600 9.5px 'JetBrains Mono', monospace";
    ctx.textAlign = "center";
    for (let dig = 0; dig < 10; dig++) {
      ctx.fillStyle = dig === predDigit ? "#FACC15" : "#94A3B8";
      ctx.fillText(String(dig), padL + (dig + 0.5) * colW, padT + barH + 14);
    }
    ctx.fillStyle = "#34D399";
    ctx.fillText("GC", gcX + gcColW * 0.5, padT - 7);
    ctx.fillStyle = "#FDBA74";
    ctx.fillText("LIVE", liveX + liveColW * 0.5, padT - 7);
    ctx.fillStyle = "#94A3B8";
    ctx.textAlign = "left";
    ctx.fillText("MNIST Digit Class Preference", padL, padT - 7);

    // Y ticks
    ctx.textAlign = "right";
    ctx.fillStyle = "#64748B";
    ctx.fillText("0", padL - 5, padT + 8);
    ctx.fillText(String(Math.floor(N / 2)), padL - 5, padT + barH * 0.5 + 3);
    ctx.fillText(String(N), padL - 5, padT + barH);
  }
}
