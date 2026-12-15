/**
 * Clean 3D Neural Network Chunk Renderer (Three.js r170)
 *
 * Renders the trained 4-layer MNIST MLP as a sculptural 3D floating artifact:
 *   Input (28×28 relief) → L1 (16×16) → L2 (16×16) → L3 (16×16) → L4 (16×16) → Output (0–9)
 * with smooth spring-interpolated 3D voxel extrusions, whole-network co-firing bonds
 * across ALL 1,024 hidden neurons (within-layer, adjacent-layer, and skip-layer arcs
 * controlled live by threshold τ), and hover/click raycasting to spotlight any neuron's
 * cross-layer functional neighborhood.
 */

import * as THREE from "./vendor/three.module.min.js";
import { getWholeNeuronBonds } from "./engine.js?v=7";

const SLAB_X = [-7.8, -4.1, -1.1, 1.9, 4.9, 8.1]; // Input, L1, L2, L3, L4, Output
const INPUT_SIZE = 4.7;
const HIDDEN_SIZE = 4.35;
const OUTPUT_HEIGHT = 4.4;

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function lerp(a, b, t) {
  return a + (b - a) * t;
}

/**
 * Refined studio glow ramp: obsidian slate -> deep amber -> molten gold -> warm ivory white
 */
function activationColorRGB(t, isOutput = false) {
  t = clamp(t, 0, 1);
  if (t <= 0.005) {
    return [0.08, 0.11, 0.18];
  }
  const stops = isOutput
    ? [
        [0.10, 0.14, 0.24],
        [0.24, 0.56, 0.88],
        [0.98, 0.60, 0.16],
        [1.35, 1.12, 0.55],
        [1.55, 1.48, 1.32],
      ]
    : [
        [0.10, 0.13, 0.21],
        [0.65, 0.24, 0.16],
        [1.08, 0.48, 0.12],
        [1.32, 0.88, 0.22],
        [1.55, 1.42, 1.12],
      ];
  const s = t * (stops.length - 1);
  const idx = Math.min(stops.length - 2, Math.floor(s));
  const f = s - idx;
  const c0 = stops[idx];
  const c1 = stops[idx + 1];
  return [lerp(c0[0], c1[0], f), lerp(c0[1], c1[1], f), lerp(c0[2], c1[2], f)];
}

/**
 * Crisp offscreen-canvas texture sprite for minimal 3D floating labels.
 */
function makeLabelSprite(text, { color = "#94A3B8", fontSize = 36, scale = 0.62, align = "center" } = {}) {
  const canvas = document.createElement("canvas");
  canvas.width = 512;
  canvas.height = 96;
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.font = `600 ${fontSize}px 'JetBrains Mono', ui-monospace, monospace`;
  ctx.fillStyle = color;
  ctx.textAlign = align;
  ctx.textBaseline = "middle";
  const x = align === "left" ? 16 : align === "right" ? 496 : 256;
  ctx.fillText(text, x, 48);

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.minFilter = THREE.LinearFilter;
  const mat = new THREE.SpriteMaterial({ map: tex, transparent: true, depthWrite: false, opacity: 0.86 });
  const sprite = new THREE.Sprite(mat);
  sprite.scale.set(scale * (512 / 96), scale, 1);
  return sprite;
}

export class NeuralChunk3D {
  constructor(container, callbacks = {}) {
    this.container = container;
    this.onHoverNeuron = callbacks.onHoverNeuron || (() => {});
    this.onSelectNeuron = callbacks.onSelectNeuron || (() => {});

    // Scene & Renderer
    this.scene = new THREE.Scene();
    this.scene.fog = new THREE.FogExp2(0x050810, 0.0155);

    this.camera = new THREE.PerspectiveCamera(36, 1, 0.1, 160);
    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: true,
      powerPreference: "high-performance",
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.16;
    this.container.appendChild(this.renderer.domElement);

    // Smooth damped spherical orbit state
    this.defaultOrbit = { theta: 0.46, phi: 1.25, radius: 20.8, tx: 0.35, ty: -0.15, tz: 0 };
    this.orbit = { ...this.defaultOrbit };
    this.targetOrbit = { ...this.defaultOrbit };
    this.pointer = { down: false, button: 0, moved: false, lastX: 0, lastY: 0 };
    this.userInteractedAt = 0;

    // Model & live data state
    this.model = null;
    this.analysis = null;
    this.wholeGraph = null; // analyzeWholeNetworkGraph output across all 1,024 hidden neurons
    this.showBonds = true;
    this.tau = 0.50;
    this.predDigit = 0;

    // Target vs smoothly interpolated visual arrays
    this.targetInput = new Float32Array(784);
    this.dispInput = new Float32Array(784);
    this.targetHidden = [
      new Float32Array(256),
      new Float32Array(256),
      new Float32Array(256),
      new Float32Array(256),
    ];
    this.dispHidden = [
      new Float32Array(256),
      new Float32Array(256),
      new Float32Array(256),
      new Float32Array(256),
    ];
    this.hiddenNormMax = [1, 1, 1, 1];
    this.dispActiveGate = new Float32Array(1024); // smooth per-neuron τ-connectivity active gate
    this.targetOutput = new Float32Array(10);
    this.dispOutput = new Float32Array(10);

    // Coordinate tables in 3D world space for edges & raycasting
    this.inputPos = new Array(784);
    this.hiddenPos = [[], [], [], []];       // [layer][neuronIdx] -> Vector3
    this.hiddenInvOrder = [[], [], [], []];  // [layer][instanceId] -> neuronIdx
    this.outputPos = new Array(10);

    // Hover & pinned focus state
    this.raycaster = new THREE.Raycaster();
    this.mouseNDC = new THREE.Vector2(-99, -99);
    this.hovered = null;  // { layer: 0..3 | 'out', index }
    this.pinned = null;
    this.focusedPeers = null; // Set<number> of global neuron IDs bonded to focus

    this.tmpDummy = new THREE.Object3D();
    this.tmpColor = new THREE.Color();

    this.setupLighting();
    this.setupBackdropGrid();
    this.buildChunkGeometry();
    this.buildLineSystems();
    this.bindEvents();
    this.resize();
    this.startLoop();
  }

  setupLighting() {
    const hemi = new THREE.HemisphereLight(0xcbdcff, 0x0f172a, 0.92);
    this.scene.add(hemi);

    const key = new THREE.DirectionalLight(0xfff4e6, 1.35);
    key.position.set(10, 14, 15);
    this.scene.add(key);

    const rim = new THREE.DirectionalLight(0x60a5fa, 0.72);
    rim.position.set(-14, 7, -11);
    this.scene.add(rim);

    const under = new THREE.DirectionalLight(0xf97316, 0.25);
    under.position.set(0, -10, 6);
    this.scene.add(under);
  }

  setupBackdropGrid() {
    const grid = new THREE.GridHelper(34, 34, 0x1e293b, 0x0f172a);
    grid.position.y = -3.35;
    grid.material.transparent = true;
    grid.material.opacity = 0.24;
    this.scene.add(grid);
  }

  buildChunkGeometry() {
    this.chunkGroup = new THREE.Group();
    this.scene.add(this.chunkGroup);

    const slabMat = new THREE.MeshPhysicalMaterial({
      color: 0x0b1222,
      roughness: 0.28,
      metalness: 0.1,
      transparent: true,
      opacity: 0.42,
      depthWrite: false,
    });
    const edgeMat = new THREE.LineBasicMaterial({
      color: 0x334155,
      transparent: true,
      opacity: 0.48,
    });

    const addGlassSlab = (x, w, h, label) => {
      const geo = new THREE.BoxGeometry(0.08, h + 0.34, w + 0.34);
      const plate = new THREE.Mesh(geo, slabMat);
      plate.position.set(x - 0.06, 0, 0);
      this.chunkGroup.add(plate);

      const edges = new THREE.LineSegments(new THREE.EdgesGeometry(geo), edgeMat);
      edges.position.copy(plate.position);
      this.chunkGroup.add(edges);

      if (label) {
        const sp = makeLabelSprite(label, { color: "#7C8DA6", fontSize: 32, scale: 0.44 });
        sp.position.set(x, -(h * 0.5 + 0.62), 0);
        this.chunkGroup.add(sp);
      }
    };

    const cubeMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      roughness: 0.32,
      metalness: 0.14,
    });

    // 1. Input 28×28 Slab (784 instanced micro-voxels)
    addGlassSlab(SLAB_X[0], INPUT_SIZE, INPUT_SIZE, "INPUT · 28×28");
    const inStep = INPUT_SIZE / 28;
    const inGeo = new THREE.BoxGeometry(1.0, inStep * 0.84, inStep * 0.84);
    this.inputMesh = new THREE.InstancedMesh(inGeo, cubeMat, 784);
    for (let r = 0; r < 28; r++) {
      for (let c = 0; c < 28; c++) {
        const idx = r * 28 + c;
        const y = (13.5 - r) * inStep;
        // Facing +X from (+X, +Z) camera: left-to-right runs from +Z to -Z so digits read un-mirrored
        const z = (13.5 - c) * inStep;
        this.inputPos[idx] = new THREE.Vector3(SLAB_X[0], y, z);
        this.tmpDummy.position.set(SLAB_X[0] + 0.04, y, z);
        this.tmpDummy.scale.set(0.06, 1, 1);
        this.tmpDummy.updateMatrix();
        this.inputMesh.setMatrixAt(idx, this.tmpDummy.matrix);
        this.tmpColor.setRGB(0.07, 0.09, 0.15);
        this.inputMesh.setColorAt(idx, this.tmpColor);
      }
    }
    this.inputMesh.instanceMatrix.needsUpdate = true;
    this.inputMesh.instanceColor.needsUpdate = true;
    this.chunkGroup.add(this.inputMesh);

    // 2. Four Hidden Layer Slabs (L1..L4, each 16×16 = 256 cubes)
    this.hiddenMeshes = [];
    const hStep = HIDDEN_SIZE / 16;
    const hGeo = new THREE.BoxGeometry(1.0, hStep * 0.78, hStep * 0.78);

    for (let l = 0; l < 4; l++) {
      addGlassSlab(SLAB_X[l + 1], HIDDEN_SIZE, HIDDEN_SIZE, `LAYER ${l + 1} · 256`);
      const mesh = new THREE.InstancedMesh(hGeo, cubeMat, 256);
      mesh.userData = { layerIndex: l };
      this.hiddenPos[l] = new Array(256);
      this.hiddenInvOrder[l] = new Array(256);

      for (let pos = 0; pos < 256; pos++) {
        const r = Math.floor(pos / 16);
        const c = pos % 16;
        const y = (7.5 - r) * hStep;
        const z = (c - 7.5) * hStep;
        this.hiddenPos[l][pos] = new THREE.Vector3(SLAB_X[l + 1], y, z);
        this.hiddenInvOrder[l][pos] = pos;
        this.tmpDummy.position.set(SLAB_X[l + 1] + 0.04, y, z);
        this.tmpDummy.scale.set(0.08, 1, 1);
        this.tmpDummy.updateMatrix();
        mesh.setMatrixAt(pos, this.tmpDummy.matrix);
        this.tmpColor.setRGB(0.08, 0.11, 0.18);
        mesh.setColorAt(pos, this.tmpColor);
      }
      mesh.instanceMatrix.needsUpdate = true;
      mesh.instanceColor.needsUpdate = true;
      this.hiddenMeshes.push(mesh);
      this.chunkGroup.add(mesh);
    }

    // 3. Output Layer (10 vertical crystal bars for digits 0..9)
    addGlassSlab(SLAB_X[5], 0.95, OUTPUT_HEIGHT, "OUTPUT · 0–9");
    const outStep = OUTPUT_HEIGHT / 10;
    const outGeo = new THREE.BoxGeometry(1.0, outStep * 0.68, 0.56);
    this.outputMesh = new THREE.InstancedMesh(outGeo, cubeMat, 10);
    this.outputMesh.userData = { isOutput: true };
    this.outputDigitSprites = [];

    for (let d = 0; d < 10; d++) {
      const y = (4.5 - d) * outStep;
      this.outputPos[d] = new THREE.Vector3(SLAB_X[5], y, 0);
      this.tmpDummy.position.set(SLAB_X[5] + 0.12, y, 0);
      this.tmpDummy.scale.set(0.18, 1, 1);
      this.tmpDummy.updateMatrix();
      this.outputMesh.setMatrixAt(d, this.tmpDummy.matrix);
      this.tmpColor.setRGB(0.10, 0.14, 0.24);
      this.outputMesh.setColorAt(d, this.tmpColor);

      const sp = makeLabelSprite(String(d), { color: "#CBD5E1", fontSize: 44, scale: 0.34, align: "center" });
      sp.position.set(SLAB_X[5] - 0.12, y, 0.72);
      this.outputDigitSprites.push(sp);
      this.chunkGroup.add(sp);
    }
    this.outputMesh.instanceMatrix.needsUpdate = true;
    this.outputMesh.instanceColor.needsUpdate = true;
    this.chunkGroup.add(this.outputMesh);
  }

  buildLineSystems() {
    // Whole-network 3D co-firing bond curves across all 1,024 hidden neurons (L1–L4)
    // Pre-allocated for 60 FPS zero-GC updates: up to 1,100 curved Bezier arcs × 6 segments
    this.maxBondSegs = 6600;
    const bondPos = new Float32Array(this.maxBondSegs * 2 * 3);
    const bondCol = new Float32Array(this.maxBondSegs * 2 * 3);
    const bondGeo = new THREE.BufferGeometry();
    bondGeo.setAttribute("position", new THREE.BufferAttribute(bondPos, 3));
    bondGeo.setAttribute("color", new THREE.BufferAttribute(bondCol, 3));
    bondGeo.setDrawRange(0, 0);
    const bondMat = new THREE.LineBasicMaterial({
      vertexColors: true,
      transparent: true,
      opacity: 0.66,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    this.bondLines = new THREE.LineSegments(bondGeo, bondMat);
    this.chunkGroup.add(this.bondLines);
  }

  /**
   * Bind a newly loaded model & analysis bundle (maps seriation order onto 16×16 3D grids).
   */
  setModelBundle(model, analysis) {
    this.model = model;
    this.analysis = analysis;

    const hStep = HIDDEN_SIZE / 16;
    for (let l = 0; l < 4; l++) {
      const order = analysis.layers[l].seriation_residual;
      for (let gridPos = 0; gridPos < 256; gridPos++) {
        const neuronIdx = order[gridPos];
        const r = Math.floor(gridPos / 16);
        const c = gridPos % 16;
        const y = (7.5 - r) * hStep;
        const z = (c - 7.5) * hStep;
        this.hiddenPos[l][neuronIdx] = new THREE.Vector3(SLAB_X[l + 1], y, z);
        this.hiddenInvOrder[l][gridPos] = neuronIdx;
      }
    }
    this.rebuildBonds();
  }

  setShowBonds(enabled) {
    this.showBonds = enabled;
    this.rebuildBonds();
  }

  setWholeGraph(tau, wholeGraph) {
    this.tau = tau;
    this.wholeGraph = wholeGraph;
    this.rebuildBonds();
  }

  /**
   * Update live activations from forward pass (smoothly animated in render loop).
   */
  updateActivations(pixels255, forwardRes) {
    for (let i = 0; i < 784; i++) {
      this.targetInput[i] = pixels255[i] / 255.0;
    }
    for (let l = 0; l < 4; l++) {
      const act = forwardRes.activations[l];
      let maxA = 1e-4;
      for (let i = 0; i < 256; i++) {
        this.targetHidden[l][i] = act[i];
        if (act[i] > maxA) maxA = act[i];
      }
      this.hiddenNormMax[l] = maxA * 0.88;
    }
    for (let d = 0; d < 10; d++) {
      this.targetOutput[d] = forwardRes.probs[d];
    }
    this.predDigit = forwardRes.pred;

    if (this.showBonds) this.rebuildBonds();
  }

  /**
   * Whole-network 3D co-firing bonds across ALL 1,024 hidden neurons (L1–L4),
   * controlled live by threshold τ (no feedforward weight signals).
   *   - Within-layer  (lu == lv):     crisp cyan-teal arches on each slab
   *   - Adjacent      (|lu - lv|=1):  luminous sky-blue curves between neighboring slabs
   *   - Skip-layer    (|lu - lv|>=2): sculptural violet-indigo vaulted arcs across layers
   *   - Hover/Click any hidden neuron: spotlights all of its co-firing bonds across L1–L4!
   */
  rebuildBonds() {
    const posArr = this.bondLines.geometry.attributes.position.array;
    const colArr = this.bondLines.geometry.attributes.color.array;
    this.focusedPeers = null;

    if (!this.showBonds || !this.analysis || !this.wholeGraph) {
      this.bondLines.geometry.setDrawRange(0, 0);
      return;
    }

    let segCount = 0;
    const STEPS = 6;
    const inGiantAll = this.wholeGraph.inGiantAll;
    const tau = this.tau;

    const pushBondArc = (uGlobal, vGlobal, rVal, bright, spotlight = false) => {
      if (segCount + STEPS >= this.maxBondSegs) return;
      let a = uGlobal;
      let b = vGlobal;
      if ((a >> 8) > (b >> 8)) {
        a = vGlobal;
        b = uGlobal;
      }
      const lu = a >> 8;
      const ui = a & 255;
      const lv = b >> 8;
      const vi = b & 255;
      const diff = lv - lu;

      const p0 = this.hiddenPos[lu][ui];
      const p2 = this.hiddenPos[lv][vi];
      if (!p0 || !p2) return;

      let sx, sy, sz, ex, ey, ez, cx, cy, cz;
      if (diff === 0) {
        // Within-layer arch lifting off front face of slab
        sx = p0.x + 0.14; sy = p0.y; sz = p0.z;
        ex = p2.x + 0.14; ey = p2.y; ez = p2.z;
        const dist = p0.distanceTo(p2);
        cx = p0.x + 0.22 + Math.min(0.56, dist * 0.22);
        cy = (sy + ey) * 0.5;
        cz = (sz + ez) * 0.5;
      } else if (diff === 1) {
        // Adjacent-layer smooth curved bridge with gentle radial separation
        sx = p0.x + 0.16; sy = p0.y; sz = p0.z;
        ex = p2.x - 0.06; ey = p2.y; ez = p2.z;
        const my = (sy + ey) * 0.5;
        const mz = (sz + ez) * 0.5;
        const rad = Math.hypot(my, mz);
        const bow = 0.24;
        cx = (sx + ex) * 0.5;
        cy = my + (rad > 0.12 ? (my / rad) * bow : bow);
        cz = mz + (rad > 0.12 ? (mz / rad) * bow : 0);
      } else {
        // Skip-layer (L1↔L3, L2↔L4, L1↔L4) sculptural vaulted arc around intermediate slabs
        sx = p0.x + 0.16; sy = p0.y; sz = p0.z;
        ex = p2.x - 0.06; ey = p2.y; ez = p2.z;
        const my = (sy + ey) * 0.5;
        const mz = (sz + ez) * 0.5;
        const rad = Math.hypot(my, mz);
        const vault = diff === 2 ? 1.05 : 1.55;
        cx = (sx + ex) * 0.5;
        cy = my + (rad > 0.12 ? (my / rad) * vault : vault);
        cz = mz + (rad > 0.12 ? (mz / rad) * vault : 0);
      }

      const inGiant = inGiantAll[uGlobal] === 1 && inGiantAll[vGlobal] === 1;
      const s = clamp((rVal - tau) / Math.max(0.14, 0.96 - tau), 0.24, 1.0);

      let cr, cg, cb;
      if (diff === 0) {
        // Cyan-teal: within-layer co-firing bond
        cr = (inGiant || spotlight ? 0.12 + 0.16 * s : 0.34) * bright;
        cg = (inGiant || spotlight ? 0.78 + 0.20 * s : 0.52) * bright;
        cb = (inGiant || spotlight ? 0.96 : 0.76) * bright;
      } else if (diff === 1) {
        // Luminous sky-blue / aqua: adjacent-layer co-firing bond
        cr = (inGiant || spotlight ? 0.22 + 0.28 * s : 0.38) * bright;
        cg = (inGiant || spotlight ? 0.62 + 0.30 * s : 0.46) * bright;
        cb = (inGiant || spotlight ? 1.00 : 0.78) * bright;
      } else {
        // Electric violet-indigo: long-range skip-layer co-firing bond
        cr = (inGiant || spotlight ? 0.54 + 0.24 * s : 0.44) * bright;
        cg = (inGiant || spotlight ? 0.34 + 0.24 * s : 0.34) * bright;
        cb = (inGiant || spotlight ? 1.00 : 0.80) * bright;
      }

      let prevX = sx, prevY = sy, prevZ = sz;
      for (let k = 1; k <= STEPS; k++) {
        const t = k / STEPS;
        const it = 1 - t;
        const nx = it * it * sx + 2 * it * t * cx + t * t * ex;
        const ny = it * it * sy + 2 * it * t * cy + t * t * ey;
        const nz = it * it * sz + 2 * it * t * cz + t * t * ez;

        const o = segCount * 6;
        posArr[o] = prevX;
        posArr[o + 1] = prevY;
        posArr[o + 2] = prevZ;
        posArr[o + 3] = nx;
        posArr[o + 4] = ny;
        posArr[o + 5] = nz;

        colArr[o] = cr; colArr[o + 1] = cg; colArr[o + 2] = cb;
        colArr[o + 3] = cr; colArr[o + 4] = cg; colArr[o + 5] = cb;
        segCount++;
        prevX = nx; prevY = ny; prevZ = nz;
      }
    };

    const focus = this.hovered || this.pinned;
    if (focus && focus.layer !== "out") {
      // Spotlight mode: show ALL co-firing bonds (r > tau) of this single neuron across L1..L4
      const uGlobal = (focus.layer << 8) + focus.index;
      const bonds = getWholeNeuronBonds(this.wholeGraph, uGlobal, 180);
      const peers = new Set([uGlobal]);
      for (const [u, v, rVal] of bonds) {
        peers.add(v);
        const lv = v >> 8;
        const vi = v & 255;
        const vAct = this.targetHidden[lv][vi] > 0.05 ? 1.0 : 0.68;
        pushBondArc(u, v, rVal, vAct, true);
      }
      this.focusedPeers = peers;
    } else {
      // Full whole-network view: balanced mix across all 10 layer-pair buckets!
      // Bucket indices: within=[0,4,7,9], adjacent=[1,5,8], skip=[2,6,3]
      const buckets = this.wholeGraph.bucketEdges;
      const RENDER_PLAN = [
        // Within-layer (L1, L2, L3, L4)
        [0, 44], [4, 44], [7, 44], [9, 52],
        // Adjacent-layer (L1↔L2, L2↔L3, L3↔L4)
        [1, 135], [5, 145], [8, 150],
        // Skip-layer (L1↔L3, L2↔L4, L1↔L4)
        [2, 65], [6, 70], [3, 48],
      ];

      for (const [bIdx, maxDraw] of RENDER_PLAN) {
        const edges = buckets[bIdx];
        if (!edges || edges.length === 0) continue;

        const ranked = new Array(edges.length);
        for (let k = 0; k < edges.length; k++) {
          const e = edges[k];
          const u = e[0], v = e[1], rVal = e[2];
          const fU = this.targetHidden[u >> 8][u & 255] > 0.05 ? 1 : 0;
          const fV = this.targetHidden[v >> 8][v & 255] > 0.05 ? 1 : 0;
          ranked[k] = [u, v, rVal, fU + fV];
        }
        ranked.sort((a, b) => b[3] - a[3] || b[2] - a[2]);
        const nTake = Math.min(maxDraw, ranked.length);
        for (let k = 0; k < nTake; k++) {
          const [u, v, rVal, fireBoost] = ranked[k];
          const bright = fireBoost === 2 ? 0.96 : fireBoost === 1 ? 0.56 : 0.28;
          pushBondArc(u, v, rVal, bright, false);
        }
      }
    }

    this.bondLines.geometry.setDrawRange(0, segCount * 2);
    this.bondLines.geometry.attributes.position.needsUpdate = true;
    this.bondLines.geometry.attributes.color.needsUpdate = true;
  }

  resetCamera() {
    this.targetOrbit = { ...this.defaultOrbit };
    this.pinned = null;
    this.rebuildBonds();
    this.onSelectNeuron(null);
  }

  bindEvents() {
    const dom = this.renderer.domElement;

    dom.addEventListener("contextmenu", (e) => e.preventDefault());

    dom.addEventListener("pointerdown", (e) => {
      this.pointer.down = true;
      this.pointer.button = e.button;
      this.pointer.moved = false;
      this.pointer.lastX = e.clientX;
      this.pointer.lastY = e.clientY;
      this.userInteractedAt = performance.now();
      dom.setPointerCapture(e.pointerId);
    });

    dom.addEventListener("pointermove", (e) => {
      const rect = dom.getBoundingClientRect();
      this.mouseNDC.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      this.mouseNDC.y = -(((e.clientY - rect.top) / rect.height) * 2 - 1);

      if (this.pointer.down) {
        const dx = e.clientX - this.pointer.lastX;
        const dy = e.clientY - this.pointer.lastY;
        if (Math.abs(dx) + Math.abs(dy) > 2) this.pointer.moved = true;
        this.pointer.lastX = e.clientX;
        this.pointer.lastY = e.clientY;
        this.userInteractedAt = performance.now();

        if (this.pointer.button === 2 || e.shiftKey) {
          // Smooth pan
          const scale = this.targetOrbit.radius * 0.0014;
          const cosT = Math.cos(this.targetOrbit.theta);
          const sinT = Math.sin(this.targetOrbit.theta);
          this.targetOrbit.tx -= (dx * cosT) * scale;
          this.targetOrbit.tz += (dx * sinT) * scale;
          this.targetOrbit.ty += dy * scale;
        } else {
          // Smooth 360° orbit
          this.targetOrbit.theta -= dx * 0.0062;
          this.targetOrbit.phi = clamp(this.targetOrbit.phi - dy * 0.0058, 0.22, Math.PI - 0.22);
        }
        return;
      }

      this.updateHover(e.clientX, e.clientY);
    });

    dom.addEventListener("pointerup", (e) => {
      const wasDrag = this.pointer.moved;
      this.pointer.down = false;
      if (dom.hasPointerCapture(e.pointerId)) dom.releasePointerCapture(e.pointerId);
      if (!wasDrag && e.button === 0) {
        if (this.hovered) {
          const same =
            this.pinned &&
            this.pinned.layer === this.hovered.layer &&
            this.pinned.index === this.hovered.index;
          this.pinned = same ? null : { ...this.hovered };
        } else {
          this.pinned = null;
        }
        this.rebuildBonds();
        this.onSelectNeuron(this.pinned);
      }
    });

    dom.addEventListener("dblclick", () => this.resetCamera());

    dom.addEventListener("wheel", (e) => {
      e.preventDefault();
      this.userInteractedAt = performance.now();
      const factor = e.deltaY > 0 ? 1.09 : 0.92;
      this.targetOrbit.radius = clamp(this.targetOrbit.radius * factor, 7.5, 34.0);
    }, { passive: false });

    dom.addEventListener("pointerleave", () => {
      if (this.hovered) {
        this.hovered = null;
        this.onHoverNeuron(null, 0, 0);
        this.rebuildBonds();
      }
    });

    window.addEventListener("resize", () => this.resize());
  }

  updateHover(clientX, clientY) {
    if (!this.model) return;
    this.raycaster.setFromCamera(this.mouseNDC, this.camera);
    const targets = [...this.hiddenMeshes, this.outputMesh];
    const hits = this.raycaster.intersectObjects(targets, false);

    let next = null;
    if (hits.length > 0 && hits[0].instanceId !== undefined) {
      const obj = hits[0].object;
      if (obj.userData.isOutput) {
        next = { layer: "out", index: hits[0].instanceId };
      } else {
        const l = obj.userData.layerIndex;
        const nIdx = this.hiddenInvOrder[l][hits[0].instanceId];
        next = { layer: l, index: nIdx };
      }
    }

    const changed =
      (next === null) !== (this.hovered === null) ||
      (next && this.hovered && (next.layer !== this.hovered.layer || next.index !== this.hovered.index));

    this.hovered = next;
    this.renderer.domElement.style.cursor = next ? "pointer" : "grab";
    if (changed) {
      this.rebuildBonds();
      this.onHoverNeuron(next, clientX, clientY);
    } else if (next) {
      this.onHoverNeuron(next, clientX, clientY);
    }
  }

  resize() {
    const w = Math.max(1, this.container.clientWidth);
    const h = Math.max(1, this.container.clientHeight);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h, false);
  }

  startLoop() {
    let lastT = performance.now();
    const tick = (now) => {
      requestAnimationFrame(tick);
      const dt = Math.min(0.05, (now - lastT) / 1000);
      lastT = now;

      // Subtle living studio drift when idle
      if (!this.pointer.down && !this.hovered && !this.pinned && now - this.userInteractedAt > 4500) {
        this.targetOrbit.theta += dt * 0.045;
      }

      // Smooth camera inertia
      const ease = 1 - Math.exp(-8.5 * dt);
      this.orbit.theta += (this.targetOrbit.theta - this.orbit.theta) * ease;
      this.orbit.phi += (this.targetOrbit.phi - this.orbit.phi) * ease;
      this.orbit.radius += (this.targetOrbit.radius - this.orbit.radius) * ease;
      this.orbit.tx += (this.targetOrbit.tx - this.orbit.tx) * ease;
      this.orbit.ty += (this.targetOrbit.ty - this.orbit.ty) * ease;
      this.orbit.tz += (this.targetOrbit.tz - this.orbit.tz) * ease;

      const sinP = Math.sin(this.orbit.phi);
      this.camera.position.set(
        this.orbit.tx + this.orbit.radius * sinP * Math.sin(this.orbit.theta),
        this.orbit.ty + this.orbit.radius * Math.cos(this.orbit.phi),
        this.orbit.tz + this.orbit.radius * sinP * Math.cos(this.orbit.theta)
      );
      this.camera.lookAt(this.orbit.tx, this.orbit.ty, this.orbit.tz);

      // Smooth voxel activation & extrusion interpolation
      const vEase = 1 - Math.exp(-14 * dt);
      this.updateVoxels(vEase);

      this.renderer.render(this.scene, this.camera);
    };
    requestAnimationFrame(tick);
  }

  updateVoxels(vEase) {
    const focus = this.hovered || this.pinned;
    const peers = this.focusedPeers;

    // 1. Input 28×28 3D pixel relief
    for (let i = 0; i < 784; i++) {
      this.dispInput[i] += (this.targetInput[i] - this.dispInput[i]) * vEase;
      const v = this.dispInput[i];
      const depth = 0.05 + v * 0.34;
      const p = this.inputPos[i];
      this.tmpDummy.position.set(p.x + depth * 0.5, p.y, p.z);
      this.tmpDummy.scale.set(depth, 1, 1);
      this.tmpDummy.updateMatrix();
      this.inputMesh.setMatrixAt(i, this.tmpDummy.matrix);

      if (v <= 0.02) {
        this.tmpColor.setRGB(0.06, 0.08, 0.13);
      } else {
        this.tmpColor.setRGB(0.22 + v * 1.15, 0.34 + v * 1.05, 0.50 + v * 0.92);
      }
      this.inputMesh.setColorAt(i, this.tmpColor);
    }
    this.inputMesh.instanceMatrix.needsUpdate = true;
    this.inputMesh.instanceColor.needsUpdate = true;

    // 2. Hidden Layers L1..L4 (live activation gated smoothly by τ-connectivity cluster!)
    const wg = this.wholeGraph;
    const inGiantAll = wg ? wg.inGiantAll : null;
    const degAll = wg ? wg.degAll : null;

    for (let l = 0; l < 4; l++) {
      const mesh = this.hiddenMeshes[l];
      const invNorm = 1.0 / Math.max(this.hiddenNormMax[l], 1e-4);

      for (let gridPos = 0; gridPos < 256; gridPos++) {
        const nIdx = this.hiddenInvOrder[l][gridPos];
        this.dispHidden[l][nIdx] += (this.targetHidden[l][nIdx] - this.dispHidden[l][nIdx]) * vEase;
        const val = this.dispHidden[l][nIdx];
        const norm = clamp(val * invNorm, 0, 1);

        const gId = (l << 8) + nIdx;
        const inGiant = inGiantAll ? inGiantAll[gId] === 1 : true;
        const hasBond = degAll ? degAll[gId] > 0 : true;
        const targetGate = inGiant ? 1.0 : hasBond ? 0.42 : 0.0;
        this.dispActiveGate[gId] += (targetGate - this.dispActiveGate[gId]) * vEase;
        const gate = this.dispActiveGate[gId];

        const isFocused = focus && focus.layer === l && focus.index === nIdx;
        const isPeer = peers !== null && peers.has(gId);
        const depth =
          0.045 +
          (0.11 + norm * 0.39) * gate +
          (isFocused ? 0.22 : isPeer ? 0.08 : 0);
        const p = this.hiddenPos[l][nIdx];

        this.tmpDummy.position.set(p.x + depth * 0.5, p.y, p.z);
        this.tmpDummy.scale.set(depth, isFocused ? 1.22 : 1, isFocused ? 1.22 : 1);
        this.tmpDummy.updateMatrix();
        mesh.setMatrixAt(gridPos, this.tmpDummy.matrix);

        if (isFocused) {
          this.tmpColor.setRGB(1.65, 1.58, 1.42);
        } else {
          // Inactive/disconnected at current τ -> flat obsidian slate
          // Secondary island (bonded but outside giant cluster) -> soft pale yellow glow
          // Giant cluster at current τ -> vivid amber-gold-white scaled by live digit activation
          let r, g, b;
          if (gate <= 0.02) {
            r = 0.065;
            g = 0.085;
            b = 0.135;
          } else if (!inGiant && hasBond && gate < 0.65) {
            const m = clamp(gate * (1.25 + 1.15 * norm), 0, 1);
            r = lerp(0.065, 1.05, m);
            g = lerp(0.085, 0.94, m);
            b = lerp(0.135, 0.48, m);
          } else {
            const effNorm = clamp(0.22 + 0.78 * norm, 0, 1);
            const [ar, ag, ab] = activationColorRGB(effNorm, false);
            r = lerp(0.065, ar, gate);
            g = lerp(0.085, ag, gate);
            b = lerp(0.135, ab, gate);
          }

          if (peers !== null) {
            if (isPeer) {
              this.tmpColor.setRGB(r * 0.95 + 0.18, g * 1.05 + 0.28, b * 1.10 + 0.38);
            } else {
              this.tmpColor.setRGB(r * 0.32, g * 0.32, b * 0.32);
            }
          } else {
            this.tmpColor.setRGB(r, g, b);
          }
        }
        mesh.setColorAt(gridPos, this.tmpColor);
      }
      mesh.instanceMatrix.needsUpdate = true;
      mesh.instanceColor.needsUpdate = true;
    }

    // 3. Output 0..9 extruded probability bars
    for (let d = 0; d < 10; d++) {
      this.dispOutput[d] += (this.targetOutput[d] - this.dispOutput[d]) * vEase;
      const prob = this.dispOutput[d];
      const isFocused = focus && focus.layer === "out" && focus.index === d;
      const depth = 0.14 + prob * 1.48 + (isFocused ? 0.16 : 0);
      const p = this.outputPos[d];

      this.tmpDummy.position.set(p.x + depth * 0.5, p.y, 0);
      this.tmpDummy.scale.set(depth, 1, 1);
      this.tmpDummy.updateMatrix();
      this.outputMesh.setMatrixAt(d, this.tmpDummy.matrix);

      const [r, g, b] = activationColorRGB(clamp(prob * 1.15, 0, 1), true);
      this.tmpColor.setRGB(isFocused ? 1.65 : r, isFocused ? 1.55 : g, isFocused ? 1.35 : b);
      this.outputMesh.setColorAt(d, this.tmpColor);
    }
    this.outputMesh.instanceMatrix.needsUpdate = true;
    this.outputMesh.instanceColor.needsUpdate = true;
  }
}
