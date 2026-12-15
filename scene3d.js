/**
 * Clean 3D Neural Network Chunk Renderer (Three.js r170)
 *
 * Renders the trained 4-layer MNIST MLP as a sculptural 3D floating artifact:
 *   Input (28×28 relief) → L1 (16×16) → L2 (16×16) → L3 (16×16) → L4 (16×16) → Output (0–9)
 * with smooth spring-interpolated 3D voxel extrusions, delicate 3D synaptic threads,
 * traveling light pulses, optional within-layer Swarm correlation arches, and
 * hover/click raycasting to spotlight any neuron's incoming & outgoing 3D cone.
 */

import * as THREE from "./vendor/three.module.min.js";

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

/**
 * Soft radial glow sprite texture for traveling synaptic light pulses.
 */
function makePulseTexture() {
  const c = document.createElement("canvas");
  c.width = 64;
  c.height = 64;
  const ctx = c.getContext("2d");
  const g = ctx.createRadialGradient(32, 32, 2, 32, 32, 30);
  g.addColorStop(0, "rgba(255, 252, 240, 1)");
  g.addColorStop(0.28, "rgba(251, 191, 36, 0.85)");
  g.addColorStop(0.65, "rgba(249, 115, 22, 0.24)");
  g.addColorStop(1, "rgba(249, 115, 22, 0)");
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 64, 64);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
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
    this.corrSlices = [null, null, null, null]; // active-mode Int16Array per hidden layer
    this.layerGraphs = [null, null, null, null]; // analyzeThresholdGraph output per layer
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

    // Active synaptic pathway segments for pulse animation
    this.activePaths = []; // [{p0, p1, strength, positive}]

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
    // 1. Inter-layer 3D synaptic filaments (pre-allocated for 60 FPS zero-GC updates)
    this.maxSynLines = 1800;
    const synPos = new Float32Array(this.maxSynLines * 2 * 3);
    const synCol = new Float32Array(this.maxSynLines * 2 * 3);
    const synGeo = new THREE.BufferGeometry();
    synGeo.setAttribute("position", new THREE.BufferAttribute(synPos, 3));
    synGeo.setAttribute("color", new THREE.BufferAttribute(synCol, 3));
    synGeo.setDrawRange(0, 0);
    const synMat = new THREE.LineBasicMaterial({
      vertexColors: true,
      transparent: true,
      opacity: 0.52,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    this.synapseLines = new THREE.LineSegments(synGeo, synMat);
    this.chunkGroup.add(this.synapseLines);

    // 2. Within-layer 3D Swarm correlation arches (curved Bezier arcs off each slab!)
    this.maxBondSegs = 2800; // each arch uses 6 segments
    const bondPos = new Float32Array(this.maxBondSegs * 2 * 3);
    const bondCol = new Float32Array(this.maxBondSegs * 2 * 3);
    const bondGeo = new THREE.BufferGeometry();
    bondGeo.setAttribute("position", new THREE.BufferAttribute(bondPos, 3));
    bondGeo.setAttribute("color", new THREE.BufferAttribute(bondCol, 3));
    bondGeo.setDrawRange(0, 0);
    const bondMat = new THREE.LineBasicMaterial({
      vertexColors: true,
      transparent: true,
      opacity: 0.62,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    this.bondLines = new THREE.LineSegments(bondGeo, bondMat);
    this.chunkGroup.add(this.bondLines);

    // 3. Traveling signal light pulses along active synaptic pathways
    this.pulseCount = 140;
    const pulsePos = new Float32Array(this.pulseCount * 3);
    const pulseCol = new Float32Array(this.pulseCount * 3);
    this.pulsePhases = new Float32Array(this.pulseCount);
    this.pulseSpeeds = new Float32Array(this.pulseCount);
    for (let i = 0; i < this.pulseCount; i++) {
      this.pulsePhases[i] = Math.random();
      this.pulseSpeeds[i] = 0.24 + Math.random() * 0.28;
    }
    const pulseGeo = new THREE.BufferGeometry();
    pulseGeo.setAttribute("position", new THREE.BufferAttribute(pulsePos, 3));
    pulseGeo.setAttribute("color", new THREE.BufferAttribute(pulseCol, 3));
    const pulseMat = new THREE.PointsMaterial({
      size: 0.22,
      map: makePulseTexture(),
      vertexColors: true,
      transparent: true,
      opacity: 0.92,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      sizeAttenuation: true,
    });
    this.pulsePoints = new THREE.Points(pulseGeo, pulseMat);
    this.chunkGroup.add(this.pulsePoints);
  }

  /**
   * Bind a newly loaded model & analysis bundle (maps seriation order onto 16×16 3D grids).
   */
  setModelBundle(model, analysis, corrSlices) {
    this.model = model;
    this.analysis = analysis;
    this.corrSlices = corrSlices || [null, null, null, null];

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
    this.rebuildConnections();
  }

  setShowBonds(enabled) {
    this.showBonds = enabled;
    this.rebuildBonds();
  }

  setConnectivityState(tau, corrSlices, layerGraphs) {
    this.tau = tau;
    this.corrSlices = corrSlices;
    this.layerGraphs = layerGraphs;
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

    this.rebuildConnections();
    if (this.showBonds) this.rebuildBonds();
  }

  /**
   * Rebuild clean 3D inter-layer synaptic light threads (full chunk OR focused neuron spotlight).
   */
  rebuildConnections() {
    if (!this.model) return;
    const posArr = this.synapseLines.geometry.attributes.position.array;
    const colArr = this.synapseLines.geometry.attributes.color.array;
    let lineCount = 0;
    this.activePaths = [];

    const pushLine = (p0, p1, r, g, b, recordPulse = false, strength = 0.5, pos = true) => {
      if (lineCount >= this.maxSynLines) return;
      const o = lineCount * 6;
      posArr[o] = p0.x + 0.14;
      posArr[o + 1] = p0.y;
      posArr[o + 2] = p0.z;
      posArr[o + 3] = p1.x - 0.06;
      posArr[o + 4] = p1.y;
      posArr[o + 5] = p1.z;

      colArr[o] = r;
      colArr[o + 1] = g;
      colArr[o + 2] = b;
      colArr[o + 3] = r * 0.92;
      colArr[o + 4] = g * 0.92;
      colArr[o + 5] = b * 0.92;
      lineCount++;
      if (recordPulse) {
        this.activePaths.push({ p0, p1, strength, positive: pos });
      }
    };

    const focus = this.hovered || this.pinned;

    if (focus) {
      // Spotlight mode: show exact strongest incoming & outgoing 3D cone of the hovered/pinned unit!
      if (focus.layer === "out") {
        const d = focus.index;
        const { weight: ow } = this.model.output;
        const act3 = this.targetHidden[3];
        const links = [];
        for (let i = 0; i < 256; i++) {
          const sig = act3[i] * ow[d * 256 + i];
          if (Math.abs(sig) > 0.02) links.push([i, sig]);
        }
        links.sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));
        const top = links.slice(0, 72);
        const maxS = top.length ? Math.abs(top[0][1]) : 1;
        for (const [i, sig] of top) {
          const n = clamp(Math.abs(sig) / maxS, 0.18, 1);
          const p = sig >= 0;
          pushLine(
            this.hiddenPos[3][i],
            this.outputPos[d],
            p ? 1.05 * n : 0.25 * n,
            p ? 0.72 * n : 0.78 * n,
            p ? 0.20 * n : 1.05 * n,
            true,
            n,
            p
          );
        }
      } else {
        const l = focus.layer;
        const u = focus.index;
        const uPos = this.hiddenPos[l][u];

        // Incoming links from previous layer
        const { weight: wIn, wShape: sIn } = this.model.hidden[l];
        const inDim = sIn[1];
        const rowOff = u * inDim;
        const inLinks = [];
        for (let k = 0; k < inDim; k++) {
          const srcVal = l === 0 ? this.targetInput[k] : this.targetHidden[l - 1][k];
          if (srcVal <= 0.02) continue;
          const sig = srcVal * wIn[rowOff + k];
          if (Math.abs(sig) > 0.015) inLinks.push([k, sig]);
        }
        inLinks.sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));
        const topIn = inLinks.slice(0, l === 0 ? 90 : 56);
        const maxIn = topIn.length ? Math.abs(topIn[0][1]) : 1;
        for (const [k, sig] of topIn) {
          const n = clamp(Math.abs(sig) / maxIn, 0.18, 1);
          const p = sig >= 0;
          const srcPos = l === 0 ? this.inputPos[k] : this.hiddenPos[l - 1][k];
          pushLine(
            srcPos,
            uPos,
            p ? 1.0 * n : 0.22 * n,
            p ? 0.74 * n : 0.76 * n,
            p ? 0.22 * n : 1.0 * n,
            true,
            n,
            p
          );
        }

        // Outgoing links to next layer
        if (l < 3) {
          const { weight: wOut } = this.model.hidden[l + 1];
          const outAct = this.targetHidden[l + 1];
          const outLinks = [];
          for (let j = 0; j < 256; j++) {
            if (outAct[j] <= 0.01) continue;
            const wv = wOut[j * 256 + u];
            if (Math.abs(wv) > 0.04) outLinks.push([j, wv * Math.max(0.25, this.targetHidden[l][u])]);
          }
          outLinks.sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));
          const topOut = outLinks.slice(0, 56);
          const maxO = topOut.length ? Math.abs(topOut[0][1]) : 1;
          for (const [j, sig] of topOut) {
            const n = clamp(Math.abs(sig) / maxO, 0.18, 1);
            const p = sig >= 0;
            pushLine(
              uPos,
              this.hiddenPos[l + 1][j],
              p ? 1.05 * n : 0.22 * n,
              p ? 0.80 * n : 0.76 * n,
              p ? 0.28 * n : 1.05 * n,
              true,
              n,
              p
            );
          }
        } else {
          // L4 -> Output digits
          const { weight: ow } = this.model.output;
          for (let d = 0; d < 10; d++) {
            const wv = ow[d * 256 + u];
            const n = clamp(Math.abs(wv) * 2.8, 0.15, 1);
            const p = wv >= 0;
            pushLine(
              uPos,
              this.outputPos[d],
              p ? 1.05 * n : 0.25 * n,
              p ? 0.82 * n : 0.78 * n,
              p ? 0.30 * n : 1.05 * n,
              true,
              n,
              p
            );
          }
        }
      }
    } else {
      // Full Clean 3D Chunk Signal Flow:
      // 1. Input bright pixels -> Top active L1 neurons
      const activePx = [];
      for (let i = 0; i < 784; i++) {
        if (this.targetInput[i] > 0.35) activePx.push([i, this.targetInput[i]]);
      }
      // Subsample input strokes evenly so connections look graceful and crisp
      const pxStep = Math.max(1, Math.floor(activePx.length / 26));
      const pickedPx = activePx.filter((_, idx) => idx % pxStep === 0).slice(0, 26);

      const topL0 = Array.from({ length: 256 }, (_, i) => [i, this.targetHidden[0][i]])
        .filter((p) => p[1] > 0.05)
        .sort((a, b) => b[1] - a[1])
        .slice(0, 26);

      const w0 = this.model.hidden[0].weight;
      const inEdges = [];
      for (const [nIdx, actVal] of topL0) {
        const row = nIdx * 784;
        for (const [pxIdx, pxVal] of pickedPx) {
          const sig = pxVal * w0[row + pxIdx] * Math.min(2.0, actVal);
          if (sig > 0.04) inEdges.push([pxIdx, nIdx, sig]);
        }
      }
      inEdges.sort((a, b) => b[2] - a[2]);
      const chosenIn = inEdges.slice(0, 140);
      const maxIn = chosenIn.length ? chosenIn[0][2] : 1;
      for (const [pxIdx, nIdx, sig] of chosenIn) {
        const n = clamp(sig / maxIn, 0.14, 1);
        pushLine(
          this.inputPos[pxIdx],
          this.hiddenPos[0][nIdx],
          0.45 + 0.50 * n,
          0.55 + 0.35 * n,
          0.70 + 0.20 * n,
          n > 0.35,
          n,
          true
        );
      }

      // 2. Hidden l -> Hidden l+1 strongest weighted active pathways
      for (let l = 0; l < 3; l++) {
        const srcAct = this.targetHidden[l];
        const dstAct = this.targetHidden[l + 1];
        const w = this.model.hidden[l + 1].weight;

        const topSrc = Array.from({ length: 256 }, (_, i) => [i, srcAct[i]])
          .filter((p) => p[1] > 0.05)
          .sort((a, b) => b[1] - a[1])
          .slice(0, 32);
        const topDst = Array.from({ length: 256 }, (_, i) => [i, dstAct[i]])
          .filter((p) => p[1] > 0.05)
          .sort((a, b) => b[1] - a[1])
          .slice(0, 32);

        const links = [];
        for (const [sIdx, sVal] of topSrc) {
          for (const [dIdx] of topDst) {
            const sig = sVal * w[dIdx * 256 + sIdx];
            if (Math.abs(sig) > 0.05) links.push([sIdx, dIdx, sig]);
          }
        }
        links.sort((a, b) => Math.abs(b[2]) - Math.abs(a[2]));
        const chosen = links.slice(0, 170);
        const maxS = chosen.length ? Math.abs(chosen[0][2]) : 1;

        for (const [sIdx, dIdx, sig] of chosen) {
          const n = clamp(Math.abs(sig) / maxS, 0.12, 1);
          const pos = sig >= 0;
          pushLine(
            this.hiddenPos[l][sIdx],
            this.hiddenPos[l + 1][dIdx],
            pos ? 0.92 * n : 0.14 * n,
            pos ? 0.56 * n : 0.52 * n,
            pos ? 0.16 * n : 0.85 * n,
            pos && n > 0.38,
            n,
            pos
          );
        }
      }

      // 3. L4 -> Output digits (focus strongly on winning & runner-up logits)
      const act3 = this.targetHidden[3];
      const ow = this.model.output.weight;
      const outLinks = [];
      for (let d = 0; d < 10; d++) {
        const pBoost = 0.25 + this.targetOutput[d] * 1.4;
        const row = d * 256;
        for (let i = 0; i < 256; i++) {
          if (act3[i] <= 0.05) continue;
          const sig = act3[i] * ow[row + i];
          if (sig > 0.08) outLinks.push([i, d, sig * pBoost, d === this.predDigit]);
        }
      }
      outLinks.sort((a, b) => b[2] - a[2]);
      const chosenOut = outLinks.slice(0, 110);
      const maxO = chosenOut.length ? chosenOut[0][2] : 1;
      for (const [i, d, score, isPred] of chosenOut) {
        const n = clamp(score / maxO, 0.15, 1);
        pushLine(
          this.hiddenPos[3][i],
          this.outputPos[d],
          isPred ? 1.05 * n : 0.30 * n,
          isPred ? 0.80 * n : 0.42 * n,
          isPred ? 0.24 * n : 0.62 * n,
          isPred && n > 0.3,
          n,
          true
        );
      }
    }

    this.synapseLines.geometry.setDrawRange(0, lineCount * 2);
    this.synapseLines.geometry.attributes.position.needsUpdate = true;
    this.synapseLines.geometry.attributes.color.needsUpdate = true;
  }

  /**
   * Within-layer 3D Swarm Correlation Arches controlled live by threshold τ.
   * Highlights Giant Component bonds in crisp cyan and secondary islands in soft violet.
   */
  rebuildBonds() {
    const posArr = this.bondLines.geometry.attributes.position.array;
    const colArr = this.bondLines.geometry.attributes.color.array;
    if (!this.showBonds || !this.analysis) {
      this.bondLines.geometry.setDrawRange(0, 0);
      return;
    }

    let segCount = 0;
    const STEPS = 6;

    for (let l = 0; l < 4; l++) {
      const g = this.layerGraphs[l];
      if (!g || !g.edges || g.edges.length === 0) continue;

      // Prioritize strongest edges whose endpoints are active, capped cleanly per slab so 3D stays airy
      const act = this.targetHidden[l];
      const ranked = [];
      for (let i = 0; i < g.edges.length; i++) {
        const e = g.edges[i];
        const fireBoost = (act[e[0]] > 0.05 ? 1 : 0) + (act[e[1]] > 0.05 ? 1 : 0);
        ranked.push([e[0], e[1], e[2], fireBoost]);
      }
      ranked.sort((a, b) => b[3] - a[3] || b[2] - a[2]);
      const chosen = ranked.slice(0, 72);
      const compRank = g.compRank;

      for (const [u, v, rVal, fireBoost] of chosen) {
        if (segCount + STEPS >= this.maxBondSegs) break;
        const p0 = this.hiddenPos[l][u];
        const p2 = this.hiddenPos[l][v];
        const dist = p0.distanceTo(p2);
        const lift = 0.18 + Math.min(0.56, dist * 0.22);
        const mx = p0.x + lift;
        const my = (p0.y + p2.y) * 0.5;
        const mz = (p0.z + p2.z) * 0.5;

        const inGiant = compRank[u] === 0 && compRank[v] === 0;
        const s = clamp((rVal - this.tau) / Math.max(0.15, 0.96 - this.tau), 0.25, 1);
        const bright = fireBoost === 2 ? 1.0 : fireBoost === 1 ? 0.65 : 0.35;

        const cr = (inGiant ? 0.16 + 0.18 * s : 0.62) * bright;
        const cg = (inGiant ? 0.68 + 0.26 * s : 0.44) * bright;
        const cb = (inGiant ? 0.96 : 0.98) * bright;

        let prevX = p0.x + 0.12, prevY = p0.y, prevZ = p0.z;
        for (let k = 1; k <= STEPS; k++) {
          const t = k / STEPS;
          const it = 1 - t;
          const nx = it * it * (p0.x + 0.12) + 2 * it * t * mx + t * t * (p2.x + 0.12);
          const ny = it * it * p0.y + 2 * it * t * my + t * t * p2.y;
          const nz = it * it * p0.z + 2 * it * t * mz + t * t * p2.z;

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
      }
    }

    this.bondLines.geometry.setDrawRange(0, segCount * 2);
    this.bondLines.geometry.attributes.position.needsUpdate = true;
    this.bondLines.geometry.attributes.color.needsUpdate = true;
  }

  resetCamera() {
    this.targetOrbit = { ...this.defaultOrbit };
    this.pinned = null;
    this.rebuildConnections();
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
        this.rebuildConnections();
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
        this.rebuildConnections();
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
      this.rebuildConnections();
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
      this.updatePulses(dt);

      this.renderer.render(this.scene, this.camera);
    };
    requestAnimationFrame(tick);
  }

  updateVoxels(vEase) {
    const focus = this.hovered || this.pinned;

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

    // 2. Hidden Layers L1..L4
    for (let l = 0; l < 4; l++) {
      const mesh = this.hiddenMeshes[l];
      const invNorm = 1.0 / Math.max(this.hiddenNormMax[l], 1e-4);

      for (let gridPos = 0; gridPos < 256; gridPos++) {
        const nIdx = this.hiddenInvOrder[l][gridPos];
        this.dispHidden[l][nIdx] += (this.targetHidden[l][nIdx] - this.dispHidden[l][nIdx]) * vEase;
        const val = this.dispHidden[l][nIdx];
        const norm = clamp(val * invNorm, 0, 1);

        const isFocused = focus && focus.layer === l && focus.index === nIdx;
        const depth = 0.07 + norm * 0.44 + (isFocused ? 0.18 : 0);
        const p = this.hiddenPos[l][nIdx];

        this.tmpDummy.position.set(p.x + depth * 0.5, p.y, p.z);
        this.tmpDummy.scale.set(depth, isFocused ? 1.18 : 1, isFocused ? 1.18 : 1);
        this.tmpDummy.updateMatrix();
        mesh.setMatrixAt(gridPos, this.tmpDummy.matrix);

        if (isFocused) {
          this.tmpColor.setRGB(1.65, 1.58, 1.42);
        } else {
          const [r, g, b] = activationColorRGB(norm, false);
          const dim = focus && focus.layer === l ? 0.52 : 1.0;
          this.tmpColor.setRGB(r * dim, g * dim, b * dim);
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

  updatePulses(dt) {
    const posArr = this.pulsePoints.geometry.attributes.position.array;
    const colArr = this.pulsePoints.geometry.attributes.color.array;
    const nPaths = this.activePaths.length;

    if (nPaths === 0) {
      this.pulsePoints.geometry.setDrawRange(0, 0);
      return;
    }
    const drawN = Math.min(this.pulseCount, nPaths * 2);
    for (let i = 0; i < drawN; i++) {
      this.pulsePhases[i] = (this.pulsePhases[i] + dt * this.pulseSpeeds[i]) % 1.0;
      const t = this.pulsePhases[i];
      const path = this.activePaths[i % nPaths];
      const o = i * 3;
      posArr[o] = lerp(path.p0.x + 0.14, path.p1.x - 0.04, t);
      posArr[o + 1] = lerp(path.p0.y, path.p1.y, t);
      posArr[o + 2] = lerp(path.p0.z, path.p1.z, t);

      const fade = Math.sin(t * Math.PI); // smooth fade-in / fade-out at slab endpoints
      if (path.positive) {
        colArr[o] = 1.15 * fade;
        colArr[o + 1] = 0.85 * fade;
        colArr[o + 2] = 0.35 * fade;
      } else {
        colArr[o] = 0.35 * fade;
        colArr[o + 1] = 0.85 * fade;
        colArr[o + 2] = 1.15 * fade;
      }
    }
    this.pulsePoints.geometry.setDrawRange(0, drawN);
    this.pulsePoints.geometry.attributes.position.needsUpdate = true;
    this.pulsePoints.geometry.attributes.color.needsUpdate = true;
  }
}
