/**
 * Neural Swarm — MNIST Client-Side Inference, Gradient & Graph Engine
 *
 * Pure ES module with zero external dependencies:
 *  - Exact IEEE-754 Float16 decoding + MLP forward pass matching PyTorch
 *  - Exact live ReLU backpropagation for output logits and ANY hidden neuron
 *  - Real-time threshold graph & Union-Find connected-component percolation engine
 *  - True MNIST center-of-mass preprocessing, perturbations, and image upload parser
 */

export const MNIST_MEAN = 0.1307;
export const MNIST_STD = 0.3081;

// Precomputed Float16 -> Float32 lookup table (65536 entries, instant decode!)
const F16_TABLE = new Float32Array(65536);
(function buildFloat16Table() {
  for (let h = 0; h < 65536; h++) {
    const s = (h & 0x8000) >> 15;
    const e = (h & 0x7c00) >> 10;
    const f = h & 0x03ff;
    let val;
    if (e === 0) {
      val = (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
    } else if (e === 31) {
      val = f === 0 ? (s ? -Infinity : Infinity) : NaN;
    } else {
      val = (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
    }
    F16_TABLE[h] = val;
  }
})();

export function decodeFloat16(buffer, byteOffset, length) {
  const u16 = new Uint16Array(buffer, byteOffset, length);
  const out = new Float32Array(length);
  for (let i = 0; i < length; i++) {
    out[i] = F16_TABLE[u16[i]];
  }
  return out;
}

/**
 * Unpack MLP weights and biases from a compact weights.bin ArrayBuffer.
 */
export function unpackWeights(buffer, weightsMeta, depth) {
  const map = {};
  for (const t of weightsMeta.tensors) {
    if (t.dtype === "f16") {
      map[t.name] = {
        data: decodeFloat16(buffer, t.offset, t.length),
        shape: t.shape,
      };
    } else {
      map[t.name] = {
        data: new Float32Array(buffer, t.offset, t.length),
        shape: t.shape,
      };
    }
  }
  const hidden = [];
  for (let i = 0; i < depth; i++) {
    hidden.push({
      weight: map[`hidden.${i}.weight`].data,
      wShape: map[`hidden.${i}.weight`].shape, // [outDim, inDim]
      bias: map[`hidden.${i}.bias`].data,
    });
  }
  return {
    depth,
    width: hidden[0].wShape[0],
    hidden,
    output: {
      weight: map["output.weight"].data,
      wShape: map["output.weight"].shape, // [10, width]
      bias: map["output.bias"].data,
    },
  };
}

/**
 * Convert raw 0..255 pixel array (784) to MNIST-normalized Float32Array.
 */
export function normalizePixels(pixels255) {
  const x = new Float32Array(784);
  const inv255 = 1.0 / 255.0;
  const invStd = 1.0 / MNIST_STD;
  for (let i = 0; i < 784; i++) {
    x[i] = (pixels255[i] * inv255 - MNIST_MEAN) * invStd;
  }
  return x;
}

/**
 * Exact MLP forward pass with optional per-layer neuron ablation masks.
 * ablatedByLayer: Array<Set<number> | null> of length `depth`
 */
export function forwardMLP(model, pixels255, ablatedByLayer = null) {
  const xNorm = normalizePixels(pixels255);
  const activations = [];
  const preActivations = [];
  let h = xNorm;

  for (let l = 0; l < model.depth; l++) {
    const { weight, wShape, bias } = model.hidden[l];
    const outDim = wShape[0];
    const inDim = wShape[1];
    const pre = new Float32Array(outDim);
    const act = new Float32Array(outDim);
    const ablated = ablatedByLayer ? ablatedByLayer[l] : null;

    for (let o = 0; o < outDim; o++) {
      let sum = bias[o];
      const rowOffset = o * inDim;
      for (let k = 0; k < inDim; k++) {
        sum += weight[rowOffset + k] * h[k];
      }
      pre[o] = sum;
      if (ablated && ablated.has(o)) {
        act[o] = 0;
      } else {
        act[o] = sum > 0 ? sum : 0;
      }
    }
    preActivations.push(pre);
    activations.push(act);
    h = act;
  }

  // Output linear layer
  const { weight: ow, wShape: oShape, bias: ob } = model.output;
  const outDim = oShape[0];
  const inDim = oShape[1];
  const logits = new Float32Array(outDim);
  let maxLogit = -Infinity;
  for (let o = 0; o < outDim; o++) {
    let sum = ob[o];
    const rowOffset = o * inDim;
    for (let k = 0; k < inDim; k++) {
      sum += ow[rowOffset + k] * h[k];
    }
    logits[o] = sum;
    if (sum > maxLogit) maxLogit = sum;
  }

  const probs = new Float32Array(outDim);
  let sumExp = 0;
  for (let o = 0; o < outDim; o++) {
    const e = Math.exp(logits[o] - maxLogit);
    probs[o] = e;
    sumExp += e;
  }
  let pred = 0;
  let bestP = -1;
  let entropy = 0;
  for (let o = 0; o < outDim; o++) {
    probs[o] /= sumExp;
    if (probs[o] > bestP) {
      bestP = probs[o];
      pred = o;
    }
    if (probs[o] > 1e-12) {
      entropy -= probs[o] * Math.log2(probs[o]);
    }
  }

  return {
    xNorm,
    activations,
    preActivations,
    logits,
    probs,
    pred,
    confidence: bestP,
    entropy,
  };
}

/**
 * Exact ReLU backpropagation back to the 784 input pixels.
 * target = { type: 'logit', digit: 0..9 }
 *       or { type: 'neuron', layerIndex: 0..depth-1, neuronIndex: 0..width-1 }
 *
 * Returns { grad: Float32Array(784), inputXGrad: Float32Array(784) }
 */
export function computeInputGradient(model, forwardRes, target, ablatedByLayer = null) {
  let grad;
  let startLayer;

  if (target.type === "logit") {
    const { weight: ow, wShape: oShape } = model.output;
    const inDim = oShape[1];
    const rowOffset = target.digit * inDim;
    grad = new Float32Array(inDim);
    for (let k = 0; k < inDim; k++) {
      grad[k] = ow[rowOffset + k];
    }
    startLayer = model.depth - 1;
  } else {
    const l = target.layerIndex;
    const w = model.hidden[l].wShape[0];
    grad = new Float32Array(w);
    // Backprop through the pre-activation of the target neuron even if currently
    // zeroed by ReLU so users can still inspect what linear feature feeds it,
    // while gating all earlier layers by the live ReLU mask!
    grad[target.neuronIndex] = 1.0;
    startLayer = l;
  }

  for (let l = startLayer; l >= 0; l--) {
    const { weight, wShape } = model.hidden[l];
    const outDim = wShape[0];
    const inDim = wShape[1];
    const act = forwardRes.activations[l];
    const ablated = ablatedByLayer ? ablatedByLayer[l] : null;
    const isTargetNeuronLayer = target.type === "neuron" && l === startLayer;

    // Gate through ReLU derivative (except allow inspecting target neuron's own incoming feature even if dormant)
    const gated = new Float32Array(outDim);
    for (let o = 0; o < outDim; o++) {
      if (isTargetNeuronLayer) {
        gated[o] = grad[o];
      } else if (act[o] > 0 && !(ablated && ablated.has(o))) {
        gated[o] = grad[o];
      }
    }

    const prevGrad = new Float32Array(inDim);
    for (let o = 0; o < outDim; o++) {
      const g = gated[o];
      if (g === 0) continue;
      const rowOffset = o * inDim;
      for (let k = 0; k < inDim; k++) {
        prevGrad[k] += g * weight[rowOffset + k];
      }
    }
    grad = prevGrad;
  }

  // Scale by 1 / (255 * MNIST_STD) for pixel-space sensitivity & compute Input × Gradient
  const inputXGrad = new Float32Array(784);
  for (let i = 0; i < 784; i++) {
    inputXGrad[i] = grad[i] * forwardRes.xNorm[i];
  }
  return { grad, inputXGrad };
}

/**
 * Helper: map upper-triangular pair (i < j) to linear index in packed Int16 correlation array.
 */
export function pairIndex(i, j, width) {
  if (i > j) {
    const tmp = i;
    i = j;
    j = tmp;
  }
  // Number of elements before row i: i * width - i*(i+1)/2
  return i * width - ((i * (i + 1)) >> 1) + (j - i - 1);
}

/**
 * Get the Int16Array slice for a specific correlation slot:
 *  slot 0 = class_residual
 *  slot 1 = pooled
 *  slot 2..11 = digit 0..9
 */
export function getCorrSlot(corrBuffer, slotIndex, nPairs) {
  return new Int16Array(corrBuffer, slotIndex * nPairs * 2, nPairs);
}

/**
 * Build threshold graph (`r > tau`) & connected components using fast Union-Find.
 *
 * Options:
 *  - activeMask: array of 0/1 of length W (from probe analysis: std > 1e-8)
 *  - firingFilter: optional Float32Array(W) — if provided (Active Co-Firing mode),
 *    only retains edges where BOTH endpoints have firingFilter[u] > 0 && firingFilter[v] > 0
 *  - maxEdges: cap on returned edges for rendering performance (retains strongest 72% + uniform stride)
 */
export function analyzeThresholdGraph(
  corrSlice,
  width,
  activeMask,
  threshold,
  firingFilter = null,
  maxEdges = 1350
) {
  const intThreshold = Math.round(threshold * 32767);
  const parent = new Int32Array(width);
  const size = new Int32Array(width);
  const degree = new Int32Array(width);
  for (let i = 0; i < width; i++) {
    parent[i] = i;
    size[i] = 1;
  }
  function find(x) {
    while (parent[x] !== x) {
      parent[x] = parent[parent[x]];
      x = parent[x];
    }
    return x;
  }
  function unite(a, b) {
    const ra = find(a);
    const rb = find(b);
    if (ra === rb) return;
    if (size[ra] < size[rb]) {
      parent[ra] = rb;
      size[rb] += size[ra];
    } else {
      parent[rb] = ra;
      size[ra] += size[rb];
    }
  }

  const rawEdges = [];
  let idx = 0;
  let totalEdges = 0;

  const FIRING_EPS = 1e-4;
  for (let i = 0; i < width; i++) {
    const iOk = activeMask[i] === 1 && (!firingFilter || firingFilter[i] > FIRING_EPS);
    if (!iOk) {
      idx += width - i - 1;
      continue;
    }
    for (let j = i + 1; j < width; j++, idx++) {
      const val = corrSlice[idx];
      if (val <= intThreshold) continue;
      if (activeMask[j] !== 1) continue;
      if (firingFilter && firingFilter[j] <= FIRING_EPS) continue;

      totalEdges++;
      degree[i]++;
      degree[j]++;
      unite(i, j);
      rawEdges.push([i, j, val / 32767.0]);
    }
  }

  // Group nodes into connected components among active nodes
  const compMap = new Map();
  let activeCount = 0;
  for (let i = 0; i < width; i++) {
    const isNodeEligible = activeMask[i] === 1 && (!firingFilter || firingFilter[i] > FIRING_EPS);
    if (!isNodeEligible) continue;
    activeCount++;
    const r = find(i);
    if (!compMap.has(r)) compMap.set(r, []);
    compMap.get(r).push(i);
  }

  const components = Array.from(compMap.values()).sort(
    (a, b) => b.length - a.length || a[0] - b[0]
  );

  // Assign component rank: 0 = giant (if size >= 2), 1 = 2nd, 2+ = other multi-node, -1 = singleton, -2 = inactive
  const compRank = new Int32Array(width).fill(-2);
  let singletonCount = 0;
  let multiCompCount = 0;
  for (let c = 0; c < components.length; c++) {
    const comp = components[c];
    if (comp.length >= 2) {
      multiCompCount++;
      for (const u of comp) compRank[u] = c;
    } else {
      singletonCount++;
      compRank[comp[0]] = -1;
    }
  }

  // Sort edges ascending by weight so strongest draw last; subsample smoothly if > maxEdges
  rawEdges.sort((a, b) => a[2] - b[2]);
  let edges = rawEdges;
  if (rawEdges.length > maxEdges) {
    const nTop = Math.floor(maxEdges * 0.72);
    const nRest = maxEdges - nTop;
    const restLen = rawEdges.length - nTop;
    const sampled = [];
    for (let k = 0; k < nRest; k++) {
      const pos = Math.floor((k * (restLen - 1)) / Math.max(1, nRest - 1));
      sampled.push(rawEdges[pos]);
    }
    edges = sampled.concat(rawEdges.slice(restLen));
  }

  const giantSize = components.length > 0 ? components[0].length : 0;
  const secondSize = components.length > 1 && components[1].length >= 2 ? components[1].length : 0;

  return {
    components,
    compRank,
    degree,
    edges,
    totalEdges,
    activeCount,
    giantSize,
    secondSize,
    singletonCount,
    multiCompCount,
    fMaxWidth: giantSize / width,
    fMaxActive: activeCount > 0 ? giantSize / activeCount : 0,
  };
}

/**
 * Find the top-K most positively correlated neighbors of a single neuron.
 */
export function getTopNeighbors(corrSlice, width, neuronIdx, activeMask, k = 8) {
  const peers = [];
  for (let j = 0; j < width; j++) {
    if (j === neuronIdx || activeMask[j] !== 1) continue;
    const r = corrSlice[pairIndex(neuronIdx, j, width)] / 32767.0;
    peers.push({ index: j, r });
  }
  peers.sort((a, b) => b.r - a.r);
  return peers.slice(0, k);
}

/**
 * Cosine similarity between live layer activations and each of the 10 digit mean profiles.
 */
export function computeDigitProfileSimilarities(liveAct, meanProf) {
  const W = liveAct.length;
  let normA = 0;
  for (let i = 0; i < W; i++) normA += liveAct[i] * liveAct[i];
  normA = Math.sqrt(normA);
  const sims = new Float32Array(10);
  if (normA < 1e-8) return sims;

  for (let d = 0; d < 10; d++) {
    let dot = 0;
    let normB = 0;
    for (let i = 0; i < W; i++) {
      const m = meanProf[i][d];
      dot += liveAct[i] * m;
      normB += m * m;
    }
    normB = Math.sqrt(normB);
    sims[d] = normB > 1e-8 ? dot / (normA * normB) : 0;
  }
  return sims;
}

/**
 * Compare two activation vectors A and B (cosine similarity, active Jaccard, L2 diff).
 */
export function compareActivations(actA, actB) {
  const W = actA.length;
  let dot = 0;
  let nA = 0;
  let nB = 0;
  let inter = 0;
  let union = 0;
  let onlyA = 0;
  let onlyB = 0;
  for (let i = 0; i < W; i++) {
    const a = actA[i];
    const b = actB[i];
    dot += a * b;
    nA += a * a;
    nB += b * b;
    const fa = a > 1e-4;
    const fb = b > 1e-4;
    if (fa && fb) inter++;
    if (fa || fb) union++;
    if (fa && !fb) onlyA++;
    if (!fa && fb) onlyB++;
  }
  const denom = Math.sqrt(nA) * Math.sqrt(nB);
  return {
    cosine: denom > 1e-8 ? dot / denom : 0,
    jaccard: union > 0 ? inter / union : 0,
    sharedActive: inter,
    onlyA,
    onlyB,
    unionActive: union,
  };
}

// =============================================================================
// MNIST Image Processing: Center-of-Mass Framing, Perturbations & Upload Parser
// =============================================================================

/**
 * Apply canonical MNIST center-of-mass framing:
 * crop bounding box -> scale longest side to 20px -> align center of mass to (14, 14).
 */
export function centerMNISTImage(pixels255) {
  let minX = 28, maxX = -1, minY = 28, maxY = -1;
  let totalMass = 0;
  for (let y = 0; y < 28; y++) {
    for (let x = 0; x < 28; x++) {
      const v = pixels255[y * 28 + x];
      if (v > 12) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
        totalMass += v;
      }
    }
  }
  if (maxX < minX || totalMass < 20) return new Uint8Array(pixels255);

  const bw = maxX - minX + 1;
  const bh = maxY - minY + 1;
  const scale = 20.0 / Math.max(bw, bh);
  const newW = Math.max(1, bw * scale);
  const newH = Math.max(1, bh * scale);

  // First render scaled digit centered in temporary 28x28 via bilinear sampling
  const temp = new Float32Array(784);
  const offX = (28 - newW) * 0.5;
  const offY = (28 - newH) * 0.5;

  for (let y = 0; y < 28; y++) {
    const sy = (y - offY) / scale + minY;
    if (sy < minY - 1 || sy > maxY + 1) continue;
    for (let x = 0; x < 28; x++) {
      const sx = (x - offX) / scale + minX;
      if (sx < minX - 1 || sx > maxX + 1) continue;
      temp[y * 28 + x] = sampleBilinear(pixels255, sx, sy);
    }
  }

  // Compute center of mass and shift to (13.5, 13.5)
  let sumM = 0, sumX = 0, sumY = 0;
  for (let y = 0; y < 28; y++) {
    for (let x = 0; x < 28; x++) {
      const v = temp[y * 28 + x];
      sumM += v;
      sumX += v * x;
      sumY += v * y;
    }
  }
  if (sumM < 1e-3) return new Uint8Array(pixels255);
  const shiftX = 13.5 - sumX / sumM;
  const shiftY = 13.5 - sumY / sumM;

  const out = new Uint8Array(784);
  for (let y = 0; y < 28; y++) {
    for (let x = 0; x < 28; x++) {
      const v = sampleBilinear(temp, x - shiftX, y - shiftY);
      out[y * 28 + x] = Math.max(0, Math.min(255, Math.round(v)));
    }
  }
  return out;
}

function sampleBilinear(arr, x, y) {
  if (x < 0 || x > 27 || y < 0 || y > 27) return 0;
  const x0 = Math.floor(x);
  const y0 = Math.floor(y);
  const x1 = Math.min(27, x0 + 1);
  const y1 = Math.min(27, y0 + 1);
  const fx = x - x0;
  const fy = y - y0;
  const v00 = arr[y0 * 28 + x0];
  const v10 = arr[y0 * 28 + x1];
  const v01 = arr[y1 * 28 + x0];
  const v11 = arr[y1 * 28 + x1];
  return (
    v00 * (1 - fx) * (1 - fy) +
    v10 * fx * (1 - fy) +
    v01 * (1 - fx) * fy +
    v11 * fx * fy
  );
}

/**
 * Deterministic PRNG for reproducible Gaussian pixel noise slider.
 */
function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Apply live affine perturbations (dx, dy, rotateDeg) + Gaussian noise to a 28x28 MNIST image.
 */
export function transformMNISTImage(pixels255, { shiftX = 0, shiftY = 0, rotateDeg = 0, noise = 0, noiseSeed = 42 } = {}) {
  if (shiftX === 0 && shiftY === 0 && rotateDeg === 0 && noise === 0) {
    return new Uint8Array(pixels255);
  }
  const rad = (-rotateDeg * Math.PI) / 180.0;
  const cosR = Math.cos(rad);
  const sinR = Math.sin(rad);
  const cx = 13.5;
  const cy = 13.5;
  const rand = noise > 0 ? mulberry32(noiseSeed) : null;
  const out = new Uint8Array(784);

  for (let y = 0; y < 28; y++) {
    for (let x = 0; x < 28; x++) {
      const tx = x - shiftX - cx;
      const ty = y - shiftY - cy;
      const sx = tx * cosR - ty * sinR + cx;
      const sy = tx * sinR + ty * cosR + cy;
      let val = sampleBilinear(pixels255, sx, sy);
      if (noise > 0) {
        // Box-Muller Gaussian noise scaled to pixel intensity
        const u1 = Math.max(1e-6, rand());
        const u2 = rand();
        const z = Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
        val += z * (noise * 1.15);
      }
      out[y * 28 + x] = Math.max(0, Math.min(255, Math.round(val)));
    }
  }
  return out;
}

/**
 * Linear pixel-space morph between two 28x28 MNIST images.
 */
export function morphMNISTImages(imgA, imgB, alpha) {
  const out = new Uint8Array(784);
  const inv = 1.0 - alpha;
  for (let i = 0; i < 784; i++) {
    out[i] = Math.round(imgA[i] * inv + imgB[i] * alpha);
  }
  return out;
}

/**
 * Convert an uploaded HTMLImageElement into an MNIST-compatible 28x28 Uint8Array.
 * Automatically detects light-paper background vs dark MNIST background and normalizes contrast.
 */
export function parseUploadedImageToMNIST(imgEl, autoCenter = true) {
  const size = 112;
  const c = document.createElement("canvas");
  c.width = size;
  c.height = size;
  const ctx = c.getContext("2d");
  // Center-crop square from uploaded image
  const minSide = Math.min(imgEl.naturalWidth || imgEl.width, imgEl.naturalHeight || imgEl.height);
  const sx = ((imgEl.naturalWidth || imgEl.width) - minSide) * 0.5;
  const sy = ((imgEl.naturalHeight || imgEl.height) - minSide) * 0.5;
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, size, size);
  ctx.drawImage(imgEl, sx, sy, minSide, minSide, 0, 0, size, size);

  // Downsample cleanly to 28x28
  const c28 = document.createElement("canvas");
  c28.width = 28;
  c28.height = 28;
  const ctx28 = c28.getContext("2d");
  ctx28.imageSmoothingEnabled = true;
  ctx28.imageSmoothingQuality = "high";
  ctx28.drawImage(c, 0, 0, 28, 28);

  const rgba = ctx28.getImageData(0, 0, 28, 28).data;
  const gray = new Float32Array(784);
  for (let i = 0; i < 784; i++) {
    const r = rgba[i * 4];
    const g = rgba[i * 4 + 1];
    const b = rgba[i * 4 + 2];
    const a = rgba[i * 4 + 3] / 255;
    gray[i] = (0.299 * r + 0.587 * g + 0.114 * b) * a;
  }

  // Estimate border brightness to decide whether to invert (black ink on white paper -> MNIST white on black)
  let borderSum = 0;
  let borderN = 0;
  for (let i = 0; i < 28; i++) {
    borderSum += gray[i] + gray[27 * 28 + i] + gray[i * 28] + gray[i * 28 + 27];
    borderN += 4;
  }
  const borderMean = borderSum / borderN;
  if (borderMean > 127) {
    for (let i = 0; i < 784; i++) gray[i] = 255 - gray[i];
  }

  // Soft background floor removal & contrast stretch
  let minV = 255, maxV = 0;
  for (let i = 0; i < 784; i++) {
    if (gray[i] < minV) minV = gray[i];
    if (gray[i] > maxV) maxV = gray[i];
  }
  const floor = minV + (maxV - minV) * 0.12;
  const span = Math.max(10, maxV - floor);
  const out = new Uint8Array(784);
  for (let i = 0; i < 784; i++) {
    const norm = Math.max(0, (gray[i] - floor) / span);
    out[i] = Math.min(255, Math.round(norm * 255));
  }
  return autoCenter ? centerMNISTImage(out) : out;
}

/**
 * Load and cache binary & JSON assets for the observatory.
 */
export class ObservatoryStore {
  constructor(baseUrl = "./data") {
    this.baseUrl = baseUrl;
    this.manifest = null;
    this.galleryMeta = null;
    this.galleryBytes = null;
    this.epochCache = new Map(); // `${modelId}:${epoch}` -> { analysis, model }
    this.corrCache = new Map();  // corr_file -> ArrayBuffer
  }

  async init() {
    const manifestRes = await fetch(`${this.baseUrl}/manifest.json`);
    if (!manifestRes.ok) throw new Error(`Failed to load manifest.json (${manifestRes.status})`);
    this.manifest = await manifestRes.json();

    const [gMetaRes, gBinRes] = await Promise.all([
      fetch(`${this.baseUrl}/${this.manifest.gallery.meta_file}`),
      fetch(`${this.baseUrl}/${this.manifest.gallery.bin_file}`),
    ]);
    this.galleryMeta = await gMetaRes.json();
    this.galleryBytes = new Uint8Array(await gBinRes.arrayBuffer());
    return this.manifest;
  }

  getGalleryImage(index) {
    const offset = index * 784;
    return new Uint8Array(this.galleryBytes.buffer, offset, 784);
  }

  getDigitMeanImage(digit) {
    return new Uint8Array(this.galleryMeta.digit_means[digit]);
  }

  async loadModelEpoch(modelId, epoch) {
    const key = `${modelId}:${epoch}`;
    if (this.epochCache.has(key)) return this.epochCache.get(key);

    const modelSpec = this.manifest.models.find((m) => m.id === modelId);
    const epInfo = modelSpec.epoch_info[String(epoch)];
    const [analysisRes, weightsRes] = await Promise.all([
      fetch(`${this.baseUrl}/${epInfo.analysis_file}`),
      fetch(`${this.baseUrl}/${epInfo.weights_file}`),
    ]);
    const analysis = await analysisRes.json();
    const weightsBuf = await weightsRes.arrayBuffer();
    const model = unpackWeights(weightsBuf, analysis.weights, analysis.depth);

    const bundle = { spec: modelSpec, analysis, model };
    this.epochCache.set(key, bundle);
    return bundle;
  }

  async loadLayerCorr(corrFile) {
    if (this.corrCache.has(corrFile)) return this.corrCache.get(corrFile);
    const res = await fetch(`${this.baseUrl}/${corrFile}`);
    if (!res.ok) throw new Error(`Failed to load ${corrFile}`);
    const buf = await res.arrayBuffer();
    this.corrCache.set(corrFile, buf);
    return buf;
  }
}
