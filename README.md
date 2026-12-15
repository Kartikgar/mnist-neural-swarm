# Neural Swarm — Interactive MNIST Pattern Observatory

An interactive browser-based explorer for visualizing internal activation patterns, fixed-coordinate neural constellations, percolation connectivity (`f_max(τ)`), live backpropagated gradients (`∂a/∂x`), and causal neuron ablations in trained MNIST multilayer perceptrons.

## Features

- **Real-time Client-Side Inference**: Runs trained MNIST MLPs (`d4×w256`, `d2×w128`, `d1×w64`, and the `d2×w128` Random-Label Control) directly in your browser across training epochs (`Init → Ep 1 → 2 → 5 → 10 → 20`).
- **Flexible MNIST Inputs**: Draw digits with optional canonical MNIST center-of-mass framing, browse 200 real MNIST test digits (including clean, stylized, and tricky edge cases), upload your own handwritten digit image, perturb inputs (shift, rotate, noise), or morph continuously between two digits (`A ↔ B`).
- **Fixed-Coordinate Neural Constellations**: Watch the exact same hidden neurons reconfigure across inputs, inspect 200-image per-digit constellations and 2,000-image class-residual webs, or compare two inputs in **Diff A↔B** superposition mode.
- **Deep Neuron Inspector & Live Ablation Lab**: Click any neuron to inspect its learned L1 receptive field or live backpropagated input sensitivity map (`∂a/∂x`), digit tuning curve, correlated peers, and silence individual neurons or whole clusters live.
