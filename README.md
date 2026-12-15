# MNIST · Interactive 3D Neural Network

A minimalist interactive 3D neural network visualization for a trained 4-layer MNIST MLP (`28×28 → 256 → 256 → 256 → 256 → 10`, 97.98% test accuracy), running live in the browser with WebGL (Three.js).

**Live Demo:** https://kartikgar.github.io/mnist-neural-swarm/

## Interactions

- **Draw or pick any digit**: Draw directly in the corner pad, click `0–9` to cycle through 200 real MNIST test digits, click `Random`, or drag & drop / upload your own digit image.
- **Explore the 3D chunk**: Drag to orbit 360°, Shift-drag / right-drag to pan, scroll to zoom, double-click to reset view.
- **Inspect neurons**: Hover any 3D activation cube (or output bar) to spotlight its live incoming and outgoing 3D synaptic connections; click to lock focus.
- **Compare training & correlations**: Switch between `Init`, `Ep 1`, `Ep 5`, and `Ep 20`, or toggle `Bonds` to view within-layer correlation arches (`r > 0.55`).
