# DiffractLab — Diffractive Optical Neural Networks & Metasurface All-Optical AI Laboratory

**A neural network made of glass.** No transistors, no clock, no electrons doing the math — a stack of
nanostructured **metasurfaces** reshapes a beam of light so that, by the time it exits, it has already
**classified the image** encoded in it. Inference happens in the time light crosses a millimeter (~picoseconds),
at femtojoule energy.

Every diffraction pattern in this lab is a **live solution of the scalar wave equation** (the Angular Spectrum
Method), and the classifier is trained by **back-propagating through free space** — using the fact that
free-space propagation is a unitary operator whose adjoint is simply propagation in reverse.

Single self-contained HTML file. **Zero dependencies.** Open `index.html` and run.

## Why this is different

Free-space **diffractive** optics (D²NN / metasurfaces) is a distinct physical paradigm from on-chip integrated
photonics. The computation is done by light propagating and interfering in open space through learned phase
plates — not by MZI meshes on a silicon waveguide.

## The six modules

| # | Module | What it does |
|---|--------|--------------|
| 00 | **Concept** | How you do a matrix multiply with a piece of glass — with a live, real-time diffracting wavefront. |
| 01 | **Wavefront Propagator** | Young's double slit, gratings, apertures rendered as exact angular-spectrum beam-propagation maps + 2D Airy patterns. |
| 02 | **Meta-Atom Designer** | Silicon-nanodisk phase/transmission response, and building a flat **metalens** from a quantized library of meta-atoms. |
| 03 | **Layer Sculptor** | **Gerchberg–Saxton** phase retrieval: design a metasurface that paints an image in mid-air with light. |
| 04 | **All-Optical Classifier** | A real, trainable D²NN. Train phase plates by gradient descent through diffraction; watch glass learn to see (25% → ~85% on 4 pattern classes). |
| 05 | **Nonlinearity Frontier** | Linear vs. nonlinear head-to-head on a **parity** task. Linear optics (quadratic detector only) provably fails; a 2026-style intensity-filter metasurface unlocks it. Live gap: linear ~30% vs nonlinear ~100%. |
| 06 | **Optical vs Digital Arena** | The honest scorecard — where light wins (latency, energy) and where silicon wins (accuracy, flexibility, nonlinearity). |

## The physics (faithful, simplified to run at interactive speed)

- **Angular Spectrum Method** free-space propagation via FFT · transfer function · inverse-FFT; evanescent
  components dropped, making propagation a unitary partial-isometry.
- **Exact adjoint** back-propagation (propagate with conjugated transfer function) → correct gradients through
  free space; verified numerically (energy conserved to ratio 1.000).
- **Saturable-absorber** optical nonlinearity between layers (the 2026 metasurface intensity-filter idea).
- Adam optimizer on the per-pixel phase delays.

## Selected sources

- Lin et al., *All-optical machine learning using diffractive deep neural networks*, **Science** 2018.
- *Metasurface-Based Image Classification Using D²NN*, **Nanomaterials** 2024 (91.75% on digits).
- *Silicon metasurfaces filter images by light intensity*, **Nano Letters** Jan 2026 — cracking optical nonlinearity.
- *ReDON: Recurrent Diffractive Optical Neural Processor*, arXiv 2026.
- *Diffractive optical computing in free space*, **Nature Communications** 2024.

---
Built as a daily web app · 2026-07-06 · educational tool.
