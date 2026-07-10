# FlowMatchLab — Flow Matching & Rectified Flow Laboratory

> A zero-dependency laboratory for **flow matching** and **rectified flow** — the continuous generative framework behind Flux, Stable Diffusion 3, and 2025–26's race to one-step generation. Every velocity field here is a **real neural network that trains live in your browser** on a hand-written tensor-autodiff engine. No frameworks, no WebGL, no network calls.

Continuous-time generative modeling has quietly become the default across the Bay Area image/video labs: **rectified flow** powers Stable Diffusion 3 and Flux, and the 2025–26 frontier — **MeanFlow** and **shortcut models** — is about collapsing 50 network calls into *one*. This lab rebuilds that whole arc from scratch in 2-D, small enough that the *geometry* stays legible and every model trains in seconds.

**Live:** open `index.html` — that's the whole app.

---

## The six modules

A curriculum from the object you learn, to sampling, to the tricks that make it fast.

| # | Module | What you do | The result it reproduces |
|---|--------|-------------|--------------------------|
| 01 | **Velocity Field** | Train `v(x,t)` by conditional flow matching on a 2-D distribution | The learned marginal field funnels the whole noise cloud onto the data manifold (Lipman et al., 2023) |
| 02 | **ODE Sampling** | Integrate `dx/dt = v(x,t)` from noise to data; vary the step budget | Generation as ODE integration; quality vs. step count, measured by energy distance |
| 03 | **Rectified Flow** | Re-couple noise→data and re-train (**reflow**) | Trajectory straightness **2.0 → 1.0**; 1-step energy distance **0.7 → 0.03** — few-step generation unlocked (Liu et al., 2023) |
| 04 | **OT Coupling** | Pair minibatches by **Sinkhorn optimal transport** instead of at random | Non-crossing paths, straighter marginal field, lower-variance gradients (OT-CFM, Tong et al., 2023) |
| 05 | **Diffusion ↔ Flow** | Swap the linear interpolant for a trigonometric (VP) one | Same data, same loss, same ODE — diffusion and flow are one framework under a schedule (Albergo–Vanden-Eijnden) |
| 06 | **One-Step** | Distill the multi-step flow into a direct map `g(x₀)` | A **single** forward pass matches the 50-step teacher; the teacher's own 1-step is unusable (MeanFlow / shortcut, 2025) |

---

## Why it's more than a demo

Everything is **real computation**, verified in a headless browser before shipping:

- **The field** trains by minimizing the conditional-flow-matching loss to its (nonzero) variance floor, yet learns the correct deterministic marginal velocity — confirmed by an **energy distance < 0.04** between generated and true samples.
- **Reflow** measurably straightens trajectories from **straightness ≈ 1.94 to ≈ 1.01**, dropping the **1-step** energy distance from **0.70 (unusable) to 0.032** — matching its own 50-step quality.
- **OT coupling** cuts marginal-path straightness from **≈ 2.2 (random) to ≈ 1.05**, exactly the OT-CFM effect.
- **One-step distillation** reaches **0.018** energy distance in a single network call — identical to the 50-step teacher (**0.018**), while the teacher's raw 1-step Euler scores **0.76**.

These are the actual mechanisms behind modern few-step samplers, shrunk to a scale you can watch train in seconds.

## The engine

A ~150-line reverse-mode **tensor-autodiff MLP** written for this page:

- **SiLU** hidden layers, linear output, **Adam** with bias correction, He init.
- **Conditional flow matching** with a general interpolant `xₜ = αₜ·x₁ + σₜ·x₀` (linear/rectified and trigonometric/VP schedules).
- An **Euler ODE integrator** (deterministic probability-flow sampling), a **reflow** re-coupling loop, **Sinkhorn** optimal transport for minibatch pairing, and **flow-map distillation** to one step.
- **Energy distance** and **trajectory straightness** as honest, offline-validated quality metrics.
- Training is **chunked across animation frames**, so the UI stays responsive while models learn.

```
Stack:  single index.html · vanilla JS · Canvas 2D · dark UI · 0 dependencies
Math:   MLP autodiff + Adam · CFM loss · Euler ODE · reflow · Sinkhorn OT · distillation
Data:   two-moons · spiral · 8-gaussians · ring · checkerboard
```

## Run locally

It's a static file — just open it:

```bash
open index.html
# or:  python3 -m http.server 8000   # then visit http://localhost:8000
```

## Deploy

Ships as static hosting (e.g. Vercel) via the included `vercel.json`. No build step.

---

## Further reading

- Lipman, Chen, Ben-Hamu, Nickel, Le — *Flow Matching for Generative Modeling* (2023)
- Liu, Gong, Liu — *Flow Straight and Fast: Rectified Flow* (2023)
- Tong et al. — *Improving and Generalizing Flow-Based Generative Models with Minibatch OT (OT-CFM)* (2023)
- Albergo, Vanden-Eijnden — *Stochastic Interpolants* (2023)
- Esser et al. — *Scaling Rectified Flow Transformers for High-Resolution Image Synthesis (SD3)* (2024)
- Frans, Hafner, Levine, Abbeel — *One-Step Diffusion via Shortcut Models* (ICLR 2025)
- Geng et al. — *Mean Flows for One-step Generative Modeling* (2025)
- Song, Dhariwal, Chen, Sutskever — *Consistency Models* (2023)

---

*Part of a daily web-app series exploring frontier AI/ML through things you can touch. Built 2026-07-10. MIT License.*
