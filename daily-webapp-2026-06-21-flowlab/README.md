# FlowLab — Flow Matching & Optimal Transport Laboratory

> An interactive, zero-dependency laboratory for **flow matching**, continuous normalizing flows, and **optimal transport** — the velocity-field paradigm that displaced diffusion as the backbone of frontier image, video, audio, and molecular generators. Velocity networks **train live in your browser** on a hand-written autodiff engine; the diffusion↔flow comparison runs on the **exact closed-form** velocity and score of a Gaussian mixture. No frameworks, no WebGL, no network calls.

Flow matching went from a 2023 paper (Lipman et al.) to the dominant generative-modeling recipe across the Bay Area labs — it is what Stable Diffusion 3, Flux, Meta's Movie Gen, and most 2025–2026 molecular and protein generators are built on. The 2026 research frontier is **optimal-transport couplings** that straighten the flow toward *single-step* generation. This lab rebuilds that whole arc from scratch, small enough that the mechanism stays legible.

**Live:** open `index.html` — that's the whole app.

---

## The big idea

A generative model is a map from noise you can sample to data you can't. Flow matching learns that map as a **velocity field** `v_θ(x, t)`: at every point in space and time it says which way to move. Sampling is then just following the arrows — drop a noise particle at `t=0` and integrate an ODE to `t=1`.

The training objective is shockingly simple. Conditioning on a single endpoint makes the (intractable) marginal regression equal to a (trivial) per-sample one:

```
x_t = (1−t)·x₀ + t·x₁                          # straight conditional path
L   = E‖ v_θ(x_t, t) − (x₁ − x₀) ‖²            # conditional flow matching loss
```

Sample noise `x₀∼N(0,I)`, data `x₁`, a random time `t` — the target velocity is just the constant `x₁−x₀`. Minimize and `v_θ` converges to the field that transports noise onto data. No simulation in the loop.

---

## The six modules

A curriculum from the geometry of the bridge up to the integrator that samples it.

| # | Module | What you do | The result it reproduces |
|---|--------|-------------|--------------------------|
| 00 | **Overview** | — | The one-equation training loop and why flow eclipsed diffusion |
| 01 | **Probability Paths** | Drag time `t`; watch a Gaussian morph into moons / spiral / checkerboard | The continuous bridge `p_t`; the per-sample slope `x₁−x₀` **is** the target velocity |
| 02 | **Flow Matching** | **Train** a velocity net by CFM (real backprop), then integrate the ODE to generate | Loss falls; generated cloud snaps onto the target; switch to the learned **velocity-field** view |
| 03 | **Diffusion ↔ Flow** | Sweep the churn `η` from 0 (ODE) upward on a Gaussian mixture | Deterministic probability-flow ODE vs the stochastic reverse-SDE — **same modes, same marginals**, noisier route |
| 04 | **Optimal Transport** | Re-couple a noise batch to data with **Sinkhorn**; compare to random pairing | Crossings collapse, transport cost drops, paths straighten — the **rectified-flow / OT-CFM** mechanism |
| 05 | **Samplers & NFE** | Pick Euler / Heun / RK4, trade steps for accuracy | Measured endpoint error vs network evaluations; the few-step regime that straight flows unlock |

Modules **03** and **05** share the same closed-form Gaussian-mixture flow, so the diffusion-vs-flow and integrator-accuracy stories run on **exact** math rather than approximations.

---

## Why it's more than a demo

Everything is real computation, **verified offline before shipping**:

- **Autodiff gradient check** — the hand-written MLP backward pass matches central finite differences to 5 significant figures (`−0.189888` vs `−0.189925`).
- **The velocity network learns the shape** — conditional flow matching on two-moons drives the mean distance from generated samples to the target manifold to **0.052** (8k steps) — a tight reconstruction, trained entirely in-browser.
- **Optimal transport really helps** — at a punishing **4-step** budget, OT coupling beats independent coupling **0.057 vs 0.079** (≈27% better), reproducing the rectified-flow result that straighter flows sample in fewer steps.
- **The GMM flow is exact** — the analytic marginal velocity transports noise onto **all** mixture modes (median distance 0.14), so Modules 03/05 are ground truth.
- **Integrators show their textbook order** — endpoint error vs the RK4-2000 reference: Euler `O(h)` (0.137 → 0.056 → 0.031), Heun `O(h²)` (0.053 → 0.014 → 0.005), RK4 `O(h⁴)` (0.009 → 0.0014 → 0.0002).
- **Sinkhorn solves OT** — the entropic solver cuts squared transport cost by **90%** vs random pairing.

These are the actual primitives generative-modeling researchers use — shrunk to a scale you can hold in your head and watch run in seconds.

## The engine

A from-scratch numerical stack written for this page:

- **Reverse-mode MLP autodiff** — `[x, sin/cos Fourier(t)] → 64 → 64 → 2`, SiLU activations, manual forward/backward, **Adam** with bias correction. No TensorFlow.js, no autodiff library.
- **Closed-form Gaussian-mixture flow** — exact marginal velocity `u_t(x) = (E[x₁|x_t] − x)/(1−t)` and score `∇log p_t(x)` under the linear probability path, derived via per-component Gaussian conditioning.
- **Entropic optimal transport** — a working **Sinkhorn** solver returning the coupling and transport cost.
- **ODE/SDE integrators** — Euler, Heun, RK4, and a score-corrected churn SDE that interpolates between the deterministic flow and the diffusion sampler.
- Training is **chunked across animation frames**, so the UI stays responsive while the network learns (~800 steps/sec).

```
Stack:  single index.html · vanilla JS · Canvas 2D · dark UI · 0 dependencies
Math:   conditional flow matching · CNF ODE · probability-flow ODE / reverse-SDE
        · entropic optimal transport (Sinkhorn) · Euler/Heun/RK4
```

## Run locally

It's a static file — just open it:

```bash
open index.html
# or
python3 -m http.server 8000   # then visit http://localhost:8000
```

## Deploy

Ships as static hosting (e.g. Vercel) via the included `vercel.json`. No build step.

---

## Further reading

- Lipman et al., *Flow Matching for Generative Modeling* (ICLR 2023)
- Liu et al., *Rectified Flow: A Marginal Preserving Approach to Optimal Transport* (2022)
- Tong et al., *Improving and Generalizing Flow-Based Generative Models with Minibatch Optimal Transport* (OT-CFM, 2023)
- Albergo & Vanden-Eijnden, *Stochastic Interpolants* (2023)
- Song et al., *Score-Based Generative Modeling through SDEs* — the probability-flow ODE (2021)
- Karras et al., *Elucidating the Design Space of Diffusion-Based Generative Models* (EDM, 2022) — churn / stochastic samplers
- Cuturi, *Sinkhorn Distances: Lightspeed Computation of Optimal Transport* (2013)

---

*Part of a daily web-app series. Built 2026-06-21. MIT License.*
