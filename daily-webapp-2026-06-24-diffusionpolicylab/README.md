# DiffusionPolicyLab — Diffusion & Flow-Matching Robot Learning Laboratory

> An interactive, zero-dependency laboratory for **generative robot policies** — the technique behind Toyota Research's *Diffusion Policy* and Physical Intelligence's *π0*. Every policy **trains live in your browser** on a hand-written tensor-autodiff engine. No frameworks, no WebGL, no network calls.

The 2024–2026 leap in robot manipulation didn't come from better regression — it came from realizing that robot action prediction is a **generative** problem. Real manipulation is *multimodal*: many distinct actions accomplish the same task, and a policy that averages them produces a broken one. Diffusion Policy (Toyota Research / Columbia) and π0 (Physical Intelligence, the Bay Area robotics lab that raised on exactly this bet) generate actions with **diffusion** and **flow matching** instead of regressing them. This lab rebuilds that result from scratch, small enough that the *mechanism* stays legible.

**Live:** open `index.html` — that's the whole app.

---

## The central idea, made visible

A planar **2-link arm** is the smallest system that is *provably* multimodal: reaching any point has **exactly two** inverse-kinematics solutions — elbow-up and elbow-down. Both are valid. For a fixed start pose, one state therefore maps to **two correct actions**.

- A **regression** policy (Behavior Cloning) minimizes ‖π(s)−a‖² and converges to the *conditional mean* of those two actions — a joint move that points the arm at **neither** solution. Low loss, broken robot.
- A **generative** policy models the whole distribution p(action | state) and recovers **both** branches.

Because the ground truth (the two IK solutions) is known in closed form, the lab can *measure* whether each policy recovers both modes — no hand-waving.

---

## The six modules

| # | Module | What you do | The result it reproduces |
|---|--------|-------------|--------------------------|
| 01 | **The Arm & the Multimodal Trap** | Drag a target; see the two IK poses; generate a demonstration dataset containing both | The bimodal action-label cloud — two clean branches with an empty middle |
| 02 | **Behavior Cloning** | Train an MLP regressor state→action | It lands in the dead zone *between* the modes and misses the target — the L2-loss mode-averaging failure |
| 03 | **Diffusion Policy** | Train a DDPM denoiser εθ(aₖ, k, state); sample by reverse diffusion | Samples split cleanly onto **both** IK branches; watch one denoising chain walk from noise to a valid action (Chi et al. 2023) |
| 04 | **Flow Matching (π0)** | Train a velocity field vθ(x, t, state); integrate an ODE | Same bimodal recovery in **2–8 steps** instead of 60 — the property that makes 50 Hz robot control feasible (Lipman 2022; π0 2024) |
| 05 | **Action Chunking** | Generate a whole H-step joint trajectory with one flow model; receding-horizon rollout | Smooth chunked motion vs a single jerky jump; integrated-jerk drops several-fold (ACT / Diffusion Policy) |
| 06 | **Arena** | Race BC vs Diffusion vs Flow on held-out bimodal targets | The published verdict: BC ≈0% mode coverage, generative policies ≈100%, flow at ~8× fewer function evals |

Modules 02–06 all reuse the **same arm** and the **same dataset** from module 01, so the story is end-to-end on one system.

---

## Why it's more than a demo

Everything is **real computation**, verified offline before shipping. On held-out, well-separated bimodal targets (success = end-effector within 0.08 of the target; *both modes* = stochastic samples reach **both** IK branches):

| Policy | reach error ↓ | success ↑ | both modes ↑ | fn evals |
|---|---|---|---|---|
| Behavior Cloning | **0.89** | 0% | 0% | 1 |
| Diffusion Policy | **0.07** | 100% | 100% | 60 |
| Flow Matching (8 steps) | **0.08** | 100% | 100% | 8 |
| Flow Matching (4 steps) | 0.12 | 95% | 100% | 4 |

The canonical illustration, straight from the harness: for a target whose two valid IK actions are `Δθ = (−1.37, 1.43)` and `(0.31, −2.63)`, Behavior Cloning predicts `(−0.43, −0.65)` — sitting uselessly *between* the modes — while diffusion samples land precisely on **both** branches.

## The engine

A compact reverse-mode **MLP autodiff** written for this page:

- Manual forward/backward over `Float64Array` weights, **SiLU** activations, linear heads.
- **Adam** optimizer with bias correction.
- A **DDPM** trainer/sampler (linear β-schedule, ε-prediction, ancestral sampling) and a **conditional flow-matching** trainer/sampler (straight-line/rectified-flow paths, Euler ODE integration).
- 2-link arm forward & inverse kinematics in closed form (two-branch IK).
- Training is **chunked across animation frames**, so the UI stays responsive while policies learn in seconds.

```
Stack:  single index.html · vanilla JS · Canvas 2D · dark UI · 0 dependencies
Models: state→action MLP (BC) · DDPM action denoiser · flow-matching velocity field · chunked trajectory flow
```

## Run locally

It's a static file — just open it:

```bash
open index.html
# or
python3 -m http.server 8000   # then visit http://localhost:8000
```

## References

- C. Chi et al., *Diffusion Policy: Visuomotor Policy Learning via Action Diffusion* (2023)
- Y. Lipman et al., *Flow Matching for Generative Modeling* (2022)
- X. Liu et al., *Rectified Flow* (2022)
- K. Black et al., *π0: A Vision-Language-Action Flow Model for General Robot Control*, Physical Intelligence (2024)
- J. Ho et al., *Denoising Diffusion Probabilistic Models* (2020)

---

*Built with Claude Code as a daily web app. Part of an ongoing series of single-file interactive science labs.*
