# CLAUDE.md — daily-webapp build memory

Autonomous daily builds by [middesurya](https://github.com/middesurya). Each is a
deep, browser-based **interactive ML research "Lab"** — from-scratch autodiff,
live in-browser training, zero dependencies, single `index.html`, shipped to its
own public repo + Vercel.

## House style (keep it consistent)

- **One static `index.html`**, no build step, no network, no external libs.
- Embed all data/logic inline as JS. Never `fetch()` in a static app.
- Dark "lab" aesthetic: monospace accents, module-by-module curriculum
  (usually 6 modules), live canvases, real trained models — never faked.
- `vercel.json` = `{"cleanUrls": true}` for static HTML apps.
- Validate JS before commit: `node -e "new Function(scriptText)"`.
- Prefer verifying the numeric engine **offline in node** (gradient checks +
  multi-seed training) *before* wiring the UI. Then headless-render with
  Playwright/Chromium to confirm zero console errors and that canvases draw.

## Portfolio — DON'T duplicate

30+ Labs already cover: attention variants (DeltaNet, differential, free
transformer), diffusion/flow (DiffLM, MeanFlow), world models/JEPA, TTT,
optimizers (Muon), quantization (BitNet), mech-interp (SAEs, circuits,
attribution, steering — `mechinterplab`), grokking, KANs, geometric/hyperbolic/
tropical nets, protein LMs, memristors, alignment, emergent comm, gaussian
splatting, criticality, thermodynamic training, recursive/latent reasoning.
**2026-08-21:** MoE routing (`moelab`). Check the profile before picking.

## Hard-won technical lessons

### MoE / routing (moelab)
- **Top-k gate multiplier must be the RAW softmax prob, not renormalized.**
  Renormalizing the selected top-1 gate to 1.0 makes the router's softmax cancel
  out of the forward pass → `‖dWr‖ ≈ 1e-12` → the router never learns. Use the
  Switch/DeepSeek form: `y = Σ_e (prob_e · mask_e) · expert_e`.
- **Auxiliary load-balance loss really does tax accuracy** — that's the point of
  aux-loss-free balancing, so show it honestly (don't hide the tradeoff).
- **Balancing prevents collapse; it can't make redundant experts useful.** With
  NE > K the extra experts stay dead under every scheme. Demo balancing with
  NE = K so the effect is real and reliable.
- A **proportional** gradient-free bias update `u·(load̄−load_e)/load̄` converges
  far faster than DeepSeek's `sign(·)` in a short in-browser run, same principle.
- Dense-compute all experts (small NE) to keep routing fully differentiable —
  avoids sparse-index autograd. Fine at toy scale.

### General autodiff-lab engine
- Reverse-mode over 2-D Float64 tensors; backprop by topological sort from loss.
- Always finite-difference gradient-check every op group (target < 1e-4) before
  building anything on top. Catches sign/broadcast bugs instantly.
- Tune defaults from **measured multi-seed runs**, not guesses — variance in tiny
  models is large; a single seed lies.

## Ship checklist
1. `node` gradient-check + multi-seed training passes.
2. `new Function(script)` syntax check passes.
3. Playwright headless render → 0 errors, canvases draw, training advances.
4. README + SPEC + BUILD_REPORT written.
5. `vercel.json` present. Commit → `gh repo create middesurya/daily-webapp-DATE-name --public` → `vercel --prod`.
