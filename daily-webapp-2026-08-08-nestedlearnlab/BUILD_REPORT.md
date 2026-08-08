# Build Report — NestedLearnLab (2026-08-08)

## Idea selection

Scanned the full GitHub profile (100 repos, all reviewed). The signature is a long series of
**"…Lab" interactive ML research laboratories** — each trains/visualizes a cutting-edge architecture in
the browser (recent: Free Transformer, Differential Transformer, Continuous Thought Machine, Tiny Recursive
Model, BitNet, grokking, Energy-Based Transformers, MeanFlow). To avoid duplication I explicitly excluded
every topic already covered.

**Chosen topic: Nested Learning + HOPE** (Behrouz, Razaviyayn, Zhong & Mirrokni — Google Research,
NeurIPS 2025, arXiv:2512.24695). Verified via web search that it is (a) genuinely trending on X and in
Bay-Area AI discourse late-2025/early-2026, (b) a real breakthrough (reframes deep learning as nested
optimization; solves catastrophic forgetting), and (c) **not present anywhere in the existing profile**.
It is scientific, narrow-niche, and unusually visual — a strong fit for a live-computation lab.

## What was built

A dependency-free, single-page interactive lab with **6 modules, each running real computation**:

1. Optimizers as associative memories (live 2D descent, memory kernels).
2. Continuum Memory System (multi-timescale reconstruction via least-squares readout).
3. Catastrophic Forgetting Arena (real MLP + manual backprop, sequential A→B).
4. Self-modifying fast-weight memory (delta rule at inference time).
5. Nested clocks (animated frequency spectrum + multi-rate tracking experiment).
6. HOPE long-context benchmark (continuum of banks vs single leaky memory).

Stack: vanilla JS + Canvas. `core.js` (RNG, linalg, MLP+backprop, plotting) + `m1..m6.js` + `app.js`.

## Testing

- `node --check` on all 8 JS files → clean.
- Headless Chromium (Playwright) smoke test loading the page and exercising all 6 tabs → **zero console/page errors**, screenshots captured and visually verified for every module.

## Bugs found & fixed during QA (this is where the real work was)

- **Module 3 (centerpiece) initially showed no effect** — both SGD and "nested" forgot Task A equally.
  Root cause: the L2-toward-anchor consolidation was ~100× too weak and the slow memory kept tracking
  during Task B (so it forgot A too). Fix: **freeze the consolidated memory at the A→B boundary** and
  rescale λ (offline swept λ∈[0.5…16] with a Node simulation of the exact training loop). Landed on
  λ=3 → nested retains Task A at **82%** vs SGD's **60%**, while still learning Task B at 76%. Reframed
  the narrative honestly as the **stability–plasticity trade-off** (a slider), not a free lunch.
- **Module 5 spectrum was worse than a single clock** — a naive *mean* of multi-rate trackers had MSE
  0.164 vs oracle-single 0.029. Replaced with a **ridge least-squares combination** of the trackers
  (fit to observations, ridge = 0.1·T to stop noise overfitting). Swept ridge offline; result now
  matches the oracle-tuned single rate at mid-noise and stays within ~2× everywhere — an honest win.
- **Module 6 was at chance** (HOPE 14% ≈ baseline 13%) — capacity bug: N=44 pairs in a d=10 memory
  vastly exceeds associative capacity (~d), so *both* models fail. Swept (N, d, leak) offline; set
  N≈d (16/16). Now HOPE **70%** mean recall vs baseline **41%**, and **46% vs 6%** on the oldest third
  of the context — a dramatic, correct demonstration.

Lesson reinforced: for these labs the science only lands if the toy is tuned so the claimed effect is
*actually visible*. Offline Node simulations of the exact in-browser math were the fastest way to tune.

## Deployment notes

Built and committed to the designated branch of the `Daily-web-apps` repository. `vercel.json` is
`{"cleanUrls": true}` (per the static-site lesson: no catch-all rewrites, no `fetch()` — all data is
computed inline). GitHub-repo-creation and Vercel deploy from the skill's publish flow were not run in
this environment (no `gh`/`vercel` CLI available and GitHub access is scoped to this repo only).
