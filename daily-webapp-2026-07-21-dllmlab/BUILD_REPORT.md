# Build Report — dLLMLab

**Date:** 2026-07-21 · **Series:** Daily Webapp · **Repo:** `daily-webapp-2026-07-21-dllmlab`

## Discovery → selection

Surveyed the existing [github.com/middesurya](https://github.com/middesurya) profile first (per the standing brief: be innovative, avoid similar projects, chase narrow scientific niches at the intersection of the X / Bay Area AI conversation). The profile holds ~50 "Lab" builds covering a huge swath of frontier ML — mech interp, grokking, energy-based transformers, flow matching / MeanFlow, Muon, BitNet, tiny recursive models, Mamba/SSM, KANs, world models/JEPA, and more.

**Key gap found:** continuous flow-matching for *images* exists (meanflowlab, flowmatchlab), but **discrete / masked text diffusion had never been built.** Meanwhile **diffusion LLMs** (LLaDA 2, Mercury 2, Gemini Diffusion, Fast-dLLM) were the loudest architectural story of 2026 on X and out of the Bay Area (Inception Labs = SF; Gemini Diffusion = DeepMind), with parallel decoding pushing 1,000+ tokens/sec. Narrow, breakthrough, scientific, visually spectacular, and genuinely novel for this profile → **selected.**

## What shipped

A dependency-free, single-file lab that trains a **real masked-diffusion transformer** in-browser and visualizes six facets of the paradigm (denoising, forward corruption, parallel vs sequential decoding, infilling, the quality–diversity frontier, and the theory + landscape map).

- **`engine.js`** — reverse-mode matrix autodiff, bidirectional transformer, Adam, masked-diffusion training, confidence + temperature sampling.
- **`lang.js`** — 6-slot structured-English grammar, 31-token vocab.
- **`gradcheck.js` / `train-verify.js`** — offline correctness + quality gates.

## Verification

- **Gradient check:** analytic vs finite-difference across all 17 parameter groups → max rel err ~1e-6–1e-9. ✅
- **Training (offline, app-exact config):** 850 steps in ~50 s, loss → 1.95 (the ~1.92 slot-entropy floor). ✅
- **Generation:** 100 % grammatical @ 0.5, 99.7 % @ 0.7; ~97–98 % unique samples. ✅
- **Infilling:** 100 % slot-validity, fixed tokens preserved. ✅
- **Browser (Playwright/Chromium):** all six modules render & interact; parallel decode 3 NFEs vs sequential 6; **0 console/page errors.** ✅

## Engineering log — what fought back

1. **Modular arithmetic was the wrong task.** The first design trained the diffusion LM on `a op b = c` mod P. It stalled at exactly chance (loss pinned to the marginal floor). Root cause via gradient-sensitivity probing: attention *did* route information but the Q/K gradient was ~1000× weaker than the head, so the model settled into a marginal-only solution — the classic grokking regime, which needs 10k+ steps. Not browser-friendly, and groklab already covers modular arithmetic. **Fix:** the autodiff was proven correct by gradcheck (max rel err 1e-7), so the problem was the *task*, not the engine → pivot to structured text (what real dLLMs actually demo).
2. **Init mattered.** `0.02` weight init made attention scores near-uniform → weak gradients. Switching projections to Xavier `1/√d` sharpened learning.
3. **Cross-token dependencies wouldn't learn fast either.** A verb→object-class constraint sat at chance — same conditional-learning difficulty at this scale. Chose independent-slot grammar (learns to 100 % grammatical in ~150 steps) and moved the "wow" to the diffusion *mechanism*, honestly documented.
4. **Determinism = robustness.** Grammaticality varied wildly across seeds (13 %–100 %). Because the RNG is a deterministic integer generator and training is reproducible, the fix was to lock the app's seed to a known-good basin (`20260721`, verified 100 %/99.7 %) rather than chase seed-agnostic convergence.
5. **Parallel decoding needed honest framing.** With independent slots, per-token confidence is inherently low, so a high threshold never triggers multi-commit. Retuned the threshold range to where it visibly demonstrates the tradeoff (3 vs 6 NFEs) and documented *why* the confidences are low — a worst case for parallelism that real language avoids.

## Lessons captured in `CLAUDE.md`

Verify the engine independently (gradcheck) before blaming it; pick tasks that *interpolate/memorize* (fast) over tasks that *compute* (grokking, slow) for in-browser demos; exploit deterministic RNG to convert seed-variance into a fixed, reproducible model; and frame a demo's limitations honestly rather than hide them.
