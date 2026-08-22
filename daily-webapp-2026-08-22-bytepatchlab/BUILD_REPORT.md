# BUILD REPORT — BytePatchLab (2026-08-22)

## What shipped
A dependency-free, fully client-side interactive laboratory for **tokenizer-free language
modeling**, covering the Byte Latent Transformer (entropy patching) and H-Net (dynamic
chunking). Six modules, all running on models trained live in the browser.

## Verification
- **Syntax:** `node --check` on all four JS files — clean.
- **Core math (Node smoke test):**
  - N-gram bits/byte drops with order: 3.27 → 1.92 → 1.00 → 0.57 (orders 1–4). ✓
  - Neural byte-LM loss descends (real backprop): ~5.9 → ~4.35 bits over 8 epochs. ✓
  - BLT patching produces varied, adaptive patches. ✓
  - Greedy BPE learns merges and encodes ("the tokenizer" → 3 tokens). ✓
  - H-Net cosine routing produces a tunable, non-degenerate hierarchy. ✓
- **End-to-end (Playwright/Chromium):** all 6 modules render, neural training runs
  (12,520 SGD steps), sliders/attacks/text edits update live, **0 page errors**
  (only Google-Fonts connection reset in the offline test sandbox — has system fallbacks).
- Screenshots captured for every module.

## Key technical decisions & pitfalls solved
1. **N-gram as the canonical entropy engine (not the neural net).** The tiny neural model
   is too small to give discriminative entropy (~flat 4 bits) → threshold patching fired on
   every byte. Fix: modules 2–6 always use the robust interpolated n-gram; the neural net
   stays a genuine "train a real net, watch loss fall" demo you can compare in the probe.
2. **H-Net router representation.** Predictive-distribution and raw neural-hidden vectors
   gave near-uniform cosine dissimilarity (τ flipped all-or-nothing). Fix: a **recurrent
   EMA of contextual distributions** (faithful to H-Net's Mamba encoder) + **z-score→logistic**
   normalization so τ is a smooth boundary-rate control. Non-degenerate, morpheme-like chunks.
3. **Robustness framing honesty.** Initial "who fragments more" metric could favor either
   side (n-gram wasn't trained on accented bytes). Reframed to the _true_ BLT win: BPE
   **OOV single-byte fallbacks** explode under attack (e.g. 10 → 42, 4.2×) while BLT is
   vocab-free (0 by construction).
4. **State persistence on resize.** Full-page screenshot (viewport resize) fired the resize
   handler and wiped the robustness attack. Fix: store the perturbed text and re-render from
   it instead of resetting.
5. **UTF-8 byte ↔ character alignment.** Byte-accurate patches mapped back to whole
   characters for clean rendering (each char joins the patch of its first byte).

## Adherence to build lessons
- ✓ No `fetch` — all data inline in `corpus.js`.
- ✓ Static `vercel.json` = `{"cleanUrls": true}` only.
- ✓ JS syntax validated before commit.
- ✓ No dead code paths with hidden errors.
- ✓ HTTPS remotes for git.

## Ideas for next iterations
- Add a real (small) 1-layer byte transformer with attention for the entropy model.
- Let users paste their own corpus and download the trained n-gram/BPE.
- Add a "patch → latent → decode" mini generation loop to show end-to-end BLT inference.
