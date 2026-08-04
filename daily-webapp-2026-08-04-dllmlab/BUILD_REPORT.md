# BUILD REPORT — dLLMLab

**Date:** 2026-08-04 · **Build time:** ~1 session · **Result:** shipped, 0 runtime errors

## What was built

A dependency-free, single-file web app that trains a **real masked diffusion language model** in the
browser (hand-written reverse-mode autograd) and exposes six interactive modules to explore how diffusion
language models generate text by parallel denoising.

## Engineering log — bugs found & fixed (all caught before shipping)

1. **Double-softmax in the loss.** `maskedCE` first ran `rowSoftmax` as an autograd node *and* injected the
   softmax-CE gradient `(p − onehot)`, so the softmax Jacobian was applied twice. Gradient check failed at
   rel-error 1.0. Fix: compute softmax internally (non-graph) and write `(p − onehot)` straight to the logits.
2. **Embedding closure captured a reassigned variable.** The token/positional embedding's `_backward` closed
   over `let x`, which the residual blocks reassign — so it read the wrong tensor's gradient and `tok`/`pos`
   grads came out zero. Fix: bind the embedding to a stable `const`. → grad check passed at **2.2e-7**.
3. **Training instability from `1/t` loss weighting.** LLaDA's `1/t` weight explodes when `t ≈ 0.02` (weight
   ~50×), spiking the loss to 11+. Fix: clamp mask rate to `U(0.1, 0.9)` and use uniform masked-CE — a stable
   MDLM surrogate.
4. **Weak scientific signal.** The first grammar's constraints held "by default", so validity plateaued at
   ~50% and step-count barely mattered. Redesigned the grammar around a **strong bidirectional equality
   constraint (adjective concord)** + **distinct-noun inequality** → clean monotonic curve **T1:16% → T8:89%**.
5. **LR wandering.** Fixed learning rate oscillated validity (64→79→51%). Added **warmup + cosine decay** for
   stable, settled convergence.
6. **Worker scope collision.** Concatenating `engine.js` (`class Model`) and `app-core.js`
   (`const {Model}=ENG`) into one worker scope was a duplicate-declaration SyntaxError. Fix: wrap each module
   in its own IIFE at build time; hand off via `self.ENG` / `self.APPCORE`.

## Verification

- Autograd numerically gradient-checked (`test.js`): **2.2e-7** max relative error.
- Full pipeline (`test2.js`): train → sample → sweep → arena, all green.
- Headless Chromium (Playwright): all 6 tabs exercised, **0 page errors**; screenshots reviewed.

## Final numbers

- ~28k params (40d · 2L · 4h). Trains in ~40 s in-browser to **~83–91%** validity.
- Steps↔quality: **T1 16% → T8 89%** (confidence remasking).
- Arena: sequential 91% @ 8 NFE vs parallel-T4 80% @ 4 NFE → **2× fewer forward passes**.

## Lessons for next builds (see CLAUDE.md)

- Numerically gradient-check *every* from-scratch autograd before building UI — it caught two silent bugs.
- Design the toy task so the phenomenon you're teaching is the *dominant* signal, not a rare edge case.
- Inline multi-file JS into a worker via **per-file IIFEs**, not raw concatenation (scope collisions).
- `1/t` diffusion loss weights need clamping in tiny/low-batch regimes or they destabilize training.
