# Build Report — ChunkLab (2026-07-29)

## Idea selection

**Discover.** Profiled the existing GitHub portfolio (~90 shipped "Lab" apps) to avoid duplication, then researched what is trending on X and across Bay Area AI labs in late July 2026. A dedicated research pass surfaced a top-6 shortlist (Sakana error-diffusion / no-backprop learning, Byte Latent Transformer entropy patching, the Free Transformer, Power Retention, Native Sparse Attention, Nested Learning).

**Select.** Scored on Novelty (3×), Feasibility (3×), Wow (2×), Learning (2×), Utility (1×). Winner: **tokenizer-free dynamic chunking (H-Net)**, arXiv:2507.07955.

Why it beat the field:
- **Genuinely novel niche** — none of the ~90 prior labs touch tokenization, byte-level modeling, or chunking.
- **Fresh & viral** — Albert Gu's "end of tokenization" thread was one of the most-discussed architecture posts of the year; tokenizer-free is a core 2026 Bay Area thesis.
- **More novel than the runner-up** — H-Net *learns* boundaries end-to-end, whereas BLT (candidate #2) uses a fixed entropy heuristic. I folded BLT entropy patching in as a *baseline module*, so the lab covers the whole tokenizer-free family (BPE → entropy → learned) rather than one point on it.
- **Real in-browser computation** — the routing module is small enough to train live on a hand-written autodiff engine, which is the bar this series holds.

## What shipped

Single `index.html`, zero dependencies, six interactive modules, dark UI matching the series design system. A compact reverse-mode tensor-autodiff engine powers real training in three of the modules.

## De-risking (before any UI)

Built and tested the core in a throwaway node harness first:
- Autodiff gradient check: analytic vs numeric agree to 1e-5. ✅
- Supervised cosine router → 100% word-boundary accuracy; discovers `|the |quick |brown |fox …`. ✅
- Ratio loss drives compression to target (N=4 → measured ≈ 3.9). ✅
- **End-to-end unsupervised** mini H-Net: boundaries emerge at word starts from the LM objective alone; loss 3.5 → 0.34. ✅

Only after those passed did I write the production app.

## Testing

- **Syntax:** extracted the `<script>` and validated with `new Function(script)`.
- **Headless runtime:** executed the full script under a mocked DOM/canvas — every module's load-time computation (BPE, entropy, H-Net build/forward, showdown training) ran clean.
- **Training dynamics in-app:** drove the real step functions headlessly — M3 supervised 0.09→0.00 (100% acc), M3 ratio → avg chunk 3.95, M4 end-to-end 3.47→0.75 bits/byte, boundaries emerging on word starts.
- **Real browser (Playwright/Chromium):** clicked through all six tabs, trained the router and the H-Net, ran the showdown — **zero console errors**. Screenshots captured for every module.

## Bugs found & fixed

1. **Hidden-canvas zero-width render.** Canvases drawn at load while their tab was `display:none` had `clientWidth == 0`, so Module 2's entropy plot came up blank. Fix: redraw on tab activation (added Module 2 to the tab-switch handler; Modules 3/4/6 already redrew).
2. **Flat entropy signal.** Add-1 (Laplace) smoothing over the full alphabet flattened the predictive distribution, so every position read as high-entropy and *every* byte became a patch boundary. Fix: dropped the smoothing pseudo-count to 0.02, which keeps well-attested contexts peaked (low entropy) and makes novel contexts spike — restoring the word-boundary contrast. Verified offline that word-start entropy (2.27) now cleanly exceeds mid-word (1.69); default threshold retuned to 2.0.

## Metrics (representative live run)

| Module | Result |
|--------|--------|
| Router (supervised) | 100% word-boundary accuracy |
| Router (ratio loss, N=4) | avg chunk ≈ 3.95, no labels |
| End-to-End H-Net | ~3.5 → ~0.7 bits/byte; compression 6–7× |
| Emergent boundaries | migrate onto word starts unsupervised |

## Notes for next time

- Always redraw canvases on tab-activation — never rely on the load-time draw for hidden panels.
- Entropy/statistics demos need a **repetitive** corpus and **light** smoothing, or the signal washes out; validate the discriminative gap offline before wiring the UI.
- De-risking the numerical core in node before touching the DOM saved a lot of time and caught the smoothing issue conceptually early.
