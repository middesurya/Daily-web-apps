# BUILD REPORT — NestedLearnLab (2026-08-17)

## What shipped

A single-file, zero-dependency interactive lab reproducing six specific claims from **Nested Learning** (Google Research, NeurIPS 2025). All computation is real and runs live in-browser on a hand-written tensor/MLP core. Verified end-to-end with Playwright + standalone Node reproductions of the math.

Final verified module results (default settings):

| Module | Headline metric | Result |
|--------|-----------------|--------|
| 01 Optimizers = Memory | deep-optimizer MSE gain over momentum | **2.10×** |
| 02 Continuum Memory | CMS MSE vs single-rate | **12.8×** lower |
| 03 Test-Time Memory | recall of 14 keys in 16-dim memory | **89.5%** |
| 04 Catastrophic Forgetting | Task-A retention (continuum − single) | **69% vs 26% → +43 pts** |
| 05 Nested Levels · HOPE | recall lift 1→3 levels | monotone, **+4.1 pts** |
| 06 Recall Benchmark | attention / linear / continuum @60 pairs | **100% / 31% / 43%** |

## Bugs found & fixed during the build (the useful part)

1. **Canvas can't read CSS variables — this silently kills all multi-series charts.**
   `ctx.strokeStyle = "var(--a)"` is invalid; the canvas keeps its previous color, so every line renders identically (looked like one gray blob). Fix: resolve palette to real hex strings for *all* canvas draw calls. CSS `var()` is fine only for DOM styles. This is the single highest-impact rendering bug and easy to miss because there's no error.

2. **A bias term + a surprise-gated learning rate destroys a linear associative memory.**
   Module 03's recall was stuck at ~16% (near chance) while an identical bias-free Node prototype hit 90%. Root cause: the shared output **bias** never lets the residual (surprise) drop, so the gated LR stays high and keeps overwriting other keys. Associative memories (delta rule / Titans) have **no output bias** — added a `bias:false` mode to `Dense`/`MLP`. Lesson: match the reference architecture exactly; a "harmless" extra parameter can break the dynamics.

3. **Verify the *science*, not just that it renders.** First green run had Module 4's continuum *worse* than the baseline, Module 5's depth *hurting* recall, and Module 6's attention at 32%. Each was a real dynamics bug (tasks at chance, adaptive rule overshooting, softmax not sharp enough). Prototyping the exact math in Node — cheap, fast, deterministic — was far more efficient than iterating in the browser and caught every one.

4. **Headless `requestAnimationFrame` is throttled (and it's not the same as "stuck").** In headless Chromium, rAF fires only a handful of times per second, so animated modules look frozen at their first frame in automated tests even though they complete instantly for a real (focused) user. Distinguish real bugs from throttling by (a) instrumenting a frame counter and (b) running the module's compute synchronously in Node for ground truth. Also: bump per-frame work so animations converge in few frames, robust to throttling.

5. **Don't ship a mechanism that doesn't work — cut it.** A deep (tanh-MLP) test-time memory couldn't be trained to good recall by SGD in ~100 in-browser steps (got ~8%). Rather than fake it, removed the toggle; the bias-free *linear* memory demonstrates the module's actual claims (capacity + forgetting) cleanly at 90%.

## Process notes

- Checked the full GitHub profile first (~60 prior "-lab" builds) to avoid duplication. Nested Learning is genuinely uncovered and distinct from the adjacent TTT / Muon / Hopfield labs — it *unifies* their ideas one level up.
- Chose the topic for freshness (NeurIPS 2025, viral on X as a "transformer successor") + Bay Area (Google Research) + narrow niche (continual learning / associative memory), per the brief.

## Time

~1 session. Majority spent on getting the *dynamics* correct (Modules 3–6), which is where the value is — anyone can render a chart; the point is that the chart tells the truth.
