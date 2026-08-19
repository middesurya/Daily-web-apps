# Build Report — NestedLearningLab (2026-08-19)

## Idea selection

Started by auditing the existing 108 repos at github.com/middesurya to avoid
duplication. The corpus is deep in ML/physics-of-ML "labs": mechanistic
interp, superposition, SAEs, TTT, Mamba, Muon, KANs, flow matching, diffusion
LMs (`difflmlab`), BitNet, Hopfield, spiking nets, and dozens of math topics.

Grounded the pick in Aug-2026 trends (web search): the two freshest un-covered
threads were **Nested Learning** (Google, NeurIPS 2025) and **tokenizer-free
H-Net/BLT**. Chose **Nested Learning** — it is the year's defining "continual
learning" architecture story, absent from the whole corpus, and it exposes
three genuinely distinct, teachable mechanisms (optimizer-as-memory, the
Continuum Memory System, and the self-modifying Hope cell) that don't overlap
with TTT/Mamba/interp labs.

## What shipped

Single-page app, zero dependencies:
- `nn.js` — reverse-mode autodiff engine + SGD/Momentum/Adam.
- `app.js` — five interactive modules with canvas visualizations.
- `index.html` — layout, copy, math.

All five module mechanisms were validated offline **before** building UI:

| Claim | Offline result | In-app |
|-------|----------------|--------|
| autodiff correct | grad-check err ≈ 1e-10 vs finite diff | self-test on load |
| CMS reduces forgetting | −29% total error, 10 seeds; protects mid slices | −38% on default seed |
| Hope recall | 98–100% within capacity | 100% at d=24,N=10 |
| Reptile meta-learning | 2.4× closer adapt vs random init | 3.6× on default |

## Key engineering lessons (fed into CLAUDE.md)

1. **Validate the scientific claim before the UI.** The headline "multi-timescale
   beats forgetting" claim *failed* on my first task design (rotating decision
   boundaries) because later tasks *contradict* earlier ones — no shared model
   can retain, so nothing helped. Rebuilt around a **consistent curve revealed
   slice-by-slice**, where slow memory can genuinely accumulate; the effect
   then appeared robustly (−29% over 10 seeds). Lesson: when a "X improves Y"
   demo shows no effect, suspect the *task*, not just the hyperparameters.
2. **Periodic full-strength updates on stale gradients diverge.** The literal
   "update block every C steps" reading of CMS blew up (1e38 losses). The
   **smooth** equivalent — per-unit learning-rate scaling — is stable and
   demonstrates the same principle. Ship the stable form.
3. **A custom autodiff `backward()` that hard-codes `grad[0]=1` silently breaks
   BCE-with-logits**, where you want to seed the output grad yourself. Added
   `backwardSeeded()`. Symptom was models stuck at exactly chance.
4. **Playwright browser path**: on this box Chromium lives at
   `/opt/pw-browsers/chromium-1194/chrome-linux/chrome` (not `.../chromium/...`);
   launch with `--no-sandbox`. Verified all modules with no console errors.
5. Kept models tiny (2–30 units) so live training is instant and the mechanism
   stays visible — consistent with the rest of the series.

## Verification

- `node -e "new Function(fs.readFileSync(...))"` — syntax OK for `nn.js`, `app.js`.
- Headless Chromium end-to-end: self-test passes, all 5 modules run, **0
  console errors**, screenshots reviewed.
