# BUILD REPORT — DiffuLM Lab (2026-07-27)

## What shipped

A single self-contained `index.html` implementing an interactive **diffusion language model** laboratory: a real masked-discrete-diffusion bidirectional transformer that trains live in the browser (hand-written autodiff), plus six modules covering the forward masking process, live training, parallel denoising, the steps↔quality tradeoff, text infilling, and an any-order-vs-left-to-right comparison. Engine (`core.js`) is reproducible headless via `verify.js`.

## Process

1. **Profile scan (dedup):** Enumerated all ~100 repos on `github.com/middesurya`, including **75** prior `daily-webapp-*` labs. Confirmed the recurring genre (in-browser "train a real frontier model" labs) but that **none** targets *discrete diffusion for text* — all prior labs are autoregressive/other. Picked the uncovered, X-trending niche.
2. **Trend check:** Web search confirmed diffusion LMs (LLaDA, Mercury, Gemini Diffusion) as *"one of the hottest research directions"* of mid-2026.
3. **Science first:** Built the autodiff + bidirectional transformer + masked-diffusion training/generation as a Node module and **verified it learns** (grammaticality, steps-vs-quality, infilling agreement) *before* writing any UI.
4. **Config tuning:** Swept d/heads/steps/lr for browser-friendly speed; settled on d=48, 3 heads, 2 layers, lr=4e-3, batch 16 (~100% valid at 700 steps in ~35 s).
5. **UI:** Six-module tabbed app matching the house dark aesthetic; Canvas visualizations; chunked training loop.
6. **Browser verification:** Headless Chromium smoke test across all six modules — **0 console errors** — plus screenshots.

## Key results (verified)

| Metric | Value |
|---|---|
| Unconditional grammaticality (700 steps) | ~100% |
| Valid @ T=1 / T=2 / T=4 | ~37% / ~85% / ~99% |
| Confidence-first vs random remasking | dominates at every T |
| Infill agreement (pin plural noun → plural verb) | 100% |
| Infill right→left (pin sing. verb → sing. noun) | 100% |
| In-browser train time to ~100% | ~35 s |
| Bundle | one `index.html`, 0 dependencies |

## Lessons (for CLAUDE.md)

- **Verify the science in Node before building UI.** Catching learnability/agreement offline saved rebuilding around a broken model. The `core.js` (shared) + `verify.js` (headless) + inline-into-`index.html` pattern gives a reproducible, single-file deliverable.
- **Seed matters for tiny models.** A hardcoded seed can land in a weak basin (one seed gave non-monotone T-curves at ~83%); pick/verify a robust seed rather than trusting the first.
- **Pick metrics users can read.** Swapped a "masked-token accuracy" gauge (caps ~48% because many masked tokens are legitimately underdetermined) for a **valid-sample %** that climbs 0→100% and matches what the samples panel shows.
- **Lazy-built tab panels need visibility reconciled on build**, not only on re-select — a freshly built "needs-trained-model" panel otherwise ignores a model trained on a different tab.
- **Chunk training across `requestAnimationFrame`** (few steps/frame) so live training never freezes the page; the loop survives tab switches because panels are hidden, not destroyed.
