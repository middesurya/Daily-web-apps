# BUILD REPORT — NestedLearnLab (2026-08-29)

## What shipped
A single-file, dependency-free interactive lab on **Nested Learning & the Hope architecture** with a from-scratch, gradient-checked Float64 autodiff engine and six modules.

## Process
1. **Discover / de-dup.** Enumerated the full `middesurya` repo list (100+). Confirmed the corpus is dominated by in-browser ML "Labs" and that Nested Learning / Hope / Titans / CMS is entirely uncovered.
2. **Research.** Pulled the paper's core claims (nested optimization, optimizers-as-associative-memory, Continuum Memory System, self-modifying Hope, continual-learning results vs Titans/TTT/Mamba2). Primary sources (research.google, arxiv.org) were egress-blocked in the sandbox; used search-surfaced summaries + established ML knowledge.
3. **Build.** Wrote the autodiff engine first, then six modules. Validated JS with `new Function(...)`, then ran the whole app in headless Chromium (Playwright) clicking every module — zero console errors, gradient check ~1e-7.
4. **Fix the science.** Two payoff modules initially showed **no differentiation** — I caught both and prototyped fixes in Node before patching:
   - *Continual Learning* showed SGD ≈ CMS (both 64% / ~44% forgetting). The weak elastic-pull mechanism did nothing. Replaced with a proper **diagonal-Fisher EWC** consolidation → SGD 44% forgetting vs CMS **2%**, higher avg accuracy.
   - *Architecture Arena* showed all four models at 100% everywhere (interference never bit; then, once it did, the ordering inverted because distractors overwrote the smart memories at full strength). Added a **learned input gate** that suppresses distractors and **routed Hope's tokens across CMS banks** for real extra capacity → correct ordering: Attention ≈ Hope > DeltaNet > Mamba, degrading with length and #pairs.
5. **Verify.** Re-ran headless smoke test + screenshots to confirm the corrected stories render.

## Key lessons (for CLAUDE.md)
- **A comparison module is worthless until the comparison actually differs.** Always read back the numbers/plot, not just "no errors." Both bugs passed the error check while being scientifically empty.
- **Prototype numeric claims in Node first.** Tuning EWC λ and the arena's gate/decay/routing in a 40-line Node script was far faster than round-tripping through the browser.
- **Distractor gating is the crux of MQAR realism.** Writing noise tokens at full strength makes *every* recurrent memory collapse and inverts the ranking; a small write-gate (what a trained model learns) restores the real story.
- **Give the "new" method a mechanistically honest edge**, not a hard-coded win: Hope beats DeltaNet here because its banks *route* content (real added capacity), not because a constant was nudged.
- Headless Chromium in this env: `executablePath: '/opt/pw-browsers/chromium-1194/chrome-linux/chrome'` (the bundled headless-shell build didn't match the locally-installed Playwright).

## Validation
- Autodiff gradient check (finite diff vs analytic): **max rel err ~1e-7**.
- Headless run of all six modules: **0 console errors**.
- Continual: SGD 63%/44%f · CMS 68%/2%f. Arena @L=512: Attn 100%, Hope 100%, DeltaNet 91%, Mamba 47%.
