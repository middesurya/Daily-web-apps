# BUILD REPORT — RLVRLab (2026-08-09)

## What shipped
A zero-dependency, single-`index.html` laboratory that trains a real policy with **GRPO / RLVR** in the browser, across six interactive modules. Companion `engine.js` + `test.js` reproduce every claim offline in Node.

## Discovery → selection
- Audited the existing profile (github.com/middesurya): **40+ in-browser ML "labs"** already exist. Mapped their topics to avoid duplication.
- Cross-checked current trends (web search, Aug 2026): **GRPO/RLVR** is the defining 2025–26 reasoning-model story (DeepSeek-R1, DAPO, o-series) and heavily trending on AI-X — and was **completely absent** from the profile.
- Sharpened the niche to engage the *live* discourse: entropy/advantage collapse (DAPO), clip-higher, reward hacking, and the sharpening-vs-learning debate.

## Engineering path (what worked, what didn't)

1. **Engine first, UI never before the science is proven.** Wrote the autodiff + policy + GRPO as a standalone module and validated convergence in Node *before* touching HTML. This caught design issues early and made the UI a thin shell over a trusted core.

2. **RL from a random policy does not learn in-browser** (sparse reward, nothing to reinforce). Fix: a brief **supervised warm-start** creates a capable base, then GRPO runs on top — which is exactly the real pipeline (pretrain/SFT → RLVR). This is both honest and what makes it *work*.

3. **Easy tasks hide the interesting failures.** Addition is fully learnable, so entropy collapse and reward hacking didn't bite on it. Fixes:
   - **Entropy/advantage collapse** → demonstrated on **multiplication** with a **weak base**, where sustained exploration (clip-higher + entropy) reaches a higher ceiling than vanilla GRPO (≈59% vs 48%).
   - **Reward hacking** → a **round-number grader** (reward anything ending in 0) produces a dramatic, task-independent exploit: proxy reward → 1.0, true accuracy → ~0.11, with the policy literally emitting `00` for everything.

4. **Loss through the graph, branches by hand.** PPO's `min` and the clamp have subgradients; rather than add `min`/`clamp` autodiff ops, the per-row PPO branch is decided on forward values and only the active (unclipped) branch carries gradient — correct PPO behavior, less machinery.

5. **Build-time engine injection.** The shipped engine is injected into `index.html` from the *same* file the Node tests import, so tested code == shipped code (no transcription drift).

## Bugs found & fixed (via a Playwright browser sweep)
- **id collisions**: a `<canvas>` and a range `<input>` shared an id in two modules (`t1ent`, `k3kl`), so `.value` read the canvas → `NaN` → the policy was destroyed (1% accuracy) and β showed `NaN`. Renamed the canvases/inputs. This is the "dead code / silent break" lesson in a new guise — caught only because the browser test asserted on live metrics, not just "no crash."
- **y-axis overflow**: fixed-range charts padded explicit bounds, showing `1.08 / -0.08`. Padding now applies only to auto-scaled bounds.

## Validation
- `node test.js`: SFT 0→100%; GRPO reward 0.77→1.00; sharpening pass@1 +0.31 vs pass@8 +0.00; reward hacking proxy≫true.
- `node test.mul.js`: multiplication difficulty; clip-higher vs vanilla; round-number hack.
- Playwright sweep of all six modules: **0 console errors**, metrics update correctly, training converges live.

## Lessons for CLAUDE.md
- For any **RL** demo in-browser: warm-start the policy first, or it will never learn. Mirror the real pipeline.
- Pick a **task hard enough to fail**: pathologies (collapse, hacking) are invisible on tasks the model can trivially solve.
- **Test in a real browser, asserting on live values** — id collisions and NaN propagation pass a syntax check and a "does it crash" check but silently destroy behavior.
- Prove the science in Node before building UI; inject the tested engine into the HTML at build time so shipped == tested.

## Stack
`single index.html` · vanilla JS · Canvas 2D · reverse-mode autodiff · GRPO · 0 dependencies.
