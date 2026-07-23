# Build Report — DiffuLangLab (2026-07-23)

## Idea selection

**Trend scan (X / Bay Area AI / research):** Diffusion Language Models (dLLMs) confirmed as a top‑tier 2026 breakthrough — LLaDA‑8B matching LLaMA3‑8B, Inception **Mercury** and Google **Gemini Diffusion** shipping in production at 1000+ tok/s, a wave of survey papers and decoding advances (Kuleshov group, VILA‑Lab survey). Championed heavily by Bay Area labs and on X.

**Portfolio de‑duplication:** Fetched all 90+ repos at github.com/middesurya. The signature is `daily-webapp-YYYY-MM-DD-*lab` — deep, dependency‑free, in‑browser *scientific ML laboratories*, the best of which **train a real model in the browser** (GrokLab, TinyRecurseLab, CTMLab, EBTLab). Extensively covered: SSMs (Mamba), flow matching, MoE, KANs, Hopfield, PINNs, mechanistic interp, quantization (BitNet), etc. **Not covered anywhere: diffusion / discrete‑diffusion language models.** Clean, high‑value niche that matches the established quality bar.

**Selection score (Novelty 3× / Feasibility 3× / Wow 2× / Learning 2× / Utility 1×):** high across the board — genuinely novel for this profile, feasible as an in‑browser trainer, high wow (watch text denoise from noise), high learning value (real math), and on‑trend.

## What was built

An interactive lab that **trains a real 70k‑parameter bidirectional Transformer diffusion LM from scratch in the browser**, with 6 modules: forward masking, live training, parallel denoising, decoding dynamics, bidirectional infilling, and a parallel‑vs‑serial race + full theory.

### Engineering highlights
- **From‑scratch Transformer with manual backprop in pure JS** (`engine.js`): embeddings, pre‑LN, multi‑head bidirectional attention, SiLU MLP, tied Adam optimizer. Works in Node and browser.
- **Correctness gated by a numerical gradient check** (`test.js`) — analytic vs finite‑difference agreement to ~1e‑6 across every parameter tensor, run *before* building any UI on top.
- **True masked‑diffusion objective** (`1/t`‑weighted NELBO) and **two real samplers** (ancestral MDLM + low‑confidence LLaDA‑style remasking).
- **Designed a toy grammar with real cross‑position dependencies** (verb↔subject, object↔subject, adjective agreement) so that parallelism actually matters — 1 step → ~1% consistent, 8 steps → 100%. This turned a would‑be flat "quality vs compute" chart into a genuine scientific result and made bidirectional infilling meaningful.

### Standout emergent result
Masking the subject noun, the trained model is **100% confident** in the correct word when it can see the right‑hand context (verb + object uniquely determine the subject), but **~uniform** when restricted to left‑only context — a clean, from‑the‑real‑model demonstration of why diffusion LMs beat the reversal curse.

## Key decisions / iterations
1. **First grammar had no cross‑token dependencies** → each slot's category was fixed by position alone → one‑shot decoding was already 100% grammatical → the steps↔quality and conditioning stories collapsed. **Fixed by redesigning the grammar** with verb/object/adjective couplings and retraining (d 48→64, 4 heads, 1600 steps). Loss fell to 0.92 vs 0.62 floor; 100% consistent at 8 steps.
2. **Low‑confidence schedule bug‑smell:** the `tn/t` keep‑fraction produced a non‑monotonic spike‑dip‑spike curve (real, but reads as a bug). Switched to the standard LLaDA `⌈remaining/steps‑left⌉` uniform schedule → clean monotonic "coordination cliff".
3. **Render bug:** the race's diffusion side passed frame *objects* to a renderer expecting id *arrays* → nothing rendered. Caught by Playwright DOM assertions; fixed.

## Testing
- `node test.js` — all gradient checks pass (max relative error ~1e‑6).
- `node gen_ckpt.js` — trains to 100% consistency at full steps.
- Playwright headless run across all 6 modules: zero console/page errors; verified real grammatical, dependency‑satisfying output from gen, infill, and race.

## Tech
Vanilla HTML/CSS/JS, zero dependencies, zero build. `vercel.json` = `{"cleanUrls": true}`. Multi‑file static (no catch‑all rewrites). ~570KB checkpoint embedded as `weights.js`.

## Ship
GitHub: `middesurya/daily-webapp-2026-07-23-diffulanglab` (MIT, topics: daily-webapp, ai-built, claude-code). Deployed to Vercel.
