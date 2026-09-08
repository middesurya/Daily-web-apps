# Build Report — InferLab (2026-09-08)

## Idea selection

**Constraint from the brief:** be innovative / breakthrough / scientific / narrow-niche, avoid duplicating anything already on the profile, and reflect current X trends + Bay Area AI.

**Profile audit (109 repos, ~60 of them "interactive ML lab" single-page webapps):** every mainstream and exotic *training / architecture / theory* topic is already covered — attention variants (DeltaNet, DiffAttn, Titans), SSMs (Mamba), KANs, diffusion/flow matching, interpretability (superposition, circuit tracing, grokking), alignment, optimizers (Muon), quantization (BitNet), test-time compute (TRM, CTM), world models, geometry-of-ML, causality, conformal prediction, and hardware physics (photonic, thermodynamic, memristor, QEC).

**The gap:** *nothing* covers the **systems layer of inference serving** — how a trained model becomes a service. Adjacent labs (specdecode-lab, bitnetlab) work at the algorithm level, not the serving-system level (KV-cache paging, batching schedulers, roofline economics, GPU $/token).

**Why it scores high:**
- **Novelty (3×):** a genuinely new niche for this profile.
- **Feasibility (3×):** all math is closed-form; renders in vanilla JS/canvas; no APIs.
- **Wow (2×):** the continuous-batching race and the PagedAttention memory map are visceral.
- **Learning (2×):** teaches the single most important reframe in applied LLMs — *decode is memory-bound, not compute-bound.*
- **Trend fit:** "inference is the new training" + tokenomics is peak 2025–26 X discourse; the whole stack traces to UC Berkeley's Sky Computing Lab (vLLM/PagedAttention) and the Berkeley roofline model.

## What shipped

Single `index.html` (~55 KB), 7 tabs (overview + 6 instruments), zero dependencies. Distinct visual identity from the existing MechInterpLab (silicon-teal / amber / memory-blue vs. blue/purple) so the two read as siblings, not clones.

Real model presets (Llama-3 8B/70B, Mistral 7B, Qwen2.5 32B, DeepSeek-V3 MoE) with true layer/GQA/param configs; real GPU presets (4090, A100, H100, H200, B200) with published bandwidth + FP16 peaks. Roofline approximation for all timings.

## Verification

- JS syntax validated with `node -e "new Function(script)"` (build lesson #3) after every edit.
- Full headless-Chromium (Playwright) pass over all 7 tabs + slider/toggle/run interactions: **zero console/page errors**.
- Sanity-checked emergent numbers against known physics:
  - Llama-70B fp16 = 140 GB → correctly OOMs on one 80 GB H100 and needs min 3 GPUs (TP).
  - Decode intensity at batch 1 = 1.0 FLOP/byte vs H100 ridge ≈ 295 → ~0.3% util (the memory wall).
  - PagedAttention: waste drops to ≤ 1 block/req, ~476 concurrent seqs vs a fraction of that contiguous.
  - Tokenomics: Llama-8B on H100 at batch 64 → ~$0.18/1M output tokens, undercutting a ~$0.60 API price.
- Screenshots captured for every tab; fixed two polish issues found visually (roofline label overlap/clipping at extreme sequence lengths; MoE "cheat" note reading oddly for dense models).

## Build lessons applied / added

- **Embedded all data inline** (no fetch) per lesson #1 — model/GPU tables are JS literals.
- **Validated JS before every commit** per lesson #3.
- **Static `vercel.json` = `cleanUrls`** per lesson #5.
- **New lesson:** for physics/simulation labs, run a headless-browser pass that *drives the controls* (not just loads the page) — several correctness issues (OOM edge cases, division-by-zero when a model doesn't fit, label collisions) only surface once sliders move to their extremes. Screenshot every tab; read the emitted stat strings back and check them against hand-computed values.
- **New lesson:** pick sane *defaults per tab*, not one global default — a 70B model is the dramatic default for the memory-wall tabs but produces a confusing "won't fit" first impression on the economics tab, which wants a model that fits the default GPU.
