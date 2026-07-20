# Build Report — DeltaNetLab (2026-07-20)

## Idea selection

Scanned the existing `github.com/middesurya` profile: **80+ "*Lab" interactive AI/ML research labs** already exist (grokking, superposition, mech interp, MoE, speculative decoding, Mamba/SSMs, diffusion LMs, flow matching, KANs, BitNet quantization, Muon, test-time training, energy-based transformers, tiny recursive models, and many more).

To avoid duplication and hit a **narrow, breakthrough, X-trending niche**, I chose the **delta-rule linear-attention renaissance** — a genuinely hot 2024–2026 frontier (verified via web search: mid-2026 papers *Gated DeltaNet-2*, *Preconditioned DeltaNet*, *DeltaProduct*, *RWKV-7 "Goose"*). It has **zero overlap** with the catalog: Mamba/SSMs are the closest neighbor but are a distinct mechanism (selective scan, not the delta rule / fast-weight write).

## What shipped

A 7-module, single-file, dependency-free lab. All computation is exact forward linear algebra (the only "training" is the delta rule itself, which is genuine online gradient descent).

## Key engineering + scientific decisions

1. **Verified the science headlessly before shipping.** I extracted the core math into Node and tested every claim. This caught a real problem: my first MQAR design claimed "delta beats additive on distinct-key recall," which is **false in the untrained fixed-feature regime** (additive was actually ahead). Rather than fake it, I found the honest, dramatic delta win — **in-context overwriting/rebinding** (answer = latest value), where delta/gated hold ~90% while additive AND content-based softmax collapse to ~25%. Rebuilt module 03 and the Arena around this truth.
2. **Chunkwise scan is bit-exact.** Implemented the UT-transform (forward-substitution triangular solve) and verified `max|Δ|` vs the naive recurrence is ~1e-16 across chunk sizes.
3. **State-tracking ladder is concrete.** 2×2 group actions: diagonal SSM (clamped eigenvalues) fails parity; DeltaNet (one reflection) tracks ℤ₂ but stalls on ℤ₃; DeltaProduct (two reflections = a rotation) tracks ℤ₃. Matches the 2025 expressivity results exactly.
4. **Module 01 decode fix.** Initially additive scored 100% because decode only compared against *latest* values (old blended versions weren't candidates). Switched to a **shared value vocabulary** so additive's blend genuinely confuses argmax — now additive degrades honestly (cos ~0.51, top-1 ~67%) vs delta (cos ~0.87, top-1 ~100%) once updates > 1.
5. **Responsive.** Fixed a 72px mobile horizontal overflow (header badge); now 0px overflow across all tabs at 390px.

## Verification

- JS syntax validated with `new Function(...)`.
- Full Playwright drive of all 7 tabs (desktop 1280px + mobile 390px): **zero console/page errors**, all stats populate, screenshots reviewed.
- Numerical probes for: chunk≡sequential, MQAR overwrite curves, TTR convergence/divergence, Arena tradeoff, module-01 vocab decode, state-tracking accuracies.

## Pitfalls logged (see CLAUDE.md)

- Don't assume a mechanism's textbook advantage shows up in the untrained/fixed-feature regime — **test it numerically first**.
- Decode metrics can hide failures: compare against a **shared vocabulary**, not just the correct-answer set.
- Header elements with `margin-left:auto` + `white-space:nowrap` overflow narrow viewports — hide/wrap them under a media query and set `overflow-x:hidden` as a safety net.
