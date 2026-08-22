# SPEC — BytePatchLab

**Date:** 2026-08-22
**Slug:** daily-webapp-2026-08-22-bytepatchlab
**One-liner:** Interactive, tokenizer-free laboratory — train a real byte-level model in-browser and explore Byte Latent Transformer entropy-patching and H-Net dynamic chunking.

## Idea discovery

Scanned the target GitHub profile (github.com/middesurya) first. The profile holds ~60
"Lab"-style interactive AI/ML research apps (DeltaRuleLab, FreeXformerLab, DiffAttnLab,
CTMLab, TinyRecurseLab, GrokLab, MambaLab, …). Each trains/runs a real tiny model in the
browser around a specific breakthrough paper.

**Gap found:** no tokenizer-free / byte-level / dynamic-chunking lab exists. The two
existing token-related apps (`token-prism`, `tokenscope`) are tokenizer _viewers_ — the
opposite of this. Titans / Nested-Learning would have overlapped the existing Delta Rule
Lab and TTT Lab.

**Trend validation (X + Bay Area AI):** the "end of tokenization" movement is highly active
in 2025–2026 — Karpathy's tokenization critiques, Meta FAIR's BLT, and Cartesia/CMU's H-Net
(Albert Gu). Confirmed via web search: H-Net / H-Net++ dynamic chunking and BLT entropy
patching are actively discussed breakthrough work.

## Scoring (Novelty×3, Feasibility×3, Wow×2, Learning×2, Utility×1)

| Idea | Nov | Feas | Wow | Learn | Util | Weighted |
|------|-----|------|-----|-------|------|----------|
| **Tokenizer-free (BLT + H-Net)** | 5 | 5 | 5 | 5 | 4 | **59** |
| Nested Learning / Hope | 5 | 2 | 4 | 5 | 3 | 45 (overlap + hard to visualise) |
| Titans test-time memory | 4 | 3 | 4 | 4 | 3 | 42 (overlaps TTT/Delta labs) |

**Selected:** Tokenizer-free lab.

## Scope (6 modules)

1. Byte Entropy Engine — real n-gram + real neural byte LM, live bits/byte + entropy probe.
2. Dynamic Patching (BLT) — global-threshold & monotonic schemes, entropy curve, histogram.
3. Patch vs Token — real BPE vs BLT, compression + vocab comparison.
4. Compute Allocation — per-byte FLOP map + budget comparison across three paradigms.
5. Robustness Arena — attacks → BPE OOV single-byte explosion vs vocab-free BLT.
6. Dynamic Chunking (H-Net) — cosine routing on recurrent representation + 2-level hierarchy.

## Constraints

- Dependency-free, single static site. Inline data (no fetch). Vercel `{"cleanUrls": true}`.
- All computation client-side and genuine (no mocked numbers).
- Honest about proxies (H-Net encoder approximated; stated in UI + README).
- Responsive; dark scientific theme; Google Fonts with system fallbacks.
