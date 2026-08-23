# BUILD REPORT — LatentCacheLab (2026-08-23)

## Summary

Built **LatentCacheLab**, an interactive, dependency-free browser lab on **Multi-Head Latent Attention (MLA)** and KV-cache compression. Six modules, real numerics (attention, SVD, cache math), verified in a headless Chromium run with zero console/page errors and clean mobile layout.

## Discovery & selection

- Pulled the user's full GitHub profile (~100 repos) to avoid duplication. Portfolio = training-dynamics labs; **no inference-memory / KV-cache / MLA lab existed.**
- Cross-checked 2026 trends (X + Bay Area AI): efficiency is the frontier — hybrid attention/SSM, linear attention, and **KV compression** (DeepSeek MLA) dominate. Confirmed MLA as a novel, high-value, narrow niche.

## What was built

| Module | Real computation |
|---|---|
| KV Problem | Exact per-token cache bytes; cache-vs-context chart with 80 GB reference |
| Attention Zoo | Live causal `softmax(QKᵀ/√d)` per variant; per-token footprint + storage layout |
| Latent Compression | Symmetric-Jacobi SVD of KV feature matrix; Eckart–Young rank-*c* floor |
| Decoupled RoPE | Positional rotation viz; content+rotary score decomposition |
| Serving Simulator | Cache/token, HBM capacity, concurrent-user math; GPT-3/Llama-70B/DeepSeek-V3 presets |
| Science & Trends | Mechanism, 2026 landscape, references |

## Verification

- `node -e "new Function(...)"` syntax check on all JS files — pass.
- Node numerical unit checks: attention rows sum to 1; Eckart–Young curve monotone → 0; DeepSeek-V3 MLA = **70,272 B/token** (matches published ~70 KB).
- Headless Chromium: all 6 tabs render, **0 console errors, 0 page errors**, no horizontal overflow at 390 px and 1180 px.

## Bugs found & fixed during build

1. `super` used as a function name in `viz.js` (reserved word) → renamed `superscript`.
2. `lineChart` only auto-ranged when `xmin` was undefined → Overview chart drew NaN coordinates (blank). Refactored to auto-compute each bound independently.
3. Overview y-axis auto-scaled to ~9000 GB, hiding the 80 GB line → capped at 160 GB so the MHA "wall" and gentle MLA line are both legible.
4. Mobile horizontal overflow from (a) the header `.tag` chip and (b) a long `<select>` option forcing a grid track wider than the viewport → hid tag on small screens, added `.grid > * { min-width:0 }` and wrapped the results table in an `overflow-x:auto` container.

## Lessons (added to CLAUDE.md)

- Avoid JS reserved words as identifiers; `node -e "new Function(src)"` catches them fast.
- Canvas chart helpers must auto-range **each** axis bound independently.
- Grid/flex items need `min-width:0` or long `<select>`/content silently overflows mobile.
- Always headless-verify with real DPR + a mobile viewport; check `scrollWidth > innerWidth`.

## Deploy note

Vercel deploy was **not possible** this run: the environment's egress policy returns `403` for `api.vercel.com` (org network policy). Code is production-ready static and ships to GitHub; deploy can be run from an environment with Vercel egress.
