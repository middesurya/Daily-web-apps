# Daily Webapp Builds — Working Notes

Autonomous daily webapp builds. Each lives in its own `daily-webapp-YYYY-MM-DD-<name>/` subdirectory.

## Portfolio shape (avoid duplication)

The author's GitHub is dominated by ~60 interactive **"Lab" apps** — single-page, zero-dependency, in-browser interactive laboratories on frontier AI/ML/science topics (attention variants, optimizers, interpretability, diffusion, SSMs, alignment, quantization, geometry, etc.). Before starting a build, **review recent repos** (`search_repositories user:middesurya sort:updated`) and pick a genuinely uncovered, narrow, breakthrough niche. Tie it to current X / Bay Area AI trends.

Covered already (non-exhaustive): Differential Transformer, DeltaNet, Mamba/SSM, Muon, grokking, BitNet, superposition, circuit tracing, MechInterp, MoE, speculative decoding, flow matching, diffusion LMs, KANs, PINNs, Hopfield, world models/JEPA, test-time training/compute, conformal prediction, causal inference, and **(2026-08-27) KV-cache inference systems (KVCacheLab)**.

## Build patterns that work

- **Static, zero-dependency, no build.** Single `index.html` + `styles.css` + per-module JS files in `js/`, loaded via relative `<script src>` (NOT `fetch` — embed all data as JS). Each module self-registers with a tiny framework in `js/util.js`.
- **`vercel.json` = `{"cleanUrls": true}`** for static multi-file apps. Never catch-all rewrites.
- **Theme:** dark "lab" aesthetic, Inter + JetBrains Mono (with fallback stacks — fonts may be blocked offline), Canvas 2D for visualizations, teal/violet accents.

## Pitfalls (learned the hard way)

1. **A pedagogical toy must reproduce the phenomenon numerically — verify the *claim*, not just that it runs.** (KVCacheLab: first attention-sinks model showed no contrast because high-dim random dot-product attention leaks mass diffusely; fixed with an explicit sink-logit + recency-decay model → 101% vs 0% error.)
2. **`node --check` every JS file** before committing. Dead code with syntax errors silently breaks everything.
3. **Drive the app in headless Chromium** (`/opt/pw-browsers/chromium-1194/chrome-linux/chrome` via the pre-installed `playwright`): push every slider to min/max, cycle every control, run any training loop; assert zero page/console errors (ignore Google-Fonts `ERR_CONNECTION_RESET` offline).
4. **Audit factual copy** against the numbers the app computes (a "cache > model" claim must actually hold at the shown settings).

## Environment constraints (this remote session)

- **Network policy blocks `vercel.com`** (403 CONNECT tunnel) — CLI deploy can't run here. Ship to GitHub; deploy via Vercel's GitHub integration or from an unrestricted network. GitHub API is reachable.
- GitHub access is scoped to `middesurya/daily-web-apps`; commit builds as subdirectories on the working branch rather than creating separate repos.
