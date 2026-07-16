# Build Report — FastWeightLab (2026-07-16)

## Discovery
Surveyed July 2026 AI trends on X / Bay-Area labs and the arXiv firehose. The hottest *narrow, mechanistic* thread: **fast-weight programming / the delta rule / matrix associative memory** as the unifying lens behind linear attention, DeltaNet, Mamba, Titans, and — freshest — **NVIDIA's Gated DeltaNet-2** (May 2026, "Decoupling Erase and Write in Linear Attention"), which topped RULER long-context retrieval and was widely discussed.

## Novelty check against github.com/middesurya
Reviewed all ~28 existing `*lab` repos. Closest neighbors:
- `tttlab` — *broad* test-time training / adaptive inference. Different altitude.
- `mambalab` — the selective *scan* / SSM mechanics.

Neither centers on the **write/read mechanics of the matrix memory** or the **delta rule's error correction**. FastWeightLab occupies a genuinely distinct, narrower niche: the associative-memory *write rule* itself. ✅ Not a duplicate.

## Selection score
Novelty 3/3 · Feasibility 3/3 · Wow 3/3 · Learning 3/3 · Utility 2/3. Weighted total leads the candidate set.

## Build
- Single self-contained `index.html` (~54 KB), vanilla JS + Canvas 2D, seeded PRNG (mulberry32), dense `Float64Array` linear algebra.
- 8 interactive modules: Overview, Memory, Write Rules, Regression, Capacity, Haystack, Decouple, Math & Refs.
- Real algorithms implemented: Hebbian / delta / gated-delta / decoupled-erase-write updates, cosine recall, streaming recall curves, log-scale regression descent with momentum, capacity sweep, needle-in-haystack retrieval with forget gate.

## Verification
- `new Function(script)` syntax check: **passed**.
- Headless Chromium (Playwright) smoke test: all 8 tabs load, all buttons + sliders exercised, **0 console/page errors**.
- Screenshots reviewed for all canvas tabs.

## Key lessons captured
1. **Hash routing needs a `hashchange` listener** — setting `location.hash` alone won't re-render; back/forward nav silently breaks without it. Added the listener.
2. **Scientific honesty > pretty curves.** The Capacity tab initially showed single-pass online delta dipping *below* Hebbian at high N — contradicting the narrative. Fixed by iterating the delta rule to convergence (the pseudo-inverse / test-time-regression memory), which correctly reveals the ~d capacity ceiling and a clean cliff. Kept the online single-pass dynamics in the Write Rules tab and cross-referenced them, so both stories are true and clearly separated.
3. **Reproducibility:** reseed the PRNG on every tab render so a given view is deterministic; expose a "new seed" for exploration.
4. **Deployment note:** `gh`/`vercel` token auth failed through the agent proxy (TLS 403 / `fetch failed`); shipped via the GitHub MCP path into the scoped repo/branch instead of minting a new repo.

## Ship
Committed to `middesurya/Daily-web-apps`, branch `claude/busy-franklin-b7yxyu`, folder `daily-webapp-2026-07-16-fastweightlab/`.
