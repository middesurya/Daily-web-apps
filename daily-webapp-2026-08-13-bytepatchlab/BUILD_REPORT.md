# Build Report — BytePatchLab

**Date:** 2026-08-13
**Slug:** `daily-webapp-2026-08-13-bytepatchlab`
**One-liner:** An interactive, zero-dependency laboratory for tokenizer-free language modeling — watch a real byte-level entropy model carve raw bytes into dynamic patches (the core idea behind the Byte Latent Transformer).

## Phase 1 — Discover

Scanned current AI/X trends (August 2026). The tokenizer-free / "kill the tokenizer" movement is a live X and arXiv trend: *Why Your Next LLM Might Not Have A Tokenizer*, Fast BLT (arXiv:2605.08044), HoloByte (arXiv:2603.16917), UTF-8 Plumbing (arXiv:2511.05578). Root breakthrough: the **Byte Latent Transformer** (Meta FAIR, arXiv:2412.09871) — dynamic, entropy-based byte patching. Bay-Area / frontier-lab origin (Meta FAIR), narrow scientific niche.

## Phase 2 — Select (novelty check against the existing portfolio)

Audited all **108 repos** on github.com/middesurya. The signature format is high-quality interactive **"\*Lab"** apps that train real models in-browser on cutting-edge arXiv architectures (MambaLab, DeltaRuleLab, DiffAttnLab, FreeXformerLab, TinyRecurseLab, CTMLab, …). Confirmed **no existing repo** covers tokenizers, byte-level modeling, BLT, or entropy patching (`tokenscope`/`token-prism` are about LLM token *cost/inspection*, not tokenizer-free architecture). Chosen topic is novel, on-brand in format, and hits the requested criteria: breakthrough, scientific, narrow niche, X-trending, not a duplicate.

Scoring (Novelty 3× / Feasibility 3× / Wow 2× / Learning 2× / Utility 1×): BLT entropy patching won on novelty + learning value — the entropy→patch mechanism is genuinely visual and interactive, and buildable as real in-browser computation.

## Phase 3 — Build

Single self-contained `index.html` (~560 lines JS, zero runtime deps), six modules:

1. **Entropy Patcher** — live byte-level entropy → BLT patching (global-θ and relative-Δ), colored sparkline + patch boxes.
2. **Bytes vs Tokens vs Patches** — 4-way sequence-length comparison (raw bytes / fixed stride / BPE / entropy patches).
3. **Train an Entropy Model** — from-scratch neural byte LM with hand-written backprop; live bits/byte loss curve; trained model feeds Module 01.
4. **Compute Allocation** — interactive FLOP model (local encoder + latent transformer + local decoder) and the fixed-budget frontier curve.
5. **Robustness** — l33t/case/homoglyph noise; BPE compression-ratio collapse + worst-word fragmentation vs the byte guarantee.
6. **Architecture** — inline-SVG diagram of the three-model BLT stack.

**Engineering discipline (followed CLAUDE.md build lessons):**
- All data embedded inline — no `fetch()`.
- `vercel.json` = `{cleanUrls:true}` only, no catch-all rewrites.
- JS syntax validated with `node -e "new Function(script)"`.
- No dead code.

**Verification:**
- `engine.test.js` — 15 assertions on n-gram entropy bounds, patch coverage/contiguity/monotonicity, BPE noise inflation, and *real* neural-LM loss decrease. All pass.
- `smoke.test.js` — headless Chromium (Playwright): all 6 tabs render, patcher responds to threshold, model trains (~4.5 bits/byte), neural engine feeds back into Module 01, robustness/FLOP/arch render, **zero console errors**.

## Key build lessons (new — for CLAUDE.md)

1. **Additive-smoothing floor dominates entropy.** A naive n-gram floor of 0.02 over 256 symbols injects 5.12 of total probability mass, flattening every distribution so *nothing ever compresses* (patcher showed 1.04×). Dropping the floor to 5·10⁻⁴ restored real low-entropy predictions and 2–5× compression. Lesson: for any in-browser LM whose **entropy** is the product, keep smoothing mass ≪ 1.
2. **Don't rig the "our-method-wins" demo.** The first robustness design claimed byte patches inflate less than BPE under noise — but a weak n-gram entropy model is *more* baffled by leetspeak, so patches inflated more. Reframed Module 05 around model-independent truths (BPE compression collapse, worst-word fragmentation, byte-validity guarantee). Lesson: verify the *direction* of every comparative claim numerically before writing the copy.
3. **Calibrate thresholds to the model's actual entropy scale**, not to a paper's numbers — the slider defaults/ranges were re-derived from the empirical entropy distribution.

## Phase 5 — Publish

Deploy infra was blocked in this environment (`api.vercel.com` → 403 from the network egress policy; the skill's `GH_TOKEN` was invalid; GitHub MCP scope limited to `middesurya/daily-web-apps`). Per the branch mandate, shipped into the `Daily-web-apps` repo under `daily-webapp-2026-08-13-bytepatchlab/` on branch `claude/busy-franklin-fzlqpw`. A standalone public repo + Vercel deploy can be created from this directory when a valid token/network is available (`vercel --yes --prod --token "$VERCEL_TOKEN"`).

## Status

✅ Built · ✅ Verified (unit + headless) · ✅ Documented · ⚠️ Deploy pending valid tokens/egress · ✅ Committed to designated branch
