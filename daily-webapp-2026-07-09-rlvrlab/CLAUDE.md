# Build learnings — RLVRLab (2026-07-09)

Notes for future daily-webapp builds, captured while shipping this one.

## Niche selection
- Profile scan first: the account already has ~70 single-file `XxxLab` interactive science labs. Checked GitHub via MCP before choosing to avoid duplicating any of them.
- **Reasoning-RL / RLVR** was a genuine gap: `reasonforge` covers *inference-time* test-time compute (MCTS/ToT/Best-of-N), `alignlab` covers *preference*-RLHF + reward hacking conceptually, but nobody had built the **RL training dynamics of reasoning models** (GRPO, entropy collapse, DAPO clip-higher, pass@k). It is also the #1 trend on X / at the Bay Area AI Engineer World's Fair (June 29–Jul 2 2026) — grounded via WebSearch.
- Lesson: the profile's moat is *frontier-theory topics rebuilt as real, tiny, trainable simulations*. Pick something (a) currently argued about on X, (b) not already a lab, (c) reducible to a ~50-state exact system.

## Engineering
- **Prototype the math in Node first**, verify the phenomena, *then* embed the identical functions in the HTML. Caught two bad reward-hacking designs (loophole correlated with the true solution → no divergence) before they reached the UI. Final: loophole `first-token==0` is mutually exclusive with the true solution `3,3,3,3` → clean Goodhart.
- **Exact tabular softmax policy gradient** (`∇log π = onehot(a) − softmax(θ)`) means no autodiff library and *exact* metrics via a forward DP over `(pos, sum)`. This is the trick that keeps these labs zero-dependency yet "real."
- **DAPO direction gotcha**: clip-*higher* means a *larger* `ε_high` (not smaller). Larger `ε_high` lets rare-but-correct tokens grow → retains entropy/solution-diversity. Verified 41 vs 5 solutions before writing the copy.
- Keep training responsive with a `requestAnimationFrame` runner doing a few `trainStep`s per frame; recompute exact metrics each tick (cheap on 50 states).

## Verification
- Playwright is a **global** module here: `require('/opt/node22/lib/node_modules/playwright')` from a `.cjs`. NODE_PATH does not fix ESM resolution. Chromium is pre-installed at `/opt/pw-browsers`.
- Drove every module headless, asserted no console errors, and read the stat readouts to confirm each phenomenon before shipping. Fixed the module-06 "narrow support" copy to match what the sim actually shows (RL *bounded by* base coverage, not "below base").

## Format that works
- One `index.html`, `README.md`, `vercel.json`. Folder name `daily-webapp-YYYY-MM-DD-<slug>`.
- Dark scientific aesthetic, mono for numbers, one accent per concept, exact-formula callouts. ~60–90KB single file matches the rest of the profile.
