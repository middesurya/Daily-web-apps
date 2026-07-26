# BUILD REPORT — RoPELab (2026-07-26)

## What shipped

A single-file, zero-dependency interactive laboratory on **Rotary Position Embeddings and
long-context extrapolation**, with six modules that all compute real RoPE math on interaction:
rotation dials, the frequency spectrum, relative-distance attention decay, the extrapolation
cliff, the PI/NTK/YaRN extension lab, and a 2D coverage comparison. ~1,050 lines of HTML/CSS/JS,
no frameworks, no network calls, no bundled data.

## Process

1. **Profile scan first.** Enumerated ~80 prior `daily-webapp-*` repos on github.com/middesurya via
   WebFetch (the agent proxy blocks non-scoped GitHub API, so the public profile pages were the
   route). Confirmed the corpus is dominated by ML/science "labs" and — critically — that **no prior
   build touches positional encodings / RoPE / context extension.** That gap plus the July-2026
   long-context trend (Anthropic GLR, million-token windows) set the topic.
2. **Grounded the math** in the canonical results (RoPE, PI, NTK-aware, YaRN) and implemented the
   closed forms directly.
3. **Built + validated iteratively**: `new Function` syntax check on every script block, a Node
   harness to sanity-check the numerics, then a headless Chromium (Playwright) smoke test across all
   views with slider sweeps and method toggles, plus screenshot review of every module.

## The one real correctness fix (worth remembering)

My first stability proxy penalized *slow* dimensions by raw angular novelty, which had two problems:
it made a higher base look strictly worse, and it never let PI reach full coverage. I replaced both
stability functions with a single **trained-arc coverage** definition — a dim is in-distribution if
it either completed a full rotation in training (periodic-safe) or its test angle still lies within
the trained arc `[0, L·Θ]`. This one change made the whole story fall into place and match the
literature:

| Method | Stability @ 8× | Local-detail stretch |
|--------|----------------|----------------------|
| None   | ~70%           | 1× |
| PI     | 100%           | **8×** (crushes local detail) |
| NTK    | ~91%           | 1× (preserves local detail) |
| YaRN   | 100%           | 1× (best of both) |

## The honesty call on Module 6

The original plan was to render raw RoPE attention logits and show `None` "smearing" past L. But
**exact RoPE dot-products are translation-invariant** — with untrained weights there is no
absolute-position artifact to show, and faking one would be dishonest. I reframed Module 6 to a 2D
version of the same trained-arc coverage metric: `None` genuinely goes dark in the long-range corner
(80% mean coverage) while PI/NTK/YaRN fill the triangle (99–100%). Real, legible, and it earns the
"attention breaks in the long-range corner" claim instead of asserting it.

## Lessons for CLAUDE.md

- **Scan the whole profile before picking a topic.** With ~80 prior labs, novelty is the scarce
  resource; the win here was finding the *one* frontier-relevant area (positional encodings) the
  series had never touched.
- **When a visualization would require faking the phenomenon, change the visualization, not the
  truth.** The translation-invariance of RoPE forced an honest reframe of Module 6 that ended up
  clearer than the original idea.
- **Pick one metric and use it everywhere.** Unifying Modules 4–6 on a single coverage definition
  removed a self-contradiction and made the trade-offs numerically consistent end to end.
- **Validate numerics in Node before trusting the UI.** The stability bug was invisible in the
  browser but obvious the moment PI failed to hit 100% in a plain Node print-out.

## Verification

- 8/8 script blocks parse.
- Playwright smoke test: all 6 views render, all canvases present, **zero** console/page errors,
  slider min/max sweeps and all method toggles clean.
- Numerics reproduce the published trade-off table above.
