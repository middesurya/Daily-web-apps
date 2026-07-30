# Build Report — TokenFreeLab (2026-07-30)

## Idea selection

Scraped the builder's own GitHub (106 repos) first, per the brief, to avoid duplication. The
collection is a vast set of in-browser ML "Labs" — mech-interp, SSMs, flow matching, diffusion
LMs (`difflmlab`, already built), grokking, CTM, muon, KAN, etc. To stay novel I mapped the
covered space and searched for a **trending, breakthrough, narrow niche that was genuinely
untouched**.

**Chosen niche: tokenizer-free language models & dynamic chunking.** The "death of the
tokenizer" thread — Meta's **BLT** and Cartesia/Albert Gu's **H-Net** — is peak X / Bay Area
AI discourse in 2026 and is *not* represented in the collection (only tokenizer *visualizers*
`tokenscope` / `token-prism` exist, which are a different thing). It scores high on novelty,
scientific depth, wow factor, and "real computation you can watch."

## What was built

A single-file, zero-dependency `index.html` (~1,300 lines) with six interactive modules and a
from-scratch reverse-mode autodiff engine. Three modules train **real** neural nets live in the
browser (entropy model, full BLT, H-Net). See `README.md` for the module map.

## Verification (before shipping)

- **Engine gradient-checks**: matmul/cross-entropy, layernorm, and attention all match finite
  differences to ~1e-12. A linear classifier drives CE from 1.71 → 0.001. Caught a critical bug
  where intermediate autodiff nodes never received gradient buffers (grads were silently zero) —
  fixed by allocating grad on every taped node.
- **Model convergence** (Node harness): EntropyLM 4.15 → 2.6 bits/byte; BLT 3.7 → 1.8 and
  generates word-like bytes; H-Net 5.1 → 1.7 with compression rate locked to the target 1/N.
- **Browser test** (Playwright + preinstalled Chromium): all 6 modules render, all three
  trainers step, BLT generation runs — **0 console/page errors**. Screenshots reviewed.

## Honesty call-out

H-Net's *word-level* boundary discovery does **not** emerge at toy scale (learned alignment is
only marginally above a random-at-same-rate baseline on exact match). Rather than fake it, the
module was reframed around H-Net's *actual* core contribution — making discrete chunking
**differentiable and end-to-end learnable** (which the implementation genuinely does) — and the
UI shows the alignment number next to the random baseline, with copy stating that clean word/
morpheme discovery is a **scale** result. No number on the page is hard-coded.

## Lessons captured (added to root CLAUDE.md)

1. In-browser autodiff: **allocate a gradient buffer on every taped node**, not just params, or
   backprop silently produces zero grads.
2. `h()`-style DOM text nodes render HTML entities (`&lt;`, `&nbsp;`) **literally** — use real
   characters in text nodes; entities only work inside `innerHTML`.
3. For "emergent structure" demos, **test the emergence offline first** and reframe honestly if
   it doesn't hold at toy scale — don't ship an overclaim.
4. Playwright is `require()`-only from the global path in this env (no ESM named exports); launch
   Chromium from `$(npm root -g)/playwright`.

## Tech

Pure HTML/CSS/JS, one file. Custom autodiff (matmul, layernorm, softmax attention, CE, Adam) +
custom ops (`meanPool`, `broadcastPrevPatch`, `routeCos`, `smoothEMA`). `vercel.json` =
`{"cleanUrls": true}`. MIT.
