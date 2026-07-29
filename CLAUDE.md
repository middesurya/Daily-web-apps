# Daily Web-Apps — Build Memory

Accumulated patterns and pitfalls for the daily-webapp series. Read before each build.

## What this portfolio is

Interactive, **zero-dependency, single-`index.html`** "Labs" that let you *actually run/train* a cutting-edge AI/ML research concept in-browser, on a hand-written reverse-mode **tensor autodiff engine**. Dark UI, ~6 cohesive modules, Canvas 2D, no frameworks, no network calls. ~90 shipped as of 2026-07. Each build must pick a **genuinely novel niche** not already covered.

## Topic selection

- **Check the existing repos first** (search `user:middesurya`) and avoid anything adjacent to a prior lab. The avoid-list is long — mech-interp toy models, Mamba/SSM, diffusion LMs, flow matching, Muon, BitNet, KAN, Hopfield, MoE, speculative decoding, grokking, JEPA, TTT, gaussian splatting, geometric algebra, conformal prediction, QEC, PINNs, causal inference, and many more. Grep the full list before committing.
- Favor topics that are **fresh + viral on X + discussed in Bay Area labs**, and that reduce to **small real computation** (train live in seconds), not just a diagram.
- Prefer a concept where you can *learn the thing end-to-end* in-browser (emergence, training dynamics) over a static visualization.

## Engineering patterns that work

- **De-risk the numerical core in a throwaway node script BEFORE writing any UI.** Gradient-check the autodiff (analytic vs finite-diff to 1e-5), and confirm the model actually trains/converges. This catches conceptual bugs cheaply.
- Autodiff engine = matrix-valued nodes with a `_back` closure + a tape; `backward()` walks the tape in reverse. Adam with bias correction. ~200 lines covers most labs.
- **Train chunked across `requestAnimationFrame`** (a few inner iterations per frame) so the UI stays responsive. A tiny `Trainer` with start/stop over rAF works well.
- Keep models tiny: d≈24–32, short sequences, per-corpus compact vocab (map to observed chars, not full 256 bytes) for speed + stability.
- **Embed all data inline** as JS variables — never `fetch()` in a static app.
- `vercel.json` = `{ "cleanUrls": true }` (+ optional security headers). No catch-all rewrites for multi-file apps.

## Pitfalls (hit these, don't again)

- **Hidden-canvas zero-width render.** A canvas drawn while its tab is `display:none` has `clientWidth === 0` and comes up blank forever. **Always redraw every canvas on tab-activation**, not just at load.
- **Statistics/entropy demos wash out** with heavy smoothing and non-repetitive corpora. Use a *repetitive* corpus and *light* add-α smoothing (α≈0.02), and verify the discriminative gap offline before wiring the UI.
- Dead code with syntax errors silently breaks everything — validate with `new Function(script)` and remove unused code.
- Straight-through estimators: do the discrete op in the forward pass but route gradients through the underlying continuous probability; verify the backward closure by gradient-check.

## Testing checklist before ship

1. `new Function(script)` — syntax.
2. Headless run under a mocked DOM/canvas — all load-time module init runs clean.
3. Drive the real train-step functions headlessly — confirm loss decreases / metrics converge.
4. Playwright + `/opt/pw-browsers/chromium-1194/chrome-linux/chrome` — click every tab, train, capture console errors (must be zero), screenshot each module.

## This environment (Claude Code on the web)

- `gh` CLI is **not** installed; use the GitHub MCP tools. GitHub scope may be restricted to a single repo — commit the new project as a **subfolder** on the designated feature branch and `git push -u origin <branch>` rather than creating a new repo.
- Chromium is pre-installed at `/opt/pw-browsers/chromium-1194/chrome-linux/chrome`; Playwright is global (`npm root -g`). Don't run `playwright install`.

## Log

- 2026-05-31 — **MechInterpLab** (mechanistic interpretability).
- 2026-07-29 — **ChunkLab** (tokenizer-free dynamic chunking / H-Net, arXiv:2507.07955). Learned the two pitfalls above (hidden-canvas redraw, entropy smoothing).
