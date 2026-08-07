# BUILD REPORT — DiffuseLab

**Date:** 2026-08-07 · **Series:** daily-webapp · **Built with:** Claude Code (autonomous)

## What shipped

A single-file, zero-dependency interactive lab that **trains a real masked diffusion language model in the browser** and visualizes reverse-diffusion text generation. Six modules; the centerpiece is a space-time denoising diagram where tokens unmask in parallel, colored by model confidence.

## Verification (evidence, not assertions)

| Check | Method | Result |
|---|---|---|
| Autodiff correctness | Finite-difference gradient check on W1, Wq, E | **max rel err 3.7×10⁻⁹** (Node) / 4.9×10⁻⁸ (browser) |
| Model actually learns | Grammaticality of samples after ~350–440 steps | **~97%** grammatical |
| Training speed | 600 batches × 12 examples | ~4.2 s (Node) |
| No runtime errors | Playwright headless, all 6 modules + every action button | **0 console errors** |
| Space-time diagram | 8 steps × 6 positions grid renders + colors | 48 cells, 33 committed/colored |
| JS syntax | `new Function(script)` parse gate before commit | OK |
| Frontier / arena / race | Buttons populate tables + canvases | arena 5 rows, frontier 99%@NFE=6, race 1.5 tok/pass |

## Engineering notes

- **De-risked by building the engine in Node first.** Wrote and validated the autodiff + model + training + decode as a standalone Node harness (`engine.js` + `test.js`) *before* touching the browser UI. Caught the design early and confirmed convergence — porting to the page was then mechanical.
- **maskedCE seeds `logits.grad` directly** rather than being a tape node, keeping the recorded graph intact. An early version overwrote the logits node's own backward closure — fixed before it caused silent wrong gradients.
- **Tied embeddings via `matmulNT`** (output head = `x2 · Eᵀ`) — fewer params, and the input embedding table receives gradient from both the lookup and the head.
- **Canvas DPR handling:** draw in CSS-pixel space (`cv._W/_H`) with a `setTransform(dpr,…)` backing store; a first overcomplicated `fitCanvas` was replaced.
- **Auto-warm-up:** the model quietly trains to ~180 steps on load / on first entry to any downstream module, so Denoise Studio, Arena, Frontier, and Race all "just work" without the user having to train manually first.

## Pitfalls hit & fixed

1. `gh` CLI could not be installed — the apt keyring fetch is blocked by the network egress proxy (SSL tunneling forbidden). Publishing fell back to `git` over HTTPS on the designated branch.
2. `huggingface.co` is egress-blocked for trend-scraping; used web search + general sources instead.
3. Primary "▶ Denoise" button originally single-stepped; changed to auto-animate the full reverse process, and repurposed "autoplay" to loop fresh samples.

## What I'd add next

- Multi-head / 2-layer model toggle to show capacity effects on the frontier.
- Prompt-conditioned generation (fix a prefix, denoise the rest) — infilling demo.
- A real perplexity read-out alongside grammaticality.
