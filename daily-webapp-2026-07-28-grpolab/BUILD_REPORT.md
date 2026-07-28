# Build Report — GRPOLab (2026-07-28)

## Idea selection

**Constraint:** avoid duplicating any of the 106 repos on github.com/middesurya, which include an extensive
franchise of interactive `*Lab` webapps that train real cutting-edge models in-browser (Mamba, KAN, diffusion
LMs, energy transformers, continuous thought machines, differential transformers, …).

**Trend grounding (late-July 2026):** the two dominant AI themes are **self-play RL for reasoning**
(DeepSeek-R1 lineage, IMO-gold via RL) and long-context efficiency. Scanning the 106 repos: there is a lab for
nearly every *architecture*, but **none for the training algorithm behind reasoning models** — GRPO / the
R1-Zero "accuracy-from-pure-RL" phenomenon. That is the single most defining breakthrough of the era and a clean,
on-trend, non-duplicative gap.

**Pick:** *GRPOLab* — train a real GRU policy with real GRPO on a verifiable-reward task and watch accuracy climb
from reinforcement learning alone.

## What was built

A dependency-free single-page lab with six interactive modules, powered by a from-scratch ML engine:

- **Reverse-mode autodiff** over flat `Float64Array` vectors (matvec, sigmoid, tanh, elementwise mul, concat,
  GRU-mix, log-prob) with manual backward closures on a tape.
- **GRU language-model policy** (embed 16, hidden 56, vocab 16) with autoregressive sampling.
- **GRPO** with group-relative advantage, entropy bonus (full-logits gradient), and a **k3 KL estimator** to a
  frozen reference — plus a supervised "base model" pretraining phase.
- The whole thing was **validated under Node before any UI was written.**

## The engineering story (why it took real iteration)

The headline claim — "train a real model" — was load-bearing, so the engine was proven to converge in Node first.
It did **not** work on the first try, and the failures were instructive:

1. **Multi-digit/negative answers → no signal.** A from-scratch policy almost never stumbles onto a correct
   completion, so every completion in a group scores equally → zero group-relative advantage → nothing learns.
   **Fix:** constrain answers to a single digit so correctness *varies* early.
2. **Format-bonus local optimum.** A small "produced a well-formed answer" bonus was trivially farmable, so the
   policy collapsed to a constant `<digit>#`. **Fix:** drop it; rely on verifiable correctness only.
3. **Structural collapse.** GRPO broadcasts one sequence-level advantage onto every token, so down-weighting the
   many wrong rollouts eroded the **EOS/"stop" token** — the policy stopped terminating and everything fell apart.
   This is exactly *why R1-Zero starts from a pretrained base.* **Fix:** add a short supervised **format-only
   pretraining** (a competent, arithmetic-naive base) + a **KL anchor** to it. This is faithful to R1-Zero and
   made training converge cleanly: **base ≈ 12% (chance) → GRPO ≈ 75–85%.**

That debugging arc became **Module 03** ("Why R1-Zero Needs a Base") — the build's own hard-won insight, shipped
as a teachable interaction.

## Validation

- Engine convergence confirmed in Node: `add(0–4)` reaches ~0.87 in ~420 RL steps; curve is monotone-ish and
  stable, mean length pinned at 2 (KL anchor holds structure).
- Full page driven in headless Chromium (Playwright): **zero console/page errors**; Module 1 trains to ~73% in
  browser (float-`exp`/`tanh` ULP differences vs. Node shift the stochastic trajectory — expected); Module 04
  reproduces reward hacking (length → cap, true accuracy → 6%, "gamed: YES"); Modules 02/03/05/06 all functional.
- JS syntax validated with `new Function(...)` per build lessons.

## Tech

Static HTML + `engine.js` + `app.js` + `style.css`. Canvas charts, no libraries. `vercel.json`: `{"cleanUrls": true}`.

## Honesty notes

Toy scale. A tiny GRU on single-step arithmetic does not spontaneously grow chains-of-thought; the emergent-length
story is presented as an **optimization artifact** in Module 04 rather than overclaimed. Not affiliated with DeepSeek.
