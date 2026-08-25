# Build Report — GRPOLab (2026‑08‑25)

## Idea selection

Scanned the existing portfolio (github.com/middesurya) before building to avoid duplication. The series is a consistent run of **30 zero‑dependency, in‑browser "train a real model from scratch" AI research labs**: interpretability (SAEs, circuits, induction heads), optimizers (Muon), diffusion LMs, world models/JEPA, quantization (BitNet), linear attention (DeltaNet), KANs, geometric algebra, and more.

**Gap identified:** there is **no reinforcement‑learning lab at all.** The single biggest Bay‑Area / X trend of the last year — **RL for reasoning** (o‑series, DeepSeek‑R1, GRPO, RLVR, TinyZero) — was entirely absent. `alignlab` touches RLHF *conceptually* but nothing trains a policy with RL. This is a narrow, breakthrough, on‑trend niche that duplicates nothing in the portfolio while fitting the series' signature format (real autodiff, gradient‑checked, from scratch).

**Selected:** `GRPOLab` — an interactive **RLVR / GRPO** laboratory. Score: Novelty ★★★ (first RL lab), Feasibility ★★★ (validated learnable at tiny scale), Wow ★★★ (watch reasoning emerge from a reward), Learning value ★★★, Utility ★★.

## What shipped

A single `index.html` (zero dependencies) with 7 modules:

1. **Score function & baseline** — bandit; live measurement of gradient‑estimator variance with vs. without the GRPO group baseline (**~6–7× reduction**, same expected gradient).
2. **Verifiable rewards** — sample‑and‑verify; verifier vs. reward model; the zero‑variance‑group insight.
3. **GRPO training loop** — the centerpiece; a policy learns "sum‑to‑target" from the reward alone, **5% → 100%** greedy accuracy, with live learning curves, per‑target competence grid, and live rollout viewer showing advantages.
4. **Aha moment & pass@k** — records the emergence/entropy‑collapse phase transition, then measures **pass@k** and **maj@k** test‑time scaling at the current policy.
5. **Reward hacking** — swap in a gameable proxy reward; watch proxy → 1.0 while **true accuracy collapses to ~5%** (Goodhart / specification gaming, live).
6. **KL trust region** — tune β against a frozen reference; the R1‑zero "drop the KL" debate in miniature.
7. **Math & verification** — the GRPO objective, plus finite‑difference gradient checks that run live in the browser.

## Engine

- Reverse‑mode autodiff over flat `Float64Array` tensors: `mm`, `addBias`, `tanhT`, `logSoftmax`, `gatherRows`, `weightedSum`, `meanT`, `addScaled`, and custom `rowEntropy` / `rowKL` ops with hand‑derived backward passes.
- Tiny 2‑layer `tanh` MLP policy, Adam optimizer, autoregressive decode over a 2‑digit / target‑in‑[0,18] verifiable task.
- GRPO: group sampling, `(r − mean)/(std+ε)` advantages, per‑token surrogate, optional KL‑to‑reference and entropy bonus.

## Verification (all automated)

`node scratch/test.js`:

| check | worst rel err | status |
|---|---|---|
| full policy loss gradient | 9.45e‑11 | PASS |
| entropy term gradient | 1.53e‑10 | PASS |
| KL term gradient | 9.71e‑11 | PASS |
| GRPO advantages sum to 0 | 0 | PASS |
| equal rewards → 0 advantage | 0 | PASS |
| **GRPO learns sum‑to‑target** | acc 1.000 | PASS |

Headless‑Chromium smoke test across all 7 modules: **zero console/page errors**; GRPO reached 100% accuracy; reward‑hacking module reproduced proxy=1.00 / true‑acc=5%; variance reduction 7.1×; all live gradient checks "ALL PASS".

## Lessons applied

- Built and node‑tested the entire engine (`scratch/engine.js` + `scratch/test.js`) **before** writing any UI — caught nothing because the math was checked first; the UI then embedded the *verbatim* validated engine.
- Validated embedded JS with `new Function(script)` and a real headless browser pass, not just a syntax check.
- Two bugs caught pre‑ship: a CSS token typo, and a closing `}` swallowed by a `//` line comment (switched to `/* */`).
- Static‑HTML `vercel.json` = `{"cleanUrls": true}` only. Data embedded inline; no `fetch`.

## Notes for CLAUDE.md

- The RL objective is architecture‑agnostic — an MLP policy makes gradient checks exhaustive and training instant while teaching the identical mechanism.
- Reward hacking is best shown with a *concretely* gameable proxy (digit magnitude) so the divergence between proxy and truth is stark and immediate.
- Keep scientific claims either (a) computed live on‑page, or (b) backed by a committed test — don't assert fixed numbers the demo can't reproduce (the KL‑drift claim was left interactive rather than hard‑coded because it was noisy on an easy task).
