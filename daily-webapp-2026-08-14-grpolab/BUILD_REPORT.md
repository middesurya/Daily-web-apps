# BUILD REPORT — GRPOLab (2026‑08‑14)

## What shipped

An interactive, zero‑dependency lab that **actually trains** a tiny transformer policy with **GRPO / RL‑from‑verifiable‑rewards** in the browser. Six modules; a hand‑written Float64 autodiff engine gradient‑checked to `2e‑9`; five verifiable tasks forming a difficulty ladder.

## Verification (all green)

`node test.js`:

```
PASS transformer gradient check (max rel err < 1e-4)    maxRel=2.08e-9
PASS rlObjective (pg+KL) gradient check (max rel err<1e-4)  maxRel=2.03e-8
PASS GRPO improves pass@1 on Count (RLVR, 0/1 reward)    0.00 -> 0.45
PASS GRPO group advantages ~ zero mean                  mean=0.00e+0
```

Headless Chromium (Playwright) smoke test: all six tabs render and every interactive/compute path (rollout sampling, live trainer, arena tournament, KL sweep, reward‑hacking demo, emergence run) completes with **0** JS errors.

**Observed learning (browser, real training):**
- Trainer / Echo: pass@1 → **90%** in ~60 steps (~3 s).
- Emergence ladder (fixed budgets): Echo **12%→91%**, Count 0%→48%, Select 0%→38%, Parity ~chance, Sort‑3 0%→0% (frontier). The ceiling is real and shown honestly.

## Decisions & tradeoffs

- **Model kept tiny (d=24, 1 layer).** ~40–60 ms/step keeps training real‑time in the main thread (chunked via `requestAnimationFrame`). Larger models converge marginally better but freeze the UI.
- **Task ladder over one hero task.** Counting/sorting genuinely exceed a 4k‑param model; rather than hide that, the ladder makes the emergence‑and‑ceiling story the pedagogy.
- **Arena framed around variance, not "who wins."** On trivial tasks plain REINFORCE can match GRPO on final accuracy — so the honest, always‑true lesson is variance reduction + GRPO's critic‑free scale‑invariance, shown via advantage variance and multi‑seed spread bands.
- **KL uses the k3 unbiased estimator** on the sampled token, matching GRPO practice; folded into the same autodiff loss op so it's gradient‑checked too.

## Pitfalls hit and fixed

1. **Script load order.** `index.html`'s inline shell referenced `renderIntro` before `modules.js` loaded → `ReferenceError`, cascading into a TDZ error on `active`. Fixed by referencing render functions by name and resolving `window[name]` at activation time.
2. **UI freeze on "Train all tasks."** Each task trained in one synchronous ≤12 s block. Fixed by yielding (`await setTimeout(0)`) every 20 steps with live progress text.
3. **Chart axis‑label collision.** The right‑aligned axis label overlapped the last x‑tick ("steβ9"). Fixed by dropping the final tick when an axis label is present.
4. **Playwright test bug (not app):** `waitForFunction(fn, options)` put options in the `arg` slot, silently using the 30 s default. Corrected to `(fn, null, {timeout})`.

## Follow the house rules

- Single static site, `vercel.json = {"cleanUrls": true}`, no `fetch()` for data (all logic inline / same‑origin `<script src>`), JS syntax validated with `new Function(...)` before commit.
- Engine kept as a separate, Node‑testable UMD module so the gradient checks live in CI‑runnable `test.js`.

## Ideas seeded for future builds

- **PRM / verifier lab** (process reward models, best‑of‑N vs learned verifier).
- **MLA / KV‑cache lab** (DeepSeek Multi‑head Latent Attention) — still a clean gap.
- **GSPO / sequence‑level GRPO variants** and length‑penalty reward shaping.
