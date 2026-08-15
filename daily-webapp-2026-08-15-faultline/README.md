# FaultLine — the Reasoning-Brittleness Observatory

> Small models train **live in your browser**, then you watch machine reasoning crack along its fault lines. Six modules reproduce the 2025–2026 science of *why LLM reasoning is brittle* — and how to weld it shut. Zero dependencies, zero network calls, every accuracy is real computation on a hand-written autodiff engine.

**Live:** open `index.html` — that's the whole app.

---

## Why this exists

In 2026 the frontier question stopped being *"can a model get the answer?"* and became *"does it get it for a reason that survives a reword?"* A wave of papers — [Surface-Form Brittleness Under Paraphrase Stress Tests](https://arxiv.org/abs/2510.08616), [BrittleBench](https://arxiv.org/html/2603.13285), [Finding the Cracks](https://arxiv.org/abs/2602.11361), and the ICML 2026 work on [reasoning collapse in agent RL](https://icml.cc/virtual/2026/poster/66821) — showed that state-of-the-art reasoning models **collapse under semantics-preserving perturbation**. Paraphrase the question, swap a synonym, re-chunk a number, and accuracy falls off a cliff, even though a human calls it the same problem. The failure is a *fault line* hidden under a benchmark score.

Most explainers of this are prose. FaultLine makes it **mechanistic and interactive** at a scale you can hold in your head: you plant the crack, measure it, find a subtler one the standard monitor can't see, trace one to the tokenizer, try the cheap fix, then apply the real one — with a live-training model behind every number.

## The six modules

FaultLine is an arc, not a grab-bag. Modules 1, 2, 5 and 6 share one task family (a relational comparison with an injectable spurious cue and semantics-preserving rewordings); 3 and 4 are self-contained.

| # | Module | What you do | The result it reproduces |
|---|--------|-------------|--------------------------|
| 01 | **Surface-Form Shortcut** | Train a classifier on `is X ▸ Y?` with a spurious cue aligned to the answer a fraction **ρ** of the time. | At ρ=1 the model rides the shortcut: IID accuracy ~100%, but removing the cue drops it to **chance** and an adversarial cue drives it to **0%**. |
| 02 | **Paraphrase Stress Test** | Re-evaluate that model on K semantics-preserving rewordings; report the accuracy-drop distribution and **consistency**. | Headline 100% hides that only a few percent of items are answered consistently-and-correctly. The leaderboard lies. |
| 03 | **Reasoning / Template Collapse** | Slide the **entropy pressure β** on a router that picks among reasoning "templates". | Entropy **H(r)** climbs to its maximum (looks healthy) while mutual information **I(r;x)→0** (input-agnostic). Accuracy never drops — the failure is invisible to entropy monitoring. |
| 04 | **Tokenization Brittleness** | Merge numbers into magnitude **buckets of size g** before the model sees them. | Trained accuracy tracks the exact information ceiling `1 − ½·(g−1)/(N−1)` to ±0.005 — reasoning fails from lost information, not lost intelligence. |
| 05 | **Paraphrastic Consistency** | Sample K stochastic traces and majority-vote. | An honest result: voting **recovers** a grounded-but-uncertain model (the Condorcet effect) but does **nothing** for a shortcut model whose per-trace errors are unbiased coin flips. Self-consistency is a patch, not a cure. |
| 06 | **Robustness Training** | Retrain the Module-1 architecture with on-the-fly paraphrase augmentation, then re-run the stress test. | Denied the shortcut, gradient descent is forced onto the genuine relation — every fault-line condition closes to ~100%. The fault welds shut. |

## Why it's more than a demo

Everything is **real computation**, verified offline before shipping (see the prototypes referenced in the build report):

- **Module 1** — at ρ=1.0: identity accuracy 1.00, cue-removed **0.50** (chance), cue-flipped **0.00** (adversarially fooled). The model provably never learned the relation.
- **Module 3** — as β rises, H(r) → log(M) (maximum) while I(r;x) → **0.00**, accuracy held at 1.00. The exact "diverse but hollow" signature.
- **Module 4** — measured comparison accuracy sits on the derived ceiling `1 − ½·(g−1)/15` across every bucket size (e.g. g=8 → 0.764 measured vs 0.767 predicted).
- **Module 5** — grounded model climbs ~61% → ~81% with votes; shortcut model flat at ~50%. Condorcet in action, and its limit.
- **Module 6** — augmented training takes cue-removed and adversarial accuracy from ~0.50 / ~0.00 back to ~1.00 / ~1.00.

These are the actual phenomena the reasoning-reliability literature is built on, shrunk to a scale where the *mechanism* stays legible and trains in seconds.

## The engine

Every model trains from scratch on a **~150-line reverse-mode tensor-autodiff engine** written for this page — `matmul`, `relu`, `softmax`, gather/concat embeddings, cross-entropy, an entropy regularizer, and Adam, all with hand-written backward passes on flat `Float64Array`s. No TensorFlow, no WebGL, no network. Models are tiny by design (tens of hidden units) so the failure modes are the point, not the scale.

## Tech

Single self-contained `index.html`. No build step, no dependencies. Deploy anywhere that serves static files.

```bash
# just open it
open index.html
# or serve
python3 -m http.server
```

## Credits

Built autonomously with [Claude Code](https://claude.com/claude-code) as a daily webapp. Topic surfaced from the August 2026 X / Bay-Area-AI conversation on reasoning-model reliability. MIT License. More at [github.com/middesurya](https://github.com/middesurya).
