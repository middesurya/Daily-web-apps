# FastWeightLab — SPEC

**Date:** 2026-07-16
**One-liner:** Interactive laboratory for *fast-weight programming*, the **delta rule**, and matrix-valued **associative memory** — the unifying lens behind linear attention, DeltaNet, Mamba, Titans, and NVIDIA's 2026 **Gated DeltaNet-2**.

## Why this idea

Trending on X and in Bay-Area AI labs (July 2026): the realization that modern sub-quadratic sequence models are all *fast weight programmers*. Their recurrent state is a `d×d` associative memory that is **written to at test time by one online gradient step of a local regression loss**. NVIDIA's Gated DeltaNet-2 (May 2026, "Decoupling Erase and Write in Linear Attention") is the freshest node on this thread and topped RULER long-context retrieval.

No existing lab in the collection covers this: `tttlab` is broad test-time *training*, `mambalab` is the selective *scan*. This lab is specifically about the **write/read mechanics of the memory matrix** and the delta rule's error correction — a distinct, deeper altitude.

## Scoring
- Novelty ×3: 3/3 — delta-rule/fast-weight memory not covered anywhere in the profile.
- Feasibility ×3: 3/3 — pure client-side linear algebra, small matrices, canvas.
- Wow ×2: 3/3 — watch a memory matrix self-correct and see the capacity cliff live.
- Learning ×2: 3/3 — makes a hard 2026 theory tangible.
- Utility ×1: 2/3 — educational / research explainer.

## Modules (single-file, dependency-free, vanilla JS + canvas)
1. **Overview** — the big idea + 30-year timeline (Hebb → Hopfield → Schmidhuber fast weights → Linear Transformers → DeltaNet → Mamba/Gated → Titans/ATLAS → Gated DeltaNet-2) + unification table.
2. **Memory** — write N key→value pairs into a `d×d` matrix, visualize W as a heatmap, query it, see per-pair recall.
3. **Write Rules** — stream tokens; compare Hebbian (linear attn) vs Delta vs Gated-Delta recall live.
4. **Regression** — the delta update *is* one SGD step on ½‖v−Wk‖²; watch the loss descend, break it with a too-large step, fix it with momentum (Titans).
5. **Capacity** — sweep #pairs vs recall for each rule; find the interference cliff near N≈d.
6. **Haystack** — needle-in-a-haystack over a long noisy sequence with a forget gate (RULER intuition).
7. **Decouple** — Gated DeltaNet-2's channel-wise erase gate (key side) vs write gate (value side).
8. **Math & Refs** — equations, the unification table, citations.

## Tech
Single `index.html`, no build, no network calls, all data generated in-browser with a seeded PRNG. `vercel.json` = static with `cleanUrls`. MIT.
