# TokenFreeLab — Tokenizer-Free Language Models & Dynamic Chunking

> **Kill the tokenizer. Learn where words begin.**
> An interactive, zero-dependency laboratory for the "death of the tokenizer" movement — the fastest-moving frontier in LLM architecture. Every model here **trains live in your browser** on a hand-written reverse-mode autodiff engine. No frameworks, no WebGL, no network calls.

**Live:** open `index.html` — that's the whole app. One file, ~1,300 lines, runs anywhere.

Every large language model still begins with a frozen, hand-built tokenizer — the one component of the stack that never learns. It's deterministic, non-differentiable, English-biased, and blind to spelling ("how many r's in *strawberry*?"). In 2024–2026 two architectures set out to delete it, and this lab rebuilds both from scratch, small enough that the *mechanisms* stay legible:

- **BLT — Byte Latent Transformer** (Meta FAIR, [arXiv:2412.09871](https://arxiv.org/abs/2412.09871), *"Patches Scale Better Than Tokens"*): dynamic, entropy-based **patching** of raw bytes.
- **H-Net — Dynamic Chunking** (Hwang, Wang & Gu, 2025): fully **end-to-end learned** chunking, no tokenizer *and* no entropy model.

---

## The six modules

The lab is a curriculum: from *why the tokenizer is a liability* to *how to remove it entirely and learn its job with gradients.*

| # | Module | What you do | The result it reproduces |
|---|--------|-------------|--------------------------|
| 01 | **Tokenizer Autopsy** | Train a real BPE on the page's corpus; watch it shatter words | The classic tokenizer failures: letter-counting, spelling, arithmetic, rare words, the non-English "token tax" |
| 02 | **The Entropy Model** | Train a 1-layer byte transformer; watch per-byte surprise **H(xₜ\|x&lt;ₜ)** live | BLT's core signal — uncertainty collapses inside words, spikes at word starts |
| 03 | **Dynamic Patching** | Cut patches by entropy (global-θ and Δ-monotonic) vs whitespace/fixed | BLT's adaptive compute allocation: predictable bytes get cheaper |
| 04 | **The BLT Architecture** | Train a full byte encoder → latent transformer → byte decoder end-to-end, then generate | The patch bottleneck — the expensive transformer runs once per *patch*, not per byte |
| 05 | **H-Net** | Train a **differentiable** chunker: cosine routing + confidence smoothing + ratio loss | The mechanism that makes discrete "cut / don't-cut" trainable by backprop alone |
| 06 | **Compute & Robustness Arena** | Play with iso-FLOP scaling, typo robustness, and character-level tasks | *Why* deleting the tokenizer pays off: adaptive FLOPs, noise-stable bytes, native char reasoning |

Modules **02 → 03 → 04** chain on one shared entropy model, so BLT's "train the entropy model, freeze it, train the main model on its patches" recipe is end-to-end on this page.

---

## Why it's more than a demo

Everything is **real computation**, verified offline (`node` gradient-checks vs finite differences to ~1e-12) before shipping:

- A from-scratch **reverse-mode autodiff engine** (matmul, layernorm, softmax attention, cross-entropy, Adam) — every gradient checked analytically.
- The **entropy model** is a real 1-layer causal transformer; its loss drops in **bits per byte** and its surprise map genuinely concentrates at word onsets.
- **BLT** trains **end-to-end through a patch bottleneck** — custom autodiff ops (`meanPool`, `broadcastPrevPatch`) push gradients from the byte loss back through the patch representations — and then generates byte-by-byte.
- **H-Net's** routing uses the paper's **cosine-similarity** boundary score `pₜ = ½(1 − cos(qₜ, kₜ₋₁))`, a **confidence-smoothing** dechunker `zₜ = pₜ·cₜ + (1−pₜ)·zₜ₋₁` that makes the discrete chunk operation differentiable, and a **ratio loss** that holds compression at a target rate — all trained by next-byte loss alone.

### An honest note on scale
At this toy scale (a ~10 KB corpus, ~10 K-parameter models), H-Net's learned boundaries are **content-adaptive and modestly above a random baseline**, but they do **not** cleanly recover words — and the app says so, showing the alignment number next to the random baseline. Clean word/morpheme discovery is a property that emerges with **scale**; the point of Module 05 is that the *mechanism* — differentiable chunking — genuinely works and trains here. No result on this page is faked or hard-coded.

---

## The engine

`M` is a row-major `Float64Array` matrix with an optional gradient buffer. Ops push a backward closure onto a tape; `backward()` walks it in reverse. Tiny by design — the whole thing is a few hundred lines and every op has a finite-difference gradient check in the test harness.

```
matmul · add(+broadcast) · gelu · tanh · layernorm · softmaxRows
gather(embedding) · crossEntropy · causal/full attention · Adam
+ custom: meanPool · broadcastPrevPatch · routeCos · smoothEMA
```

## Run / hack

```bash
# nothing to install — just open it
open index.html          # or drag into a browser
```

No build step, no server, no dependencies. To retrain any model, hit **Reset** then **Train** in that module.

## Credits & sources

- **Byte Latent Transformer** — Pagnoni et al., Meta FAIR, 2024. [arXiv:2412.09871](https://arxiv.org/abs/2412.09871)
- **Dynamic Chunking / H-Net** — Hwang, Wang & Gu, 2025.
- Tokenization pathologies popularized by Andrej Karpathy's *"Let's build the GPT Tokenizer."*

Built autonomously with [Claude Code](https://claude.com/claude-code) as part of a daily webapp series. **MIT licensed.**
