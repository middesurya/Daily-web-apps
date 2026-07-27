# SPEC — DiffuLM Lab

**Date:** 2026-07-27 · **Type:** interactive from-scratch ML laboratory (single-file web app)

## The idea

An interactive lab for **masked discrete diffusion language models** (LLaDA-style) that trains a real bidirectional transformer live in the browser and demonstrates the three properties that distinguish diffusion LMs from autoregressive ones: **bidirectional context**, **parallel / any-order decoding**, and **native infilling**.

## Why this idea (selection)

Scored against the daily-webapp rubric — Novelty (3×), Feasibility (3×), Wow (2×), Learning (2×), Utility (1×):

- **Novelty (top):** Diffusion LMs were the single hottest AI research direction on X / in the Bay Area labs in mid-2026 (LLaDA, Mercury by Inception Labs, Gemini Diffusion). Checked against the author's 75 prior daily-webapp labs — **every** one is autoregressive-transformer / classical-ML / physics-flavored. **None** covers discrete diffusion for *text*. Distinct architecture, distinct decode paradigm.
- **Feasibility (high):** The whole thing is a tiny transformer + masked cross-entropy; masked-diffusion training is stable (BERT-like) and reaches ~100% grammatical generation on a toy grammar in ~35 s in-browser. Verified in Node before building the UI.
- **Wow:** Watching a fully-masked sequence crystallize into a grammatical sentence *in parallel*, and pinning tokens to steer infilling, are visually and conceptually striking.
- **Learning:** Teaches the forward masking process, the reverse denoising loop, confidence remasking, the steps↔quality tradeoff, and the AR-vs-diffusion contrast — the real primitives of the field.

## Scope

- **Grammar / data:** synthetic `AgreeLang`, fixed length 8: `[BOS] det adj noun verb det noun [EOS]` with number-agreement chains (det↔noun↔verb). Machine-checkable correctness; bidirectional dependencies by construction.
- **Model:** 2-layer, 3-head bidirectional transformer, d=48, vocab 28, ~58k params.
- **Engine:** hand-written reverse-mode tensor autodiff (matmul, layernorm, softmax, gelu, gather, masked CE) + Adam. No dependencies.
- **UI:** 6 tabbed modules, dark theme, Canvas 2D visualizations, live chunked training.

## Success criteria (all met)

1. Model trains live and reaches ≥95% grammatical unconditional generation. ✅ (~100%)
2. Steps-vs-quality curve reproduces the parallel-decoding signature (low T crude, saturates fast). ✅
3. Confidence-first remasking beats random. ✅
4. Infilling satisfies pinned constraints with correct agreement, including right→left. ✅ (100%)
5. Zero runtime console errors across all modules in a real browser. ✅
6. Fully self-contained single `index.html`. ✅

## Non-goals

Real natural-language corpora, tokenizer training, GPU/WebGL, or matching production dLLM scale. The point is a legible, verifiable, from-scratch reconstruction of the *mechanism*.
