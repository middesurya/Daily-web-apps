# MoELab — Mixture-of-Experts Routing Laboratory

**Train real sparse Mixture-of-Experts routers in your browser.** Watch experts
*specialize*, routers *collapse*, and DeepSeek-style *auxiliary-loss-free
balancing* even out the load — all on a from-scratch, gradient-checked autodiff
engine. Zero dependencies, zero network calls, one HTML file.

> Every 2026 frontier model — DeepSeek-V3, Qwen3-MoE, Llama 4, Kimi K2 — is a
> Mixture-of-Experts. MoELab is a hands-on lab for the one component that makes
> them work: **the router.**

**Live demo:** _(Vercel URL added on deploy)_ · **Source:** [github.com/middesurya](https://github.com/middesurya)

---

## Why this exists

MoE is the architecture that decoupled *knowledge* (total parameters) from
*compute* (active parameters per token). A model can carry hundreds of billions
of parameters yet do the FLOPs of a small dense one, because a tiny router wakes
up only a few experts per token. But that same router is where MoE goes wrong —
load collapse, dead experts, dropped tokens. MoELab lets you *drive* those
dynamics instead of reading about them.

Nothing here is mocked. Six modules run a real reverse-mode autodiff engine
(~250 lines, numerically gradient-checked to **~1e-11**) and train live MoE
layers in your browser.

## The six modules

1. **The Router** — drag a token across the plane and watch the softmax gating
   network route it. See top-k selection and the sparsity trick in one picture.
2. **Emergent Specialization** — train an MoE end-to-end and watch four experts
   *self-organize*, each claiming a region of the input space. Nobody supervises
   the split; it falls out of the task. Reaches 100% accuracy live.
3. **Collapse & the Aux-Loss-Free Fix** — routers left alone skew their load and
   let experts die. Compare three regimes side by side: **no balancing**, the
   classic **auxiliary loss** (which taxes accuracy), and DeepSeek-V3's
   **auxiliary-loss-free bias nudge** (which balances at *zero* cost to accuracy).
   Watch the load-CV curve fall to the floor.
4. **Token-Choice vs Expert-Choice** — the two dual routing paradigms.
   Token-choice can overflow and drop tokens; expert-choice guarantees perfect
   balance but can starve tokens. Interactive assignment matrix with a capacity
   slider.
5. **The Sparsity Bargain** — dial a 2026-style MoE (d_model, experts, top-k,
   shared experts, layers) and see total vs active parameters in raw numbers,
   next to the DeepSeek-V3 reference (671B total / ~37B active).
6. **Reading the Router** — a trained router is an interpretability instrument.
   Train a fresh MoE, then inspect the token→expert heatmap, each expert's
   receptive field, and a hard specialization score (normalized mutual
   information between cluster and chosen expert).

## The science, honestly

A few things this lab makes tangible — including one that surprised me while
building it:

- **Top-1 routing needs the *raw* gate probability as its multiplier.** If you
  renormalize the selected gate to 1 (a natural-looking choice), the router's
  softmax cancels out of the forward pass entirely and **the router never
  receives a gradient**. The Switch/DeepSeek formulation keeps the raw gate value
  precisely to give the router a learning signal. MoELab's engine does the same.
- **Auxiliary load-balancing loss genuinely fights the task.** Turn it up in
  Module 3 and accuracy visibly drops — this is exactly why DeepSeek-V3 moved to
  an auxiliary-loss-free scheme.
- **Balancing prevents collapse; it doesn't manufacture usefulness.** Redundant
  experts (more experts than the task needs) stay unused no matter how you
  balance — a nuance the flashy "revive dead experts" framing usually skips.

The aux-loss-free update here uses a proportional error term
`b_e ← b_e + u·(load̄ − load_e)/load̄` — the same gradient-free principle as
DeepSeek's `sign(·)` rule, tuned to converge inside a few hundred in-browser
steps.

## Tech

- **Single `index.html`**, no build step, no dependencies, no network.
- **Custom autodiff**: reverse-mode over 2-D Float64 tensors — matmul, addRow,
  relu, row-softmax, elementwise/broadcast scaling, cross-entropy, plus a
  differentiable Switch-style aux-loss surrogate. Backprop via topological sort.
- **MoE layer**: linear router → softmax gates → top-k mask → dense-computed
  experts recombined by gate weight; aux-loss and aux-loss-free balancing.
- Verified with finite-difference gradient checks and multi-seed training runs
  before shipping.

## Run locally

```bash
# it's one static file — any static server works
python3 -m http.server 8000
# open http://localhost:8000
```

## References

- Shazeer et al., *Outrageously Large Neural Networks* (sparse MoE, 2017)
- Fedus et al., *Switch Transformer* (2021)
- Zhou et al., *Mixture-of-Experts with Expert Choice Routing* (2022)
- Wang et al., *Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts* (2024, DeepSeek)

## License

MIT © 2026 — part of the [daily-webapp](https://github.com/middesurya) series.
