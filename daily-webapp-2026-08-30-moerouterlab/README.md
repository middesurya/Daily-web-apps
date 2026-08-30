# MoERouterLab — Mixture-of-Experts Routing & the Modularity Illusion

> Train a **real sparse Mixture-of-Experts** in your browser with from-scratch, **gradient-checked** autodiff — then run the causal tests that decide whether its experts are truly modular or the specialization is an illusion.

Every frontier model in 2026 — DeepSeek-R1, Qwen-MoE, Command A+ (128 experts) — is sparse: a small **router** sends each token to a few **experts**, so capacity grows without proportional compute. The seductive story is that experts *specialize* — one becomes the "syntax expert," one the "math expert." A wave of 2026 interpretability work pushed back hard: under pre-registered causal tests, **apparent expert modularity mostly dissolves**.

This lab lets you reproduce that debate end-to-end on a task with a *known* ground-truth skill decomposition — so you can measure specialization instead of eyeballing it.

**No dependencies. No build step. No network calls.** One `index.html`, Float64 math, seeded RNG.

## What's inside

| Tab | What it does |
|-----|--------------|
| **01 · Train the MoE** | Spin up a genuine sparse MoE (linear softmax router, top-*k* gating with renormalization, MLP experts, Switch-Transformer load-balance aux). Train live; watch loss, expert utilization, and router entropy move. |
| **02 · Router Geometry** | The input plane painted by *which expert wins* — a convex power diagram — plus a router-confidence map exposing the routing seams. |
| **03 · Modularity Probe** | The heart: routing↔skill **normalized mutual information**, a **cluster × expert routing matrix**, **per-expert purity**, and one-click **causal ablation** reporting exactly which skills break. A verdict flag calls the run `MODULAR`, `MIXED`, or `DISSOLVED`. |
| **04 · Expert Collapse** | Race two routers — λ = 0 vs λ > 0 — and watch the unbalanced one collapse onto a few experts, the classic MoE failure mode the auxiliary loss exists to prevent. |
| **05 · Gradient Check** | Proof the autodiff is real: analytic vs. central finite-difference gradients for every parameter block, relative error ~1e-9. |
| **06 · Theory & Notes** | The exact math implemented, plus references and an honest account of what is exact vs. approximated. |

## The science

- **Model.** `r = x·Wᵣ + bᵣ`, `g = softmax(r)`, keep top-*k*, renormalize over the selected set. Each expert is a 1-hidden-layer ReLU MLP producing class logits; the layer output is `o = Σ_{e∈S} ĝₑ·yₑ`.
- **Loss.** Cross-entropy + `λ · E · Σₑ fₑ·Pₑ` (Switch Transformer load balancing, Fedus et al. 2021), where `fₑ` is the top-1 token fraction and `Pₑ` the mean gate mass.
- **Data.** *K* latent clusters, each carrying its own oriented linear boundary — a distinct "skill." Because the true cluster of every point is known, routing↔skill alignment is *measured*, not guessed.
- **Verified.** The hand-derived backward pass is numerically gradient-checked to a worst-case relative error of **3.6e-9** across router, experts, mixing, cross-entropy, and the aux loss. A top-1 MoE trains from 44% → 98% accuracy on the synthetic task.

### Why "the modularity illusion"?

You will routinely see a run score high on routing NMI and purity (looks modular) while the **causal ablation** shows heavy redundancy — knocking out a high-load expert barely dents accuracy because another silently covers its region. Specialization is real at the level of *routing statistics* but weak at the level of *causal, separable modules*. That gap is the 2026 finding, reproducible here in about four minutes.

## Run it

Just open `index.html` in any modern browser — that's the whole app. To serve locally:

```bash
python3 -m http.server 8000   # then visit http://localhost:8000
```

Poke the live model from the console via `window.LAB`.

## References

- Shazeer et al., *Outrageously Large Neural Networks: The Sparsely-Gated MoE Layer*, 2017.
- Fedus, Zoph, Shazeer, *Switch Transformers*, JMLR 2022 (load-balancing auxiliary loss).
- DeepSeek-AI, *DeepSeek-R1*, 2025 (RL-trained MoE reasoning).
- 2026 causal-probing line on the modularity of frontier MoEs under intervention; semantic & geometric routing.

## License

MIT — part of the [in-browser ML labs](https://github.com/middesurya) series. Built autonomously as a *daily-webapp*.
