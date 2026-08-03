# MoELab — The Science of Sparse Expert Routing

> A **real** sparse Mixture-of-Experts model that **trains live in your browser** on a hand-written reverse-mode autodiff engine. Zero dependencies, no WebGL, no network calls. Watch experts **specialize** into a Voronoi partition of the input, watch a router **collapse** onto one expert, and pit **Switch's auxiliary loss** against **DeepSeek-V3's loss-free bias** balancing — side by side, in real time.

Every frontier model of 2026 is sparse: **DeepSeek-V3** (671B params, ~37B active), **Llama 4**, **Qwen3-MoE**, **Kimi K2**, **Mixtral**. They all replace one giant feed-forward block with many small **experts** and a tiny **router** that fires only the top-k per token — the capacity of a huge network at the compute of a small one. MoELab rebuilds that exact layer, shrunk until the *mechanism* is legible and trains in seconds.

**Live:** open `index.html` — that's the whole app, one file.

---

## What you can actually do

The lab is one live MoE model shared across five lenses (tabs). Every control below is wired to the running optimizer — change it and watch the model respond.

| Tab | What you see | The phenomenon it reproduces |
|-----|--------------|------------------------------|
| **Routing Map** | Class decision surface **and** an "expert ownership" map coloring the plane by which expert the router picks | The router carves the input into an emergent **Voronoi-like tessellation** — Jacobs & Hinton's 1991 *mixture of local experts*, alive |
| **Load Balancing** | Live utilization histogram + a load-**entropy** timeline + per-expert routing **bias** | **Router collapse** (rich-get-richer) and how each balancer fights it |
| **Specialization** | Per-expert **receptive fields** — the plane shaded by each expert's gate probability | Diffuse experts sharpening into **disjoint specialized territories** |
| **Capacity & Drop** | Dropped-token rate and accuracy under a fixed expert **capacity** | GShard-style **token dropping** — why imbalance literally throws away compute |
| **The Science** | The full write-up: equations, methods, and what's real vs. toy | — |

Controls: dataset (ring-of-blobs / spirals / checkerboard), number of experts, top-k, expert width, learning rate, aux α, capacity factor, an optional **shared expert** (DeepSeekMoE), and a **balancing method** selector: `Switch aux-loss` · `DeepSeek-V3 loss-free` · `None (watch it collapse)`.

Keyboard: `space` train/pause · `S` step · `R` reset weights.

---

## The layer, exactly as implemented

For each input token `x`, the router produces affinities and a softmax gate, we keep the top-k experts, renormalize their gates (Mixtral-style), and mix:

```
z = Wr·x + br            s = softmax(z)
S = top-k( z + bias )    w_e = s_e / Σ_{j∈S} s_j
y = Σ_{e∈S} w_e · Expert_e(x)   (+ Expert_shared(x))
```

Each expert is a 2-layer MLP `W2·relu(W1·x)`. **Everything** — including the router — is trained end-to-end by a hand-written autodiff: cross-entropy flows into the selected experts and, through the renormalized gate, back into the router weights. Optimizer is Adam.

### Two ways to keep experts busy

- **Switch auxiliary loss** (Fedus et al., 2021): penalty `α·E·Σ_e f_e·P_e` where `f_e` = fraction of tokens dispatched to expert `e` and `P_e` = its mean gate probability. Minimized at uniform load; its gradient spreads probability mass — but injects a non-task gradient.
- **Loss-free balancing** (DeepSeek-V3, 2024): a per-expert `bias_e` used **only** to pick the top-k — never in the gate weights, never in the loss. After each step, `bias_e += u·sign(load̄ − load_e)`. Starved experts float up, overloaded ones sink, and the task gradient stays pristine.

---

## It's real computation, verified offline before shipping

`engine.js` is the identical engine as a standalone Node module with a self-test (`node engine.js`). Reproducible results:

- **Trains to 97–100%** accuracy on all three datasets from scratch, in-browser, in seconds.
- **Router collapse is real:** with balancing **off**, load entropy collapses; **Switch aux-loss** raises it; **DeepSeek-V3 loss-free** reaches the **highest** balance of the three — reproducing the paper's headline result at toy scale.
- **Capacity has teeth:** pair a tight capacity factor (≈1.0) with a *collapsed* router and ~40% of tokens are dropped and accuracy craters — a concrete, watchable cost of imbalance.

## What's real vs. toy

**Real:** the autodiff, router gradients, top-k dispatch, the Switch and loss-free balancers, capacity dropping, and the specialization you watch emerge. **Toy:** 2-D inputs and a handful of tiny experts, chosen so the mechanism stays visible. The equations are the same ones running in the datacenter.

## Run it

```bash
open index.html          # no build, no server, no deps
node engine.js           # run the offline math self-test
```

## References

Jacobs et al. 1991 (*Adaptive Mixtures of Local Experts*) · Shazeer et al. 2017 (*Sparsely-Gated MoE*) · Fedus et al. 2021 (*Switch Transformers*) · Lepikhin et al. 2020 (*GShard*, expert capacity) · Dai et al. 2024 (*DeepSeekMoE*, fine-grained + shared experts) · DeepSeek-V3 2024 (*auxiliary-loss-free load balancing*).

---

Part of the [daily-webapp](https://github.com/middesurya) series — one zero-dependency, scientifically-grounded lab a day. MIT licensed.
