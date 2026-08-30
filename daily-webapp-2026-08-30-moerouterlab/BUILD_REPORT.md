# Build Report — MoERouterLab (2026-08-30)

## Selection rationale

**Constraint:** the builder's GitHub already hosts ~29 in-browser ML "labs" (DeltaNet, Free Transformer, Differential Transformer, CTM, TRM, grokking, EBT, flow matching, Muon, BitNet, circuit tracing, diffusion LM, JEPA world models, KAN, …). All train real models from scratch with gradient-checked autodiff. The brief: stay in that lane, but find a **narrower, breakthrough niche not yet covered**, aligned with current X / Bay-Area AI trends.

**Gap found:** none of the existing labs touch **Mixture-of-Experts routing** — arguably *the* central architectural topic of every 2026 frontier model (DeepSeek-R1, Qwen-MoE, Command A+ with 128 experts). And the hottest *interpretability* angle on MoE in 2026 is the "**expert modularity is an illusion**" debate: pre-registered causal tests show apparent expert specialization largely dissolves under intervention (arXiv 2606.25092 and the semantic/geometric-routing line).

**Scoring (Novelty 3×, Feasibility 3×, Wow 2×, Learning 2×, Utility 1×):** MoE routing + modularity probe scored highest — genuinely novel vs. the existing catalog, highly feasible as a small in-browser model, high wow (live causal ablation), high learning value (reproduces a live research controversy), solid utility (a teaching instrument).

## What was built

A single-file, dependency-free lab with six modules:

1. **Train** — real sparse MoE, live SGD+momentum, loss / utilization / entropy readouts.
2. **Router Geometry** — winning-expert power diagram + confidence/seam map.
3. **Modularity Probe** — routing↔skill NMI, cluster×expert matrix, per-expert purity, causal single- and all-expert ablation, automatic `MODULAR / MIXED / DISSOLVED` verdict.
4. **Expert Collapse** — λ=0 vs λ>0 race with live utilization bands.
5. **Gradient Check** — analytic vs finite-difference table.
6. **Theory & Notes** — full math + honesty section.

### Architecture
- Linear softmax router `Wᵣ ∈ ℝ^{2×E}`, top-*k* selection with renormalization over the selected set.
- Experts: 1-hidden-layer ReLU MLPs → class logits; output = gate-weighted sum.
- Switch-Transformer load-balance auxiliary loss `λ·E·Σ fₑPₑ`.
- Data: *K* Gaussian clusters, each with a distinct oriented linear boundary = a ground-truth "skill."
- Optimizer: SGD + momentum, Float64, seeded xorshift128 RNG for full reproducibility.

## Verification

| Check | Result |
|-------|--------|
| JS syntax (`node --check`) | ✅ pass |
| Gradient check, dense mode, 8 param blocks | ✅ worst relative error **3.6e-9** |
| Training sanity (top-1, E=6, K=4) | ✅ 44% → **98.4%** accuracy in 1500 steps |
| Modularity metrics | NMI 0.767, mixed purity 0.55–1.00 (partial specialization) |
| Collapse demo (λ=0 vs 0.03, E=8) | ✅ 5/8 → **8/8** active experts |
| Browser smoke test (Playwright, all tabs + interactions) | ✅ **0** console/page errors |
| Visual QA (3 screenshots) | ✅ clean, on-brand |

## Build lessons

1. **Gradient-check in the fully-differentiable regime.** Top-*k* selection is a discrete argmax; a finite-difference ε can flip the selected set and corrupt the check at the seam. Checking with `k = E` (dense) exercises every path smoothly; real top-*k* training reuses the identical backward with the selection mask held constant (straight-through) — the production-standard choice. State this explicitly in the UI so the honesty is visible.
2. **The load-balance aux gradient flows through `Pₑ` only.** `fₑ` (top-1 counts) uses a non-differentiable argmax and is treated as constant — matching Switch Transformer. Getting this right is what makes the numeric check pass.
3. **Design the tension in on purpose.** The most instructive outcome is when routing stats say "modular" but ablation says "redundant." That contradiction *is* the lab's thesis; the verdict copy names it rather than hiding it.
4. **Warm-start the first paint.** 60 silent steps at load means the first screen already shows structure instead of noise — much better first impression for a training lab.
5. Reused the established lab conventions: dark theme, tabbed modules, canvas viz, `window.LAB` console handle, `{"cleanUrls": true}` vercel config.

## Files
- `index.html` — the entire app (~1150 lines, self-contained)
- `vercel.json` — static hosting config
- `README.md`, `SPEC.md`, `BUILD_REPORT.md`
