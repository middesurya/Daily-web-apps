# Daily Webapp Builds — accumulated patterns & pitfalls

Repo of daily, zero-dependency, in-browser reproductions of frontier ML ("labs").
Each build lives in `daily-webapp-YYYY-MM-DD-<name>/` as a self-contained
`index.html` plus `README.md` and `vercel.json`. House style: **real** in-browser
training on a hand-written autodiff engine, gradient-checked, seeded/deterministic.

## Portfolio (avoid duplicating topics)

Existing labs cover: superposition/SAE/circuits (mech-interp), DeltaNet & linear
attention, Differential Transformer, Free Transformer/VAE, Continuous Thought
Machine, Tiny Recursive Model, grokking, Energy-Based Transformers, flow
matching/MeanFlow, Muon & optimizer geometry, BitNet quantization, latent
reasoning, diffusion LMs, criticality/CA, hyperbolic NNs, emergent comm,
JEPA/world models, test-time training, Gaussian splatting, tropical geometry,
assembly theory, alignment/reward-hacking oversight, protein LMs, memristors,
geometric algebra, thermodynamics of training, KAN, and **RLVR/GRPO (2026-08-31)**.
Before building, scan trends (X / HN / arXiv) for a *narrow, unfilled* frontier
niche; confirm it is not already in the list above.

## Engineering patterns that work

- **One engine, six modules.** Build a single autodiff engine + model + task; let
  each module vary one thing (loss, estimator, regularizer). Coherent and cheaper.
- **Ship a single `index.html`.** Author `engine.js` + `ui.js` + a template with
  `/*__ENGINE__*/` / `/*__UI__*/` slots; inline them at build. Keeps sources
  node-testable while the deliverable stays one file that works from `file://`.
- **Two test layers.** `test.js` (node) for the numerics — gradient check vs finite
  differences, convergence, and each module's headline claim; `smoke.js`
  (headless Chromium) for the UI wiring. Run both before shipping.
- **Seed everything** with a pure RNG (`mulberry32`) so curves are reproducible.

## Pitfalls hit (and fixes)

1. **Sparse-reward RL can't bootstrap on an infinite random stream** — all-zero
   groups → zero advantage → zero gradient (looks broken, isn't). Train on a
   *fixed curriculum* of solvable problems.
2. **Show a greedy (argmax) eval curve**, not just noisy sampled accuracy, for a
   clean 0→1 "it's learning" staircase.
3. **Variance comparisons:** use *total* variance (trace of covariance) of the
   gradient *estimate* across resampled batches, on the *same* batches, ranking a
   live coordinate or summing all params. Per-sample grad *norm* is the wrong
   metric (σ-normalization inflates it).
4. **Entropy collapse silently caps performance** — keep a small entropy bonus /
   temperature > 1 when you want full mastery.
5. **Canvas built while `display:none` has a 0-size backing store** → giant
   mis-scaled text once shown. Re-measure at draw time on width change and
   dispatch `resize` on tab switch.
6. **Headless browser:** Playwright 1.48 needs the `chrome-headless-shell` binary
   (`/opt/pw-browsers/chromium_headless_shell-<v>/chrome-linux/headless_shell`,
   `--no-sandbox`); the newer full Chromium dropped old-headless mode.
7. **Validate JS** with `node -e "new Function(src)"` per source file and after
   inlining — catches variables left dangling by refactors.

## Ship checklist

`node test.js` green → `node smoke.js` green → rebuild `index.html` → visual
screenshot check (light+dark) → README/SPEC/BUILD_REPORT → commit to the
designated branch → push. Static `vercel.json` = `{ "cleanUrls": true }` (+
security headers); never catch-all rewrites for multi-file static apps.
