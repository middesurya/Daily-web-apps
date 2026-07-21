# CLAUDE.md — build patterns & pitfalls (dLLMLab)

Learnings from building an in-browser masked-diffusion LM lab. These generalize to any "train a real neural net in the browser" Daily Webapp.

## Patterns that worked

- **Prove the engine before the model.** A numeric gradient check (analytic vs central finite differences over every parameter group) is the single highest-leverage test. When training stalled, gradcheck showing ~1e-7 error instantly redirected effort from "debug the autodiff" to "change the task." Ship it as `gradcheck.js` — it's also credibility.
- **Reproduce the app's exact model offline.** A deterministic integer RNG (mulberry32) + IEEE-754 math means the browser and Node train the *same* weights from the same seed. `train-verify.js` reruns the app's seed/data/steps and asserts quality gates — so "works offline" == "works for every visitor."
- **Xavier init (`1/√d`) for attention projections.** Small constant init (`0.02`) makes attention scores near-uniform and their gradients tiny; the model gets stuck in a marginal-only solution. Xavier scale fixes it.
- **Keep the engine task-agnostic; put the language in its own file.** `trainStep(model, opt, batch, vocab)` only needs `vocab.MASK`. The grammar lives in `lang.js`. Clean separation made the arithmetic→text pivot a 1-file change.
- **Chunk training with `await sleep(0)` every N steps** so the UI stays live and a Stop button works. Post a live status + loss curve.

## Pitfalls (cost real time)

- **Don't pick a *computation* task for a fast in-browser demo.** Modular arithmetic / any nonlinear conditional is a *grokking* task — delayed generalization needing 10k+ steps. It pins at chance for the ~1k steps a browser tolerates. Pick tasks the model can **memorize/interpolate** (structured text, associative recall) — they converge in seconds. (Also: don't rebuild what the profile already has — grokking was covered.)
- **Even single-token conditionals learn slowly at tiny scale.** A verb→object dependency sat at chance. Independent/positional structure learns fast; save conditional structure for larger models.
- **Seed variance is real** (13 %–100 % grammatical across seeds). Don't ship a random seed. Lock a verified-good seed; determinism makes it reproducible for all users.
- **Greedy decoding collapses to one output; temperature is required for diversity** — but temperature exposes probability leaked across classes, so the per-slot distributions must be *sharp* (train enough). Sweep temperature and pick a default that's both grammatical and diverse (~0.6–0.7 here).
- **Confidence-threshold parallel decoding needs content with low per-token entropy** to show speedups. On a within-slot-random toy language, confidences are inherently low — tune the threshold range to where the tradeoff is visible and *explain the caveat* instead of faking a big number.

## Static-site shipping (unchanged, still true)

- Single self-contained `index.html`; embed data/JS inline (never `fetch()` in a static app).
- `vercel.json` = `{"cleanUrls": true}` only. No catch-all rewrites.
- Validate every inlined `<script>` block with `new Function(src)` in the build script before committing — dead/broken JS fails silently otherwise.
- Keep modular source + a `build.sh` that concatenates and validates; it makes the repo maintainable while still shipping one file.
