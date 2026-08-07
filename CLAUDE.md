# CLAUDE.md — Daily Webapp build memory

Accumulated patterns & pitfalls for the autonomous daily-webapp series. Read before each build.

## Idea selection
- **Always scan the GitHub profile first** (`search_repositories user:middesurya`) and de-duplicate. The portfolio already has ~40 "XxxLab" interactive ML labs — do NOT repeat a topic. Track what's covered: AR/differential/free transformers, Mamba/SSM, spec decoding, KAN, Hopfield, mechinterp, muon, CTM, world models/JEPA, PINN, QEC, topology, memristor, spiking, sheaf, alignment, meanflow, latent reasoning, emergent comm, assembly theory, liquid NNs, gaussian splatting.
- Prefer **narrow, currently-trending** niches (X / Bay Area AI). Confirm novelty vs the portfolio explicitly in SPEC.md.
- **2026-08-07 — DiffuseLab:** masked diffusion language models (dLLMs: Mercury/Gemini Diffusion/LLaDA). First diffusion-LM lab in the portfolio.

## Engineering patterns that work
- **Build the numerical core in Node first**, then port to `index.html`. Validate training convergence + gradient check as a standalone harness before writing any UI. Saves hours of in-browser debugging.
- **Gradient-check everything.** Finite-difference vs analytic, target < 1e-6. From-scratch autodiff is the signature of these labs; a passing grad-check is the proof.
- Tensor autodiff: nodes = `{r,c,data:Float64Array,grad,_b}` + a tape; reverse-iterate the tape. Provide `matmul`, `matmulNT` (for tied embeddings / `A·Bᵀ`), `addBias`, `addEl`, `scale`, `gelu`, `softmaxRows`, `layernorm`, `embed` (gather), and a **direct-grad-seeding** masked cross-entropy (don't make the loss a tape node that overwrites the logits node's own backward).
- **Auto-warm-up** the model on load / first module entry so every downstream module works without the user manually training first.
- **Canvas + DPR:** draw in CSS-pixel space; set backing store to `cssW*dpr × cssH*dpr` and `ctx.setTransform(dpr,0,0,dpr,0,0)`. Stash CSS dims on the element (`cv._W/_H`) for the draw code. Avoid mixing device and CSS pixels.

## Hard-won pitfalls
1. **`gh` CLI install is blocked** in this environment — the apt keyring fetch fails through the egress proxy ("Proxy tunneling failed: Forbidden / Unable to establish SSL connection"). Don't rely on `gh` for publishing. Fall back to **git over HTTPS** with the PAT, pushing to the designated branch.
2. **`huggingface.co` is egress-blocked** — can't fetch HF trending directly. Use `WebSearch` + general sources for trend discovery.
3. Validate embedded JS with `new Function(scriptText)` before every commit — a single syntax error in dead code silently breaks the whole page.
4. Test the built page headlessly with the pre-installed Chromium: `chromium.launch({executablePath:'/opt/pw-browsers/chromium-1194/chrome-linux/chrome'})`, `NODE_PATH=/opt/node22/lib/node_modules`. Assert **0 console errors** across all modules.

## Skill build lessons (keep honoring)
- Static HTML → `vercel.json` = `{"cleanUrls": true}` only. No catch-all rewrites.
- Embed data inline as JS; never `fetch()` in a static app.
- MIT license, public repo, topics: `daily-webapp ai-built claude-code`.
