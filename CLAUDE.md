# Daily Web Apps — build memory

Learnings accumulated across daily builds. Read before starting a new one.

## What this repo is
A monorepo of daily, self-contained, zero-dependency interactive ML/AI "labs" (one folder per build, `daily-webapp-YYYY-MM-DD-<name>`). Each is also published as its own standalone public GitHub repo + Vercel deployment. House style: dark, mono-accented, canvas visualisations, and — crucially — **a real model that trains live in the browser** on a hand-written autodiff engine. No frameworks, no WebGL, no network calls.

## Do NOT duplicate
The portfolio at github.com/middesurya already covers (non-exhaustive): grokking, energy-based transformers, flow matching / MeanFlow, Muon optimizer, BitNet / ternary quant, circuit tracing, latent/continuous-CoT reasoning, diffusion LMs, Mamba/SSM, KANs, Gaussian splatting, photonic NNs, world models/JEPA, test-time training, hyperbolic / tropical / sheaf / geometric-algebra nets, thermodynamic & memristive computing, assembly theory, protein LMs, alignment/reward-hacking, mechanistic interpretability, **and (2026-07-17) Continuous Thought Machines**. Check the profile first; pick a genuinely novel, narrow, trending niche.

## Static-shipping rules (hard-won)
1. **Never `fetch()` data** in a static app — generate it inline in JS.
2. `<script src="./local.js">` is fine (not a fetch); multi-file static works on Vercel.
3. `vercel.json` = `{ "cleanUrls": true }` (+ optional safe headers). **No catch-all rewrites.**
4. Validate JS before commit: `node -e "new Function(require('fs').readFileSync('file.js','utf8'))"`.
5. Remove dead code — a syntax error in an unused branch silently breaks everything.
6. Every vercel command: `vercel --yes --prod --token "$VERCEL_TOKEN"`.
7. HTTPS git remotes (SSH keys collide across multiple GitHub accounts).

## Building a "train in the browser" lab
- Share ONE core `.js` (autodiff + model + tasks) between the browser and a Node `test.js`. Ship the tests.
- **Gradient-check every op** against finite differences (target rel-err < 2e-3). Also grad-check the full model end-to-end.
- **Verify the verifier**: a finite-difference check that rebuilds fresh params so perturbations never reach the evaluated graph will "fail" a correct engine. Reuse the same param nodes; only re-run the forward.
- **Tape-based autodiff pitfall**: backward closures that index into an array you later mutate (rolling history buffers, ring buffers) read the wrong tensors at backward time. Snapshot node *references* at forward time.
- **Pick tasks that train fast AND reliably.** Parity is the classic GD-hard trap — it won't converge at in-browser scale; prefer majority/counting, reachability, sorting-checks. Balance labels 50/50.
- **Pick tasks whose visualisation is compelling even at partial convergence**, and always show live held-out accuracy so the demo stays honest.
- Run the training loop in `requestAnimationFrame` chunks (a few steps/frame); throttle expensive held-out eval.
- **Smoke-test in a real headless browser before shipping** (Playwright + `/opt/pw-browsers/chromium-*/chrome-linux/chrome`, `PLAYWRIGHT_BROWSERS_PATH=/opt/pw-browsers`): train, switch tabs, drive interactions, assert 0 console errors, screenshot.

## Ship checklist
`index.html` · `<core>.js` · `test.js` · `vercel.json` · `README.md` · `BUILD_REPORT.md` · `LICENSE` (MIT) · `package.json`. Commit → create standalone public repo → add topics (`daily-webapp`, `ai-built`, `claude-code`, plus topic tags) → Vercel prod deploy.
