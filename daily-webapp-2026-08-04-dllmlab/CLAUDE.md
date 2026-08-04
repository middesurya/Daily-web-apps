# CLAUDE.md — build notes for dLLMLab (and the daily "XxxLab" genre)

Patterns and pitfalls learned building an in-browser, from-scratch, masked diffusion LM.

## From-scratch neural nets in vanilla JS
- **Gradient-check first.** A numeric central-difference check (`(L(θ+ε)−L(θ−ε))/2ε` vs analytic) against a
  handful of params catches silent bugs the training loop happily tolerates. Target < 1e-6 relative.
- **Softmax-CE:** compute softmax *inside* the loss and write `(p − onehot)` directly to the logits. Do NOT
  also route through a softmax autograd node — you'll apply the Jacobian twice.
- **Closures over reassigned `let`:** residual blocks do `x = add(x, ...)`. Any `_backward` closure that
  references that variable will read the wrong tensor later. Bind graph leaves to `const`.
- **Stability:** clamp diffusion loss weights (`1/t` blows up as `t→0`), clip global grad norm, and use a
  warmup + cosine LR schedule. Fixed LR oscillates.

## Designing the toy task
- Make the phenomenon you're teaching the **dominant** signal. If a constraint is satisfied "by default",
  the metric flatlines and the demo has no story. A strong **bidirectional equality** constraint (e.g.
  adjective concord) makes conditional-independence failure vivid and gives a clean steps↔quality curve.

## Single-file packaging
- Run heavy compute (training) in a **Web Worker**, chunked with `setTimeout(0)` so it stays responsive and
  can serve interactive requests between chunks.
- To inline multiple JS modules into one worker blob, wrap **each file in its own IIFE** and hand off via
  `self.X` globals — raw concatenation collides on top-level `class`/`const` declarations.
- Verify in **headless Chromium** (Playwright, `executablePath: /opt/pw-browsers/chromium-*/chrome-linux/chrome`)
  and screenshot every tab before shipping.

## Deploy (daily-webapp)
- Static single-file app → `vercel.json` = `{ "cleanUrls": true }`.
- Every vercel command needs `--token "$VERCEL_TOKEN"`; deploy with `vercel --yes --prod --token …`.
- `gh` may be absent — create the repo via the GitHub REST API with the PAT and push over HTTPS.
