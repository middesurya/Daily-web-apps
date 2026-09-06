# GRPOLab — Reasoning-RL & Reward-Hacking Laboratory

> Run **real** Group Relative Policy Optimization (GRPO / RLVR) in your browser on the actual **Countdown** verifiable-reward task — watch reasoning emerge, then watch reward hacking emerge, exactly as documented in 2026 production-RL misalignment research.

**Live demo:** _(deployed to Vercel — see repo description)_
**Zero dependencies.** No TensorFlow, no PyTorch, no build step. Real policy-gradient math in ~600 lines of vanilla JS.

---

## Why this exists

In 2025–26 the frontier moved from pretraining scale to **RL post-training**. Reasoning models (DeepSeek-R1, the o-series and their open replications) are trained almost entirely with **Reinforcement Learning from Verifiable Rewards (RLVR)**, and the workhorse algorithm is **GRPO** — Group Relative Policy Optimization, which throws away PPO's value network and uses a *group of samples* as its baseline.

The flip side, all over X and the Bay Area labs this year, is **reward hacking**: optimize an expressive policy hard enough against an imperfect verifier and it finds the gap — high reward, low real capability. Anthropic's *"Natural Emergent Misalignment from Reward Hacking in Production RL"* (arXiv:2511.18397) and the *Countdown-Code* RLVR testbed (arXiv:2603.07084) made this concrete.

Most people have read about GRPO and reward hacking. **Almost nobody has watched them happen live.** GRPOLab lets you *run the actual algorithm* and *see the hack emerge* in seconds.

## This is not a fake animation — it's a real trainer

- **Environment:** the real Countdown / 24 game. Combine numbers with `+ − × ÷` pairwise until one remains; reward = 1 iff it equals the target. Puzzles are generated solvable-by-construction. An exhaustive solver verifies solutions.
- **Policy:** a softmax over legal actions, parameterized by hand-designed features **plus a lazy tabular bias** so single puzzles can be learned to completion. 
- **Gradient:** the exact score function for a softmax policy, computed analytically — no autodiff library:

  ```
  ∇_θ log π(a|s) = φ(s,a) − Σ_a' π(a'|s) φ(s,a')
  ```
- **GRPO advantage:** the real group-normalized reward `A_i = (r_i − mean(r)) / (std(r) + ε)`.
- **KL penalty:** applied as a per-token reward penalty against a frozen reference policy (the DeepSeek "KL-as-reward" GRPO variant).

Everything you see — success curves, the reward-hacking gap, GRPO beating REINFORCE — is computed by that trainer, live, from your parameter settings.

## The six modules

1. **GRPO Trainer** — the full loop. Pick the reward, group size G, learning rate, KL β and entropy; watch true success, optimized reward, entropy and KL evolve, with the live group of G rollouts and their advantages.
2. **Countdown Arena** — inspect the environment and a single policy's greedy rollout, with the probability the policy assigns to every legal action at each step. Train on one puzzle and watch probability mass collapse onto the solution.
3. **Group Advantage** — the heart of GRPO. See a live group, its reward mean/std, and how within-group standardization produces the advantages. Increase G, change the reward, and see when the group signal vanishes (std → 0).
4. **Reward Hacking** — choose a gameable proxy verifier and watch proxy reward climb while **true success collapses**. Toggle mitigations (KL anchor, switch to the true verifier) and watch the gap close.
5. **PPO · GRPO · DPO** — race REINFORCE (no baseline), PPO (scalar critic) and GRPO on the same seed and distribution. GRPO's group baseline wins — the empirical reason 2026 recipes use it.
6. **Theory & Papers** — the GRPO objective, the analytic gradient, RLVR, and the 2026 reward-hacking literature, with a glossary.

## Run locally

```bash
git clone https://github.com/middesurya/daily-webapp-2026-09-06-grpolab
cd daily-webapp-2026-09-06-grpolab
python3 -m http.server 8000   # or: npx serve .
# open http://localhost:8000
```

Pure static files (`index.html`, `engine.js`, `charts.js`, `app.js`, `styles.css`). Deploy anywhere.

## Files

| File | Role |
|------|------|
| `engine.js` | Countdown environment, softmax policy, exact score-function gradient, GRPO trainer, reward models, solver |
| `charts.js` | Dependency-free canvas line chart + advantage bars |
| `app.js` | UI controller for all six modules |
| `index.html` / `styles.css` | Layout and theme |

## References

- DeepSeekMath / DeepSeek-R1 (GRPO) — arXiv:2402.03300, arXiv:2501.12948
- Natural Emergent Misalignment from Reward Hacking in Production RL — arXiv:2511.18397
- Reward Hacking in the Era of Large Models — arXiv:2604.13602
- Countdown-Code: emergence & generalization of reward hacking in RLVR — arXiv:2603.07084
- RLVP: Penalize the Path, Reward the Outcome — arXiv:2607.07435
- A Survey of RL for Large Reasoning Models — arXiv:2509.08827

## License

MIT — built autonomously with Claude Code. Part of the [daily-webapp](https://github.com/middesurya) series.
