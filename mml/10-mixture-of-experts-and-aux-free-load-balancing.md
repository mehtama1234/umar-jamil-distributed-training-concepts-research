# Mixture of Experts & Auxiliary-Loss-Free Load Balancing

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** crowd, specialist, nudge, score, goal

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** How do you stop everyone from crowding the same popular specialist without bribing the scorekeeper in a way that ruins the main goal?

Instead of punishing the router's main goal with an extra balance penalty, you keep a separate nudge for each specialist. The nudge shifts who gets picked when a crowd forms, while the final blend still uses the true score. This keeps everyone busy only when the nudge stays outside the learning gradient.

## 5-Rung Why-Ladder (Fundamental Limit: `incentive_or_proxy_gap`)
1. **What changed:** DeepSeek-V3 and torchfeather's MoE router add a non-differentiable expert_bias buffer only during top-K selection while gathering gating weights from unshifted router scores, updating the bias via torch.sign outside the loss graph.
2. **Why it helps:** Decoupling discrete expert selection from differentiable gating weights prevents balance-correction gradients from fighting the next-token prediction objective while still steering overloaded experts toward equal token counts.
3. **Why that matters:** Resolves the incentive or proxy gap where auxiliary load-balancing losses act as a competing proxy objective that degrades language-modeling perplexity.
4. **Simple picture:** A busy coffee shop adds a small wait-time sign at the door to steer customers to shorter lines, without changing how good each barista's coffee actually tastes.
5. **What would disprove it:** If replacing auxiliary loss with non-differentiable expert_bias caused higher perplexity at equal token balance, or failed to equalize expert token counts across training steps, the mechanism would be disproved.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** A hospital triage desk nudging non-urgent patients toward quieter clinics based on current queue length while doctors still treat patients based on medical need.
- **Where the analogy breaks:** Patients do not share fractional weighted outputs from multiple clinics at once, whereas MoE tokens combine top-K expert outputs using continuous router scores.
- **Boundary / counterexample:** If load_balance_coeff is too large, expert_bias oscillates and destabilizes routing; if activation checkpointing is enabled, tokens_per_expert is double-counted unless divided by 2.
- **Transfer puzzle:** A ride-share app wants drivers spread evenly across neighborhoods without lowering the surge-price accuracy signal. *What happens if the app adds a fake bonus into the driver's earnings formula versus showing a separate dispatch-priority nudge that does not alter final fare math?*
  - *Strong answer:* Explains that mixing the bonus into the fare formula distorts price gradients (proxy gap), while a separate dispatch nudge balances supply without corrupting the core pricing signal, provided the nudge step size is bounded.
  - *Common misconception:* Believes any penalty added to the main objective is harmless as long as its coefficient is small.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **Auxiliary-Loss-Free Load Balancing** (Balancing specialist crowds using an out-of-graph nudge instead of an extra loss penalty.), **TokenChoiceTopKRouter** (The gate that picks top-K specialists using shifted scores but weights them using true scores.), **GroupedExperts (torch._grouped_mm)** (Batched matrix multiplication that runs all local specialists on their sorted token slices.)
- **Source:** `raw-material/torchfeather/torchfeather/model/moe/moe.py` (SHA-256: `93fef83221e2d70f…`)
- **What proof does not establish:** Does not run multi-billion-token pretraining perplexity curves locally; establishes the exact router, bias-update hook, and grouped GEMM implementation anchored to DeepSeek-V3 (arXiv:2412.19437).
