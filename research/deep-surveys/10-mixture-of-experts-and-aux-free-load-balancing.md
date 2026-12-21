# Deep Survey 10: Routing Tokens to Specialists Without Hurting Learning (MoE and Aux-Free Balancing)

- **Slug:** `10-mixture-of-experts-and-aux-free-load-balancing`
- **Primary Local Sources:**
  - `raw-material/torchfeather/torchfeather/model/moe/moe.py`
  - `raw-material/torchfeather/torchfeather/components/optimizer.py`
  - `raw-material/frontier-sources/moe-deepseek-v3-aux-free-and-ep.md`
- **Fundamental Limit:** `incentive_or_proxy_gap`
- **Cross-Course & Lesson Connections:**
  - `stanford-cs336-lm-from-scratch-concepts-research`: `attention-alternatives-and-moe-routing`
  - `berkeley-ee290-scalable-ai-concepts-research`: `deepseek-v3-mla-moe-fp8`, `sonicmoe-io-tile-roofline`

---

## 1. Plain-Language Problem & First-Principles Cause-and-Effect

A **Mixture of Experts (MoE)** layer holds many small feed-forward sub-networks called **experts** (for example, `num_experts` routed experts plus always-active `shared_experts`). Instead of running every weight on every word-piece (token), a small **router** scores the experts for each token and sends that token to only the top `top_k` experts. This keeps math operations per token small even when total stored weights are huge.

If you train the router with no load rules, it falls into **routing collapse**: a few experts receive almost every token while other experts receive `0` tokens and stop learning. In our lab simulation without balancing, the busiest expert receives **$4.0\times$ the average token count**, while the least-used expert receives **$0.0$ tokens**.

Classical MoE systems fix this by adding a penalty term ($\mathcal{L}_{\text{aux}} = \alpha \cdot \text{balance\_penalty}$) directly to the training loss. That creates an **`incentive_or_proxy_gap`**:
- The penalty pushes gradient updates into the router weights `self.gate(x)` that **fight against** the main text-prediction goal.
- If $\alpha$ is too small, experts still collapse. If $\alpha$ is too large, the router sends tokens to worse experts just to satisfy the balance penalty, raising text-prediction error.

**Auxiliary-Loss-Free Load Balancing (DeepSeek-V3)** eliminates this conflict by **separating which experts are picked from how much their answers are weighted**, and moving load control **outside gradient descent**:
1. The router computes clean affinity `scores` for each expert.
2. **Pick using bias, weight without bias:** To pick the `top_k` experts, the router adds a small per-expert offset (`expert_bias`) to the scores (`scores + expert_bias`). However, once the experts are chosen, the actual combining weights (`top_scores`) are read from the **original unshifted `scores`**.
3. **Update bias outside the math graph:** Because `expert_bias` has `requires_grad=False`, gradient descent never touches it. After each optimizer step, a separate rule checks how many tokens each expert received across the entire cluster: overloaded experts (`tokens > mean`) have their bias nudged down, and underloaded experts (`tokens < mean`) have their bias nudged up.

In our lab simulation, this cuts the max-to-mean load ratio from `4.0` down to **`1.688`**, raises the minimum tokens per expert from `0.0` to **`19.0`**, and leaves the router's gating weights completely uncorrupted.

---

## 2. Verified Local Implementation Details (`torchfeather` & Frontier Sources)

In `raw-material/torchfeather/torchfeather/model/moe/moe.py`, `optimizer.py`, and `raw-material/frontier-sources/moe-deepseek-v3-aux-free-and-ep.md` (DeepSeek-V3 `arXiv:2412.19437` and `arXiv:2408.15664`):

1. **Shared + Grouped Routed Experts (`MoE` and `GroupedExperts` in `moe.py`):**
   - `GroupedExperts` packs all expert weights `w1`, `w2`, `w3` into 3D tensors of shape `(num_experts, hidden_dim, dim)` and `(num_experts, dim, hidden_dim)`, executing all active experts in one batched kernel (`torch._grouped_mm(..., offs=offsets)` in `bfloat16`).
   - `shared_experts` is an always-active `FeedForward` block (`hidden_dim * num_shared_experts`) that runs before combining routed outputs, so its math can overlap with network transfers.
2. **Biased Selection, Unbiased Weights (`TokenChoiceTopKRouter.forward` in `moe.py`):**
   - Computes router logits in 32-bit `float32` and applies `sigmoid` or `softmax` to get `scores`.
   - When `expert_bias` is enabled:
     - Selects `top_k` indices using `torch.topk(scores + expert_bias, k=self.top_k, dim=1)`.
     - Gathers `top_scores` from the **unshifted `scores`** (`scores.gather(dim=1, index=selected_experts_indices)`), then optionally normalizes (`route_norm`) and scales (`route_scale`).
3. **Out-of-Graph Bias Update (`_update_expert_bias` in `optimizer.py`):**
   - Registered via `optimizers.register_step_pre_hook` so it runs once per optimizer step (working cleanly with multi-microbatch gradient accumulation).
   - Sums `tokens_per_expert` across the `loss` mesh (`dp_cp_mesh`) via `all_reduce(SUM)`—dividing by 2 if non-reentrant activation checkpointing ran forward twice.
   - Updates `expert_bias` by `load_balance_coeff * torch.sign(tokens_per_expert.mean() - tokens_per_expert)` (centered by subtracting its mean) and resets `tokens_per_expert.zero_()`.

---

## 3. Three-Lens Reality Check & Gap Diagnosis

| Lens | Verified Finding |
| :--- | :--- |
| **Academia** | Adding a differentiable balance penalty creates a competing proxy objective (Goodhart's law). Moving load balance to an out-of-graph dual bias variable separates capacity assignment from differentiable gating weights. |
| **Industrial Research Labs** | DeepSeek-V3 (`arXiv:2412.19437`) showed that auxiliary-loss-free balancing achieves tighter expert load balance with lower text-prediction error than auxiliary-loss MoE, paired with sigmoid scoring and grouped matrix multiplies. |
| **Industry Production** | The `torch.sign` bias update must sum `tokens_per_expert` across the global `loss` mesh (`dp_replicate * dp_shard * cp`) and halve counts when activation checkpointing re-runs forward; otherwise local biases oscillate or diverge across GPUs. |
| **Gap Diagnosis** | Classical MoE treats routing as a single differentiable gate that must serve two masters (accuracy and load balance). Decoupling discrete expert selection (`scores + expert_bias`) from continuous weighting (`scores`) removes the conflict completely. |

---

## 4. Falsifiable Disproof Test

Compare an unbalanced MoE router (`expert_bias` disabled) against an auxiliary-loss-free router (`expert_bias` updated via `sign(mean - count)`) on skewed token preferences, checking both max-to-mean load ratio, minimum tokens per expert, and whether `top_scores` equals the unshifted `scores` at the chosen indices. If auxiliary-loss-free updates fail to eliminate `0`-token dead experts or alter the unshifted gating weights, the mechanism is falsified.
