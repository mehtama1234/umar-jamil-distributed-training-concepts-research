# Deep Survey 10: Routing Words to Specialists Without Hurting Learning

**Why does adding a load-balance penalty to the training error hurt language accuracy—and how does moving the balance nudge outside gradient updates fix both skew and accuracy?**

To keep math work small while storing huge total knowledge, a sparse specialist layer replaces one giant table with many smaller specialist tables and a small **router** that sends each word-piece to only its top few specialists. Without load rules, early random leads cause **routing collapse**: popular specialists receive **`4.0x`** the average word load while others receive **`0.0`** words and stop learning.

Adding a balance penalty directly to the training error creates an **`incentive_or_proxy_gap`**: the penalty pushes router weights away from the best specialist whenever that specialist is busy, hurting next-word prediction. Separating *which* specialists are picked from *how much* their answers are weighted—and moving the balance nudge completely outside error-nudging math—cuts max-to-mean skew from **`4.0x`** down to **`1.688x`** (`19.0` minimum words, zero dead specialists) while leaving gating weights completely uncorrupted.

## How DeepSeek-V3 Auxiliary-Loss-Free Load Balancing Works in `moe.py` and `optimizer.py`

In `raw-material/torchfeather/torchfeather/model/moe/moe.py`, `optimizer.py`, and `raw-material/frontier-sources/moe-deepseek-v3-aux-free-and-ep.md` (DeepSeek-V3 `arXiv:2412.19437` and `arXiv:2408.15664`):
1. **Shared + Grouped Routed Experts (`MoE` and `GroupedExperts` in `moe.py`):**
   - `GroupedExperts` packs all expert weights `w1`, `w2`, `w3` into 3D tensors and runs all active specialists in one batched kernel (`torch._grouped_mm(..., offs=offsets)` in `bfloat16`).
   - `shared_experts` is an always-active `FeedForward` block (`hidden_dim * num_shared_experts`) whose math can overlap with network transfers.
2. **Biased Selection, Unbiased Weights (`TokenChoiceTopKRouter.forward` in `moe.py`):**
   - Computes router logits in 32-bit `float32` and applies `sigmoid` or `softmax` to get `scores`.
   - Selects `top_k` indices using `torch.topk(scores + expert_bias, k=self.top_k, dim=1)`, then gathers `top_scores` strictly from the **unshifted `scores`** (`scores.gather(dim=1, index=selected_experts_indices)`), preserving unshifted gate weights (`unshifted_gate_weight_preserved = true`).
3. **Out-of-Graph Bias Update (`_update_expert_bias` in `optimizer.py`):**
   - Registered via `optimizers.register_step_pre_hook` (`requires_grad=False`, untouched by gradient descent).
   - Sums `tokens_per_expert` across the `loss` mesh (`dp_cp_mesh`) via `all_reduce(SUM)`—dividing by 2 if non-reentrant activation checkpointing ran forward twice.
   - Updates `expert_bias` by `load_balance_coeff * torch.sign(tokens_per_expert.mean() - tokens_per_expert)` (centered by subtracting its mean) and resets `tokens_per_expert.zero_()`.

## Why Decoupling Selection Bias from Gating Weights Eliminates the Proxy Conflict

| Lens | Verified Finding |
| :--- | :--- |
| **Academia** | Adding a differentiable balance penalty creates a competing proxy objective (Goodhart's law). Moving load balance to an out-of-graph dual bias variable separates capacity assignment from differentiable gating weights. |
| **Industrial Research Labs** | DeepSeek-V3 (`arXiv:2412.19437`) showed that auxiliary-loss-free balancing achieves tighter expert load balance with lower text-prediction error than auxiliary-loss **MoE**, paired with sigmoid scoring and grouped matrix multiplies. |
| **Industry Production** | The `torch.sign` bias update must sum `tokens_per_expert` across the global `loss` mesh (`dp_replicate * dp_shard * cp`) and halve counts when activation checkpointing re-runs forward; otherwise local biases oscillate or diverge across GPUs. |
| **Gap Diagnosis** | Classical MoE treats routing as a single differentiable gate that must serve two masters (accuracy and load balance). Decoupling discrete expert selection (`scores + expert_bias`) from continuous weighting (`scores`) removes the conflict completely. |

## Disproof Test: Out-of-Graph Bias Must Eliminate Dead Experts Without Shifting Gate Weights

Compare an unbalanced MoE router (`expert_bias` disabled) against an auxiliary-loss-free router (`expert_bias` updated via `sign(mean - count)`) on skewed token preferences, checking max-to-mean load ratio (`4.0 -> 1.688`), minimum tokens per expert (`0.0 -> 19.0`), and whether `top_scores` equals the unshifted `scores` at the chosen indices. If auxiliary-loss-free updates fail to eliminate `0`-token dead experts or alter the unshifted gating weights, the mechanism is falsified.

## Verified Local Sources for Specialist Routing and Aux-Free Balancing
- **Slug:** `10-mixture-of-experts-and-aux-free-load-balancing` | **Fundamental Limit:** `incentive_or_proxy_gap`
- `raw-material/torchfeather/torchfeather/model/moe/moe.py`
- `raw-material/torchfeather/torchfeather/components/optimizer.py`
- `raw-material/frontier-sources/moe-deepseek-v3-aux-free-and-ep.md`
- **Cross-Course Links:** `stanford-cs336-lm-from-scratch-concepts-research` (`attention-alternatives-and-moe-routing`), `berkeley-ee290-scalable-ai-concepts-research` (`deepseek-v3-mla-moe-fp8`, `sonicmoe-io-tile-roofline`)
