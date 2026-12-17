# Deep Survey 10: Mixture of Experts & Auxiliary-Loss-Free Load Balancing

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

## 1. The Incentive / Proxy Gap in Classical MoE Routing

Mixture of Experts (MoE) decouples total parameter capacity from per-token FLOPs by routing each token to only `top_k` of `num_experts` routed experts (plus `num_shared_experts` always-active experts in DeepSeekMoE).

However, unconstrained top-$K$ routing suffers from **routing collapse**: a few experts receive almost all tokens while others starve. Classical MoE adds a differentiable **auxiliary load-balancing loss** $\mathcal{L}_{\text{aux}} = \alpha \cdot \text{balance\_penalty}$ to the training objective. This creates an **incentive / proxy gap**:
- The auxiliary loss injects gradients directly into the router gate `self.gate(x)` that **compete with the language-modeling cross-entropy gradient**.
- Tuning $\alpha$ too low fails to prevent expert collapse; tuning $\alpha$ too high forces tokens into suboptimal experts and degrades perplexity.

---

## 2. SOTA: DeepSeek-V3 Auxiliary-Loss-Free Load Balancing

As documented in `raw-material/frontier-sources/moe-deepseek-v3-aux-free-and-ep.md` (DeepSeek-V3 `arXiv:2412.19437` and `arXiv:2408.15664`) and implemented in `raw-material/torchfeather/torchfeather/model/moe/moe.py` + `optimizer.py`, auxiliary-loss-free load balancing **separates selection from weighting** and moves load control **outside the gradient graph**:

1. **Fine-Grained + Shared Experts (`MoE` in `moe.py`):**
   - `GroupedExperts` stores `w1`, `w2`, `w3` of shape `(num_experts, hidden_dim, dim)` / `(num_experts, dim, hidden_dim)` and executes batched SwiGLU via `torch._grouped_mm(..., offs=offsets)` in `bfloat16`.
   - `shared_experts` is an always-active `FeedForward` module (`hidden_dim * num_shared_experts`) executed before scoring routed outputs so shared compute can overlap with token-combine communication.
2. **Bias-Shifted Selection, Unbiased Gating Weights (`TokenChoiceTopKRouter.forward`):**
   - Router logits are computed in `float32` autocast and passed through `sigmoid` or `softmax` to produce `scores`.
   - When `expert_bias` is present:
     - Top-$K$ selection uses `torch.topk(scores + expert_bias, k=self.top_k, dim=1)`.
     - Gating weights `top_scores` are gathered from the **original unshifted `scores`** (`scores.gather(dim=1, index=selected_experts_indices)`), optionally normalized (`route_norm`) and scaled (`route_scale`).
   - Because `expert_bias` is a non-differentiable persistent buffer (`requires_grad=False`), it **never** pollutes the router's gradient descent.
3. **Out-of-Graph Bias Update (`_update_expert_bias` in `optimizer.py`):**
   - Registered as an `optimizers.register_step_pre_hook` so it runs once per optimizer step (compatible with gradient accumulation).
   - Accumulates `tokens_per_expert` across the `loss` mesh (`dp_cp_mesh`) via `all_reduce(SUM)` (halving counts when `CheckpointImpl.NO_REENTRANT` recomputation double-counts forward+backward).
   - Updates `expert_bias` using `load_balance_coeff * torch.sign(tokens_per_expert.mean() - tokens_per_expert)` (centered by subtracting its mean) and resets `tokens_per_expert.zero_()`.
   - Overloaded experts (`tokens > mean`) get a negative bias step; underloaded experts (`tokens < mean`) get a positive bias step.

---

## 3. 3-Lens Triangulation

- **Academia:** Auxiliary balance penalties are a classic proxy-objective conflict (Goodhart's law on differentiable surrogates); decoupling discrete assignment via a dual/Lagrange-like bias from differentiable gating weights preserves the primary loss gradient.
- **Industrial Lab:** DeepSeek-V3 (`arXiv:2412.19437`) demonstrated that auxiliary-loss-free balancing achieves tighter expert load balance without the perplexity penalty of auxiliary losses, paired with sigmoid affinity scoring and `score_before_experts` / grouped GEMMs.
- **Industry Production:** In production MoE training, `torch.sign` bias updates must be synchronized across the global `loss` mesh (`dp_replicate * dp_shard * cp`) and guarded against activation-checkpointing double counting (`tokens_per_expert // 2`), otherwise bias oscillations or rank divergence occur.
