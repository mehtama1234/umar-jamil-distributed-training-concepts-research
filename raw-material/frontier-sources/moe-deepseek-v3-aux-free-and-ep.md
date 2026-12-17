# Mixture of Experts (MoE), Auxiliary-Loss-Free Balancing & Expert Parallelism

- **Primary Sources:**
  - DeepSeek-V3 Technical Report (`arXiv:2412.19437`) — referenced in https://www.alphaxiv.org/abs/2606.10493
  - DeepSeek-V2 (`arXiv:2405.04434`) — https://arxiv.org/html/2405.04434v5
- **Local Source Code Anchors:**
  - `raw-material/torchfeather/torchfeather/model/`
  - `raw-material/torchfeather/torchfeather/distributed/`
- **Cross-Course Connections:**
  - `berkeley-ee290-scalable-ai-concepts-research`: `deepseek-v3-mla-moe-fp8`, `sonicmoe-io-tile-roofline`
  - `stanford-cs336-lm-from-scratch-concepts-research`: `attention-alternatives-and-moe-routing`
  - `mit-65840-distributed-systems-concepts-research`: `sharding-and-hot-key-skew`

## Verified Technical Findings
1. **Fine-Grained + Shared Experts (DeepSeekMoE):** Splitting FFN into many small routed experts plus always-active shared experts improves specialization while keeping active FLOPs per token constant.
2. **Auxiliary-Loss-Free Load Balancing (DeepSeek-V3):** Traditional auxiliary balance losses distort routing gradients away from language-modeling loss. DeepSeek-V3 adds a dynamic per-expert bias term $b_i$ used *only* in top-$K$ routing selection (not in gating weights), updated based on expert load without polluting gradient descent.
3. **Expert Parallelism (EP) & Expert Tensor Parallelism (ETP):** Shards experts across GPUs; requires an **All-to-All** token dispatch before expert FFN and an **All-to-All** combine afterward. Hot experts create straggler tail latency unless balanced across ranks.
