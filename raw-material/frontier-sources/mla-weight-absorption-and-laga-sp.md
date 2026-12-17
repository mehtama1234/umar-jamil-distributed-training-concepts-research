# Multi-Head Latent Attention (MLA), Weight Absorption & Training Memory Trap (Laga)

- **Primary Sources:**
  - DeepSeek-V2 (`arXiv:2405.04434`) — https://arxiv.org/html/2405.04434v5
  - Hardware-Centric Analysis of MLA (`arXiv:2506.02523`) — https://arxiv.org/html/2506.02523v1
  - Laga: Latent All-Gather Attention (`arXiv:2607.17644v1`) — https://arxiv.org/html/2607.17644v1
- **Local Source Code Anchors:**
  - `raw-material/torchfeather/minimal_examples/block_matrix_multiply.py`
  - `raw-material/torchfeather/torchfeather/model/`
- **Cross-Course Connections:**
  - `berkeley-ee290-scalable-ai-concepts-research`: `deepseek-v3-mla-moe-fp8`, `moe-latent-kv-and-sparse-long-context`
  - `stanford-cs336-lm-from-scratch-concepts-research`: `gpu-arithmetic-intensity-and-flash-attention`, `inference-kv-cache-and-speculative-decoding`
  - `mit-65940-efficient-ai-concepts-research`: `llm-outlier-quantization-and-kv-paging`

## Verified Technical Findings
1. **Low-Rank KV Joint Compression (MLA):** Compresses keys and values into a shared low-rank latent vector $c_t^{KV}$ ($d_{kv} \approx 512$ vs $n_h \cdot d_{\text{head}} \approx 16384$ for equivalent GQA), paired with **Decoupled RoPE** so rotary position embeddings do not block algebraic weight absorption.
2. **Inference Weight Absorption (~32x KV Cache Win):** During autoregressive decode, $W_{UK}$ is absorbed into $W_Q$ and $W_{UV}$ into $W_O$, so only the compact latent $c_t^{KV}$ (and decoupled $k_t^R$) is cached.
3. **Training Memory Trap (`arXiv:2607.17644v1`):** Porting absorbed MLA directly to *training* inflates peak activation memory by **20–34%** (9.2 GB at DeepSeek-V3 $n_h=128$, $\text{seq}=16384$, $\text{SP}=8$, up to 19.2 GB under fused kernels) because intermediates live in $n_h \cdot d_{kv}$ per token.
4. **Laga SOTA Training Path:** All-gathers the compact latent $c_t^{KV}$ (cutting collective communication **1.98x** vs explicit Ulysses-on-MLA) and reconstructs per-head K/V locally, matching explicit memory within $\le 0.5\%$.
