# Context Parallelism: Ring Attention, DeepSpeed Ulysses & LiquidCP

- **Primary Sources:**
  - LiquidCP (`arXiv:2611.04401v1`) — https://arxiv.org/html/2611.04401v1
  - Long-Context Attention Benchmark (`arXiv:2510.17896v1`) — https://arxiv.org/html/2510.17896v1
- **Local Source Code Anchors:**
  - `raw-material/torchfeather/minimal_examples/ring_attention.py`
  - `raw-material/torchfeather/minimal_examples/ring_attention_intro.ipynb`
- **Cross-Course Connections:**
  - `stanford-cs336-lm-from-scratch-concepts-research`: `gpu-arithmetic-intensity-and-flash-attention`
  - `mit-65940-efficient-ai-concepts-research`: `long-context-attention-sinks-and-lserve`
  - `stanford-cs149-parallel-computing-concepts-research`: `communication-to-computation-surface-volume`

## Verified Technical Findings
1. **Ring Attention (KV Exchange):** Shards the sequence across $P$ GPUs along the token dimension; each GPU keeps its local $Q$ shard and rotates $K,V$ blocks around a ring, overlapping FlashAttention block compute with point-to-point send/recv and combining partial softmax stats via online log-sum-exp rescaling.
2. **Ulysses vs. Ring Tradeoff:** DeepSpeed Ulysses all-to-alls $Q,K,V$ from sequence-sharded to head-sharded (requiring $P \le n_{kv}$ heads), whereas Ring Attention scales past $n_{kv}$ heads at the cost of $P-1$ ring hops.
3. **LiquidCP SOTA (`arXiv:2611.04401v1`):** Decouples fine-grained attention region tasks from ring/DCP collectives (`MegaRing` for prefill/training, `MegaDCP` with critical-wave KV splitting for decode), avoiding load imbalance from causal masking and variable-length batches.
