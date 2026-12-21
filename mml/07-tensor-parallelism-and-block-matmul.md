# Tensor Parallelism & Block Matrix Multiplication

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** split, columns, rows, sum, step, wait

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** How can two calculators split a giant two-step table multiplication so they only need to combine their totals once at the end instead of after every step?

Split the first table by columns so each worker builds half of the middle result independently, then split the second table by rows so each worker finishes a partial total. They only wait to sum those partial totals once after the second step. If the link between workers is slow, that single wait per layer still stalls the whole run.

## 5-Rung Why-Ladder (Fundamental Limit: `waiting_or_movement`)
1. **What changed:** Pairs a column-parallel first linear layer (Shard(0) on weights) with a row-parallel second linear layer (Shard(1) on weights), and keeps norms and residuals sequence-sharded (Shard(1)) via AllGather and ReduceScatter.
2. **Why it helps:** Column-parallel outputs already align with the row-parallel input dimension, so intermediate non-linearities (SiLU, attention heads) run locally with zero cross-GPU communication until the final Partial sum.
3. **Why that matters:** Minimizes synchronous cross-GPU data movement per transformer block to one AllGather and one ReduceScatter (one AllReduce equivalent) while also eliminating duplicated norm/residual activations.
4. **Simple picture:** Two GPUs each multiply half the columns of the first table and half the rows of the second table locally, then wait just once per block to sum their two partial outputs over fast intra-box wires.
5. **What would disprove it:** If you place Tensor Parallelism across slow inter-node InfiniBand links instead of intra-node NVLink, step latency will spike because every single layer waits on synchronous AllGather and ReduceScatter collectives.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** Two GPUs split a two-layer block by slicing the first weight table into left/right column halves and the second weight table into top/bottom row halves, so each GPU computes half the middle activation locally and sums only once at the end.
- **Where the analogy breaks:** This simplified two-table view omits sequence-parallel AllGather on layer norms and the backward pass where AllGather and ReduceScatter roles reverse.
- **Boundary / counterexample:** Tensor Parallelism requires TP degree to divide num_heads (or num_kv_heads) and intermediate_size, and breaks down across slow inter-node networks because every layer's critical path waits on synchronous collectives.
- **Transfer puzzle:** A team configures TP=16 across two 8-GPU nodes connected by InfiniBand instead of keeping TP=8 inside one node and using DP=2 across nodes. *What happens to per-layer wait time and why?*
  - *Strong answer:* Per-layer wait time spikes dramatically because TP places synchronous AllGather and ReduceScatter collectives on the critical path of every Attention and MLP block, forcing them over slow inter-node InfiniBand instead of intra-node NVLink.
  - *Common misconception:* Believes splitting weights across 16 GPUs always reduces step time proportionally regardless of interconnect bandwidth.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **Column-Parallel Linear (Shard(0))** (split weights by output columns so each worker computes independent middle slices), **Row-Parallel Linear (Shard(1))** (split weights by input rows so each worker produces a partial total to be summed), **Sequence Parallelism** (keep norm and residual activations split along tokens so no worker duplicates them), **DTensor (Shard / Replicate / Partial)** (PyTorch distributed tensor tracking whether each dimension is split, copied, or awaiting a sum)
- **Source:** `raw-material/torchfeather/minimal_examples/tp_attention.py` (SHA-256: `bfd0fbf243f7a915…`)
- **What proof does not establish:** tp_attention.py and tp_swiglu.py verify numerical equivalence of DTensor TP+SP against single-rank execution on CPU/gloo; they do not benchmark NVLink vs InfiniBand scaling.
