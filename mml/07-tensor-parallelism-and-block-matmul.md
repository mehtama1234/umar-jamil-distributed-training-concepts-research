# Tensor Parallelism & Block Matrix Multiplication

> How can two calculators split a giant two-step table multiplication so they only need to combine their totals once at the end instead of after every step?

## The Core Answer

Split the first table by columns so each worker builds half of the middle result independently, then split the second table by rows so each worker finishes a partial total. They only wait to sum those partial totals once after the second step. If the link between workers is slow, that single wait per layer still stalls the whole run.

## Five Steps Down to the Root Limit (Waiting Or Movement)
1. **What changed:** Pairs a column-parallel first linear layer (Shard(0) on weights) with a row-parallel second linear layer (Shard(1) on weights), and keeps norms and residuals sequence-sharded (Shard(1)) via AllGather and ReduceScatter.
2. **Why it helps:** Column-parallel outputs already align with the row-parallel input dimension, so intermediate non-linearities (SiLU, attention heads) run locally with zero cross-GPU communication until the final Partial sum.
3. **Why that matters:** Minimizes synchronous cross-GPU data movement per transformer block to one AllGather and one ReduceScatter (one AllReduce equivalent) while also eliminating duplicated norm/residual activations.
4. **Concrete picture:** Two accountants each price half the items on a shopping list (columns) and multiply by their half of the tax rates (rows), only calling each other once at the end to add their two subtotals.
5. **What would disprove it:** If you place Tensor Parallelism across slow inter-node InfiniBand links instead of intra-node NVLink, step latency will spike because every single layer waits on synchronous AllGather and ReduceScatter collectives.

## Where This Applies — and Where It Stops
- **Familiar situation:** Two graders splitting a 100-question exam by grading questions 1-50 and 51-100 separately, computing their sub-scores locally, and adding their two subtotals once at the end.
- **Where this stops matching:** Graders do not have a sequence-parallel AllGather before grading or a backward pass that flips AllGather and ReduceScatter roles.
- **Boundary / counterexample:** Tensor Parallelism requires TP degree to divide num_heads (or num_kv_heads) and intermediate_size, and breaks down across slow inter-node networks because every layer's critical path waits on synchronous collectives.
- **Transfer check:** A team configures TP=16 across two 8-GPU nodes connected by InfiniBand instead of keeping TP=8 inside one node and using DP=2 across nodes. *What happens to per-layer wait time and why?*
  - *Strong answer:* Per-layer wait time spikes dramatically because TP places synchronous AllGather and ReduceScatter collectives on the critical path of every Attention and MLP block, forcing them over slow inter-node InfiniBand instead of intra-node NVLink.
  - *Common misconception:* Believes splitting weights across 16 GPUs always reduces step time proportionally regardless of interconnect bandwidth.

## Technical Terms & Sources
- **Technical terms:** **Column-Parallel Linear (Shard(0))** (split weights by output columns so each worker computes independent middle slices), **Row-Parallel Linear (Shard(1))** (split weights by input rows so each worker produces a partial total to be summed), **Sequence Parallelism** (keep norm and residual activations split along tokens so no worker duplicates them), **DTensor (Shard / Replicate / Partial)** (PyTorch distributed tensor tracking whether each dimension is split, copied, or awaiting a sum)
- **Source:** `raw-material/torchfeather/minimal_examples/tp_attention.py` (SHA-256: `bfd0fbf243f7a915…`)
- **Scope limits:** tp_attention.py and tp_swiglu.py verify numerical equivalence of DTensor TP+SP against single-rank execution on CPU/gloo; they do not benchmark NVLink vs InfiniBand scaling.

*Draft under human review.*
