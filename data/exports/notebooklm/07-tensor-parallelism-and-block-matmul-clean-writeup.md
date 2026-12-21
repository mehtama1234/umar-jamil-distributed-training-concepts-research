# Tensor Parallelism & Block Matrix Multiplication — Clean Companion Writeup

> **Domain:** `umar-jamil-distributed-training-concepts-research` · **Fundamental Limit:** `waiting_or_movement` · **Status:** `draft_awaiting_meaning_review`

## 1. Plain-Language Takeaway
**Puzzle:** How can two calculators split a giant two-step table multiplication so they only need to combine their totals once at the end instead of after every step?

Split the first table by columns so each worker builds half of the middle result independently, then split the second table by rows so each worker finishes a partial total. They only wait to sum those partial totals once after the second step. If the link between workers is slow, that single wait per layer still stalls the whole run.

## 2. 5-Rung Why-Ladder
1. **What changed:** Pairs a column-parallel first linear layer (Shard(0) on weights) with a row-parallel second linear layer (Shard(1) on weights), and keeps norms and residuals sequence-sharded (Shard(1)) via AllGather and ReduceScatter.
2. **Why it helps:** Column-parallel outputs already align with the row-parallel input dimension, so intermediate non-linearities (SiLU, attention heads) run locally with zero cross-GPU communication until the final Partial sum.
3. **Why that matters:** Minimizes synchronous cross-GPU data movement per transformer block to one AllGather and one ReduceScatter (one AllReduce equivalent) while also eliminating duplicated norm/residual activations.
4. **Simple picture:** Two GPUs each multiply half the columns of the first table and half the rows of the second table locally, then wait just once per block to sum their two partial outputs over fast intra-box wires.
5. **What would disprove it:** If you place Tensor Parallelism across slow inter-node InfiniBand links instead of intra-node NVLink, step latency will spike because every single layer waits on synchronous AllGather and ReduceScatter collectives.

## 3. Analogy & Where It Breaks
- **Familiar example:** Two GPUs split a two-layer block by slicing the first weight table into left/right column halves and the second weight table into top/bottom row halves, so each GPU computes half the middle activation locally and sums only once at the end.
- **Where it breaks:** This simplified two-table view omits sequence-parallel AllGather on layer norms and the backward pass where AllGather and ReduceScatter roles reverse.

## 4. Active-Recall Transfer Check
- **Scenario:** A team configures TP=16 across two 8-GPU nodes connected by InfiniBand instead of keeping TP=8 inside one node and using DP=2 across nodes.
- **Question:** *What happens to per-layer wait time and why?*
- **Strong answer:** Per-layer wait time spikes dramatically because TP places synchronous AllGather and ReduceScatter collectives on the critical path of every Attention and MLP block, forcing them over slow inter-node InfiniBand instead of intra-node NVLink.
- **Common misconception:** Believes splitting weights across 16 GPUs always reduces step time proportionally regardless of interconnect bandwidth.
