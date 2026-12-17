# umar-jamil-distributed-training-concepts-research — Tensor Parallelism & Block Matrix Multiplication

# Deep Survey 07: Tensor Parallelism & Block Matrix Multiplication

- **Slug:** `07-tensor-parallelism-and-block-matmul`
- **Fundamental Limit:** `waiting_or_movement`
- **Primary Local Sources:**
  - `raw-material/torchfeather/minimal_examples/tp_attention.py`
  - `raw-material/torchfeather/minimal_examples/tp_swiglu.py`
  - `raw-material/torchfeather/minimal_examples/block_matrix_multiply.py`
- **Cross-Course & Lesson Connections:**
  - `cmu-10714-deep-learning-systems-concepts-research`: `cache-tiled-matrix-multiplication`
  - `stanford-cs149-parallel-computing-concepts-research`: `communication-to-computation-surface-volume`

---

## 1. First-Principles Problem: Splitting a Single Layer Without Splitting Every Multiply

When a single Transformer layer's weights or activations are too large for one GPU (or when pipeline/data parallelism alone cannot reduce per-layer latency), **Tensor Parallelism (TP)** partitions individual matrix multiplications across GPUs. The fundamental constraint is **data movement** (`waiting_or_movement`): if you split a matrix multiply along its contraction (inner) dimension, every rank computes only a partial sum and must wait for an `AllReduce` before the next non-linear activation can run.

`raw-material/torchfeather/minimal_examples/block_matrix_multiply.py` (lines 6–45) illustrates this exact algebra on $Q \in \mathbb{R}^{4\times 4}$ and $K \in \mathbb{R}^{4\times 8}$:
- Partitioning $Q$ and $K$ into $2\times 2$ blocks yields $c_{ij} = q_{i0} k_{0j} + q_{i1} k_{1j}$.
- Splitting along the output columns ($k_{\cdot, 0..3}$) produces independent blocks that need **zero** communication between ranks.
- Splitting along the inner dimension ($q_{\cdot, 0}, q_{\cdot, 1}$ and $k_{0, \cdot}, k_{1, \cdot}$) produces partial products that *must* be summed across ranks.

---

## 2. Column-Parallel + Row-Parallel Pairing in `tp_swiglu.py` and `tp_attention.py`

By pairing a **Column-Parallel** first linear layer with a **Row-Parallel** second linear layer, Megatron-style TP (implemented with PyTorch `DTensor` in `tp_swiglu.py` and `tp_attention.py`) eliminates intermediate communication:

### SwiGLU MLP (`tp_swiglu.py`, lines 144–198)
- **Sequence-Parallel Input & Norm:** Input `x` (`[BATCH_SIZE=2, SEQUENCE_LENGTH=4, HIDDEN_SIZE=8]`) starts as `Shard(1)` (sharded along the sequence dimension across `EXPECTED_WORLD_SIZE=2` ranks), while `norm_weight` is `Replicate()`. `rms_norm` runs independently on each rank's sequence slice.
- **Sequence-to-Replicate (`AllGather`):** `normalized.redistribute(mesh, [Replicate()])` gathers the full sequence before the MLP projections.
- **Column-Parallel Gate & Up (`Shard(0)`):** `gate_weight` and `up_weight` (`[INTERMEDIATE_SIZE=16, HIDDEN_SIZE=8]`) are sharded on output dimension `0` (`Shard(0)`). Each rank computes half of the intermediate channels, so `F.silu(gate) * up` runs locally with zero communication.
- **Row-Parallel Down (`Shard(1)` -> `Partial()` -> `Shard(1)`):** `down_weight` (`[8, 16]`) is sharded on input dimension `1` (`Shard(1)`). `F.linear(hidden, down_weight)` produces a `Partial()` DTensor (`down_partial`), which `redistribute(mesh, [Shard(1)])` reduces and scatters (`ReduceScatter`) back to sequence-sharded `down_sequence` before the residual `x + down_sequence`.

### Multi-Head Attention (`tp_attention.py`, lines 186–257)
- **Column-Parallel Q/K/V (`Shard(0)`):** `q_weight`, `k_weight`, `v_weight` are sharded on output dim `0`. After `split_heads`, `q_heads`, `k_heads`, `v_heads` have placement `(Shard(1),)` (`NUM_HEADS=4` split into 2 heads per rank).
- **Local Causal Attention:** `local_attention` runs `F.scaled_dot_product_attention(..., is_causal=True)` independently on each rank's local heads.
- **Row-Parallel Output Projection (`Shard(1)`):** `merge_heads` + `F.linear(context, output_weight)` produces `Partial()`, which is `ReduceScatter`ed back to `Shard(1)` before the residual.

Thus, each Transformer block requires only **one `AllGather` + one `ReduceScatter`** (equivalent in byte volume to one `AllReduce`) in forward and the conjugate in backward, while also sharding `rms_norm` and residual activations across the sequence dimension (Sequence Parallelism).

---

## 3. Three-Lens Triangulation & Gap Diagnosis

| Lens | Core Mechanism & Reality |
| :--- | :--- |
| **Academia** | Block matrix multiplication algebra: outer-dimension (column) sharding avoids synchronization; inner-dimension (row) sharding produces additive partial sums requiring `AllReduce`/`ReduceScatter`. Surface-to-volume ratio dictates that TP communication grows as $O(B \cdot S \cdot H)$ while compute grows as $O(B \cdot S \cdot H^2 / P)$. |
| **Industrial Lab** | PyTorch `DTensor` (`Shard`, `Replicate`, `Partial`) automates placement propagation and sequence-parallel `AllGather`/`ReduceScatter` transitions in both Attention and SwiGLU blocks. |
| **Industry Production** | TP is strictly confined to intra-node NVLink/NVSwitch domains (typically $\text{TP} \le 8$) because every layer incurs synchronous collectives on the critical path; crossing InfiniBand collapses MFU. |
| **Gap Diagnosis** | Pure TP diagrams ignore LayerNorm/RMSNorm and residual activations, which would be duplicated across TP ranks; Sequence Parallelism (`Shard(1)` on norms/residuals) removes that memory duplication without adding collective byte volume (`AllReduce = ReduceScatter + AllGather`). |

---

# Tensor Parallelism & Block Matrix Multiplication

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** split, columns, rows, sum, step, wait

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** How can two calculators split a giant two-step table multiplication so they only need to combine their totals once at the end instead of after every step?

Split the first table by columns so each worker builds half of the middle result independently, then split the second table by rows so each worker finishes a partial total. They only wait to sum those partial totals once after the second step. If the link between workers is slow, that single wait per layer still stalls the whole run.

## 5-Rung Why-Ladder (Fundamental Limit: `waiting_or_movement`)
1. **What changed:** Pairs a column-parallel first linear layer (Shard(0) on weights) with a row-parallel second linear layer (Shard(1) on weights), and keeps norms and residuals sequence-sharded (Shard(1)) via AllGather and ReduceScatter.
2. **Why it helps:** Column-parallel outputs already align with the row-parallel input dimension, so intermediate non-linearities (SiLU, attention heads) run locally with zero cross-GPU communication until the final Partial sum.
3. **Why that matters:** Minimizes synchronous cross-GPU data movement per transformer block to one AllGather and one ReduceScatter (one AllReduce equivalent) while also eliminating duplicated norm/residual activations.
4. **Simple picture:** Two accountants each price half the items on a shopping list (columns) and multiply by their half of the tax rates (rows), only calling each other once at the end to add their two subtotals.
5. **What would disprove it:** If you place Tensor Parallelism across slow inter-node InfiniBand links instead of intra-node NVLink, step latency will spike because every single layer waits on synchronous AllGather and ReduceScatter collectives.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** Two graders splitting a 100-question exam by grading questions 1-50 and 51-100 separately, computing their sub-scores locally, and adding their two subtotals once at the end.
- **Where the analogy breaks:** Graders do not have a sequence-parallel AllGather before grading or a backward pass that flips AllGather and ReduceScatter roles.
- **Boundary / counterexample:** Tensor Parallelism requires TP degree to divide num_heads (or num_kv_heads) and intermediate_size, and breaks down across slow inter-node networks because every layer's critical path waits on synchronous collectives.
- **Transfer puzzle:** A team configures TP=16 across two 8-GPU nodes connected by InfiniBand instead of keeping TP=8 inside one node and using DP=2 across nodes. *What happens to per-layer wait time and why?*
  - *Strong answer:* Per-layer wait time spikes dramatically because TP places synchronous AllGather and ReduceScatter collectives on the critical path of every Attention and MLP block, forcing them over slow inter-node InfiniBand instead of intra-node NVLink.
  - *Common misconception:* Believes splitting weights across 16 GPUs always reduces step time proportionally regardless of interconnect bandwidth.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **Column-Parallel Linear (Shard(0))** (split weights by output columns so each worker computes independent middle slices), **Row-Parallel Linear (Shard(1))** (split weights by input rows so each worker produces a partial total to be summed), **Sequence Parallelism** (keep norm and residual activations split along tokens so no worker duplicates them), **DTensor (Shard / Replicate / Partial)** (PyTorch distributed tensor tracking whether each dimension is split, copied, or awaiting a sum)
- **Source:** `raw-material/torchfeather/minimal_examples/tp_attention.py` (SHA-256: `bfd0fbf243f7a915…`)
- **What proof does not establish:** tp_attention.py and tp_swiglu.py verify numerical equivalence of DTensor TP+SP against single-rank execution on CPU/gloo; they do not benchmark NVLink vs InfiniBand scaling.
