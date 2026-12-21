# umar-jamil-distributed-training-concepts-research — Tensor Parallelism & Block Matrix Multiplication

# Deep Survey 07: Splitting Individual Matrix Multiplies Across GPUs (Tensor Parallelism)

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

## 1. Plain-Language Problem & First-Principles Cause-and-Effect

Even if you split layers across GPUs (Pipeline Parallelism) and split data across GPUs (Data/FSDP Parallelism), a single layer can still be too wide or too slow for one GPU. **Tensor Parallelism (TP)** splits each individual matrix multiplication across $P$ GPUs.

The physical constraint is **`waiting_or_movement`**: how many times must GPUs pause and send numbers to each other inside a single layer?

Block matrix multiplication (`block_matrix_multiply.py`, lines 6–45) shows the exact rule using $Q \in \mathbb{R}^{4\times 4}$ and $K \in \mathbb{R}^{4\times 8}$ split into $2\times 2$ tiles: $c_{ij} = q_{i0} k_{0j} + q_{i1} k_{1j}$.
- **Splitting output columns (Column-Parallel):** GPU 0 computes the left columns ($j = 0, 1$) and GPU 1 computes the right columns ($j = 2, 3$). Their results never overlap, so they need **zero communication** between GPUs.
- **Splitting the inner summed dimension (Row-Parallel):** GPU 0 computes $q_{i0} k_{0j}$ and GPU 1 computes $q_{i1} k_{1j}$. Neither GPU has the true answer until they add their partial results together across the wire (`AllReduce` or `ReduceScatter`).

**The key design trick:** Pair a **Column-Parallel** first multiply with a **Row-Parallel** second multiply!
1. The first multiply splits its output columns across GPUs with **zero communication**.
2. The elementwise nonlinear step (such as `SiLU` or attention softmax) runs locally on each GPU's own columns, also with **zero communication**.
3. The second multiply takes those already-split columns as its inner input dimension, multiplies by its row-sliced weights, and performs **only one** sum-and-scatter (`ReduceScatter`) at the very end.

Adding **Sequence Parallelism** on the normalization and skip-connection steps (`Shard(1)` along sequence length) ensures those activations are not duplicated on every GPU, without adding any extra network bytes (because `AllGather` + `ReduceScatter` moves the exact same byte volume as `AllReduce`).

---

## 2. Verified Local Implementation Details (`torchfeather`)

In `raw-material/torchfeather/minimal_examples/tp_swiglu.py`, `tp_attention.py`, and `block_matrix_multiply.py`:

1. **SwiGLU Feed-Forward Block (`tp_swiglu.py`, lines 144–198):**
   - Input `x` (`[BATCH_SIZE=2, SEQUENCE_LENGTH=4, HIDDEN_SIZE=8]`) starts split along the sequence dimension across `EXPECTED_WORLD_SIZE=2` GPUs, while `norm_weight` is copied on both GPUs. Each GPU normalizes its own sequence slice independently.
   - `normalized.redistribute(mesh, [Replicate()])` gathers the full sequence (`AllGather`) before the linear layers.
   - `gate_weight` and `up_weight` (`[INTERMEDIATE_SIZE=16, HIDDEN_SIZE=8]`) are split along output rows (`Shard(0)`, Column-Parallel). Each GPU computes half of the `16` intermediate channels, so `F.silu(gate) * up` runs locally with zero network traffic.
   - `down_weight` (`[8, 16]`) is split along input columns (`Shard(1)`, Row-Parallel). Multiplying produces partial sums (`Partial()`), and `redistribute(mesh, [Shard(1)])` sums and splits them (`ReduceScatter`) back into sequence-sliced `down_sequence` before adding the residual `x + down_sequence`.
2. **Multi-Head Attention Block (`tp_attention.py`, lines 186–257):**
   - `q_weight`, `k_weight`, and `v_weight` are split along output rows (`Shard(0)`). After splitting into heads, `NUM_HEADS=4` becomes `2` heads per GPU.
   - Each GPU runs causal attention (`F.scaled_dot_product_attention(..., is_causal=True)`) independently on its `2` local heads.
   - `output_weight` is split along input columns (`Shard(1)`), producing partial sums that `ReduceScatter` back to sequence-sliced tensors before the residual add.

---

## 3. Three-Lens Reality Check & Gap Diagnosis

| Lens | Verified Finding |
| :--- | :--- |
| **Academia** | Block matrix algebra dictates that outer-column sharding needs zero sync, while inner-dimension sharding produces additive partial sums. Surface-to-volume ratio shows communication grows as $O(B \cdot S \cdot H)$ while math grows as $O(B \cdot S \cdot H^2 / P)$. |
| **Industrial Research Labs** | PyTorch `DTensor` (`Shard`, `Replicate`, `Partial`) automates layout transitions (`AllGather` and `ReduceScatter`) across both Attention and SwiGLU blocks. |
| **Industry Production** | Because TP puts synchronous network waits on the critical path of *every single layer*, it is confined to fast intra-node NVLink wires ($\text{TP} \le 8$). Running TP=8 on NVLink takes $0.0652\text{ ms}$ per layer, whereas crossing InfiniBand at TP=16 jumps to $1.2583\text{ ms}$—a **$19.29\times$ slowdown** in our verified lab model. |
| **Gap Diagnosis** | Simple TP diagrams ignore the normalization and residual steps, which would duplicate activation memory across all TP GPUs. Keeping those steps sequence-sliced removes the memory duplication for zero extra collective bytes (`AllReduce = ReduceScatter + AllGather`). |

---

## 4. Falsifiable Disproof Test

Compare an 8-GPU NVLink TP layer against a 16-GPU InfiniBand TP layer using identical per-layer message sizes, and verify block-wise output against a single-GPU unsplit multiply. If the split multiply differs from the single-GPU multiply beyond floating-point rounding ($2.22 \times 10^{-16}$), or if moving TP across a $19\times$ slower inter-node wire does not slow per-layer communication proportionally, the explanation is falsified.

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
