# Deep Survey 07: Splitting Individual Matrix Multiplies Across Chips

**Why does pairing a column-split table with a row-split table need only one sum per block—and why does stretching that split across boxes slow down every layer 19.29x?**

Even after splitting layers and data across chips, a single weight table can still be too wide or too slow for one chip. Splitting an individual matrix multiply across chips runs into the **`waiting_or_movement`** limit: how many times must chips pause and trade numbers inside a single layer?

Block matrix multiplication shows the exact rule:
- **Splitting output columns:** Chip 0 computes the left output columns and Chip 1 computes the right output columns. Their results never overlap, so they need **zero wire traffic** between chips.
- **Splitting the inner summed dimension:** Chip 0 computes the left half of each sum and Chip 1 computes the right half. Neither chip has the true answer until they add their partial results together across the wire.

Pairing a column-split first table with a row-split second table solves both: the first multiply leaves outputs already split across chips with zero wire traffic, element-by-element steps run locally on each chip's own slices with zero wire traffic, and the second multiply produces partial sums that need **only one** group sum-and-split at the end. Splitting the word sequence across chips during normalization and residual adds removes duplicate memory using the exact same byte volume. However, because that single sync sits **directly on every layer's critical path**, stretching it across slower cross-box cables jumps per-layer wait time from **`0.0652 ms`** to **`1.2583 ms`**—a **`19.29x`** slowdown.

## How Tensor Parallelism (TP) and Sequence Parallelism Implement Column-Row Pairing

In `raw-material/torchfeather/minimal_examples/tp_swiglu.py`, `tp_attention.py`, and `block_matrix_multiply.py` (lines 6–45, $Q \in \mathbb{R}^{4\times 4}$ and $K \in \mathbb{R}^{4\times 8}$ split into $2\times 2$ tiles, $c_{ij} = q_{i0} k_{0j} + q_{i1} k_{1j}$, matching unsplit math to `0.0` error and `2.22e-16` across the full **TP** block):
1. **SwiGLU Feed-Forward Block (`tp_swiglu.py`, lines 144–198):**
   - Input `x` (`[BATCH_SIZE=2, SEQUENCE_LENGTH=4, HIDDEN_SIZE=8]`) starts split along the sequence dimension across `EXPECTED_WORLD_SIZE=2` graphics chips (**GPUs**), while `norm_weight` is copied on both GPUs. Each GPU normalizes its own sequence slice independently.
   - `normalized.redistribute(mesh, [Replicate()])` gathers the full sequence (`AllGather`) before the linear layers.
   - `gate_weight` and `up_weight` (`[INTERMEDIATE_SIZE=16, HIDDEN_SIZE=8]`) are split along output rows (`Shard(0)`, Column-Parallel). Each GPU computes half of the `16` intermediate channels, so `F.silu(gate) * up` runs locally with zero network traffic.
   - `down_weight` (`[8, 16]`) is split along input columns (`Shard(1)`, Row-Parallel), producing partial sums (`Partial()`). `redistribute(mesh, [Shard(1)])` runs `ReduceScatter` back into sequence-sliced `down_sequence` before adding `x + down_sequence`.
2. **Multi-Head Attention Block (`tp_attention.py`, lines 186–257):**
   - `q_weight`, `k_weight`, and `v_weight` are split along output rows (`Shard(0)`), turning `NUM_HEADS=4` into `2` heads per GPU.
   - Each GPU runs causal attention (`F.scaled_dot_product_attention(..., is_causal=True)`) independently on its `2` local heads.
   - `output_weight` is split along input columns (`Shard(1)`), producing partial sums that `ReduceScatter` back to sequence-sliced tensors before the residual add.

## Why Intra-Box Wires Bound Layer-Width Splitting

| Lens | Verified Finding |
| :--- | :--- |
| **Academia** | Block matrix algebra dictates that outer-column sharding needs zero sync, while inner-dimension sharding produces additive partial sums. Surface-to-volume ratio shows communication grows as $O(B \cdot S \cdot H)$ while math grows as $O(B \cdot S \cdot H^2 / P)$. |
| **Industrial Research Labs** | PyTorch `DTensor` (`Shard`, `Replicate`, `Partial`) automates layout transitions (`AllGather` and `ReduceScatter`) across both Attention and SwiGLU blocks. |
| **Industry Production** | Because TP puts synchronous network waits on the critical path of *every single layer*, it is confined to fast intra-node **NVLink** wires ($\text{TP} \le 8$). Running TP=8 on NVLink takes $0.0652\text{ ms}$ per layer, whereas crossing **InfiniBand** at TP=16 jumps to $1.2583\text{ ms}$—a **$19.29\times$ slowdown**. |
| **Gap Diagnosis** | Simple TP diagrams ignore the normalization and residual steps, which would duplicate activation memory across all TP GPUs. Keeping those steps sequence-sliced removes the memory duplication for zero extra collective bytes (`AllReduce = ReduceScatter + AllGather`). |

## Disproof Test: Moving TP Across Slow Cross-Box Cables Must Slow Every Layer ~19x

Compare an 8-GPU NVLink TP layer against a 16-GPU InfiniBand TP layer using identical per-layer message sizes, and verify block-wise output against a single-GPU unsplit multiply. If the split multiply differs from the single-GPU multiply beyond floating-point rounding ($2.22 \times 10^{-16}$), or if moving TP across a $19\times$ slower inter-node wire does not slow per-layer communication proportionally, the explanation is falsified.

## Verified Local Sources for Layer-Width Splitting
- **Slug:** `07-tensor-parallelism-and-block-matmul` | **Fundamental Limit:** `waiting_or_movement`
- `raw-material/torchfeather/minimal_examples/tp_attention.py`
- `raw-material/torchfeather/minimal_examples/tp_swiglu.py`
- `raw-material/torchfeather/minimal_examples/block_matrix_multiply.py`
- **Cross-Course Links:** `cmu-10714-deep-learning-systems-concepts-research` (`cache-tiled-matrix-multiplication`), `stanford-cs149-parallel-computing-concepts-research` (`communication-to-computation-surface-volume`)
