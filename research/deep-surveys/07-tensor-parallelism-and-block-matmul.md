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
