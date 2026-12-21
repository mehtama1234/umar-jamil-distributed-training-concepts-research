# Deep Survey 09: Combining All Five Splitting Methods on One GPU Cluster (Device Meshes)

- **Slug:** `09-device-meshes-and-5d-parallelism-composition`
- **Primary Local Sources:**
  - `raw-material/torchfeather/torchfeather/distributed/parallel_dims.py`
  - `raw-material/torchfeather/torchfeather/model/parallelize.py`
  - `raw-material/torchfeather/torchfeather/distributed/model_parallel.py`
- **Fundamental Limit:** `boundary_constraint`
- **Cross-Course & Lesson Connections:**
  - `berkeley-ee290-scalable-ai-concepts-research`: `multi-dimensional-parallelism-and-communication`
  - `stanford-cs336-lm-from-scratch-concepts-research`: `sharded-parallelism-and-distributed-scaling`

---

## 1. Plain-Language Problem & First-Principles Cause-and-Effect

Large training runs use five different ways to split work across GPUs at the same time:
1. **Pipeline Parallelism (`pp`):** Different GPUs hold different layers.
2. **Data Replication (`dp_replicate`):** Different server groups hold copies of the model and read different text batches.
3. **Weight Sharding (`dp_shard`):** GPUs split each layer's weights and optimizer states into pieces.
4. **Context Parallelism (`cp`):** GPUs split long documents along their word-piece (token) length.
5. **Tensor Parallelism (`tp`):** GPUs split individual matrix multiplications inside each layer.

On top of those five, sparse Mixture-of-Experts layers need **Expert Parallelism (`ep`)** and **Expert Tensor Parallelism (`etp`)** so different GPUs hold different experts.

This hits a hard **`boundary_constraint`**: all of these splitting counts must multiply together cleanly to match the exact number of GPUs (`world_size`), and every tensor's size must divide evenly without ragged leftovers. If even one number fails to divide evenly—or if a fast-talking split is placed across slow inter-server cables instead of fast intra-server wires—the run either crashes immediately or slows down by $5\times$ to $10\times$.

---

## 2. Verified Local Implementation Details (`torchfeather`)

In `raw-material/torchfeather/torchfeather/distributed/parallel_dims.py`, `ParallelDims` enforces four exact divisibility rules over `world_size`:
1. **Total GPU Count Rule:**
   `dp_replicate * dp_shard * cp * tp * pp == world_size`
   (If `dp_shard == -1`, it is computed as `world_size // (dp_replicate * cp * tp * pp)`.)
   For example, on `64` GPUs with `pp = 2, dp_replicate = 2, dp_shard = 2, cp = 2, tp = 4`: $2 \times 2 \times 2 \times 2 \times 4 = 64$.
2. **Sequence Length Rule (`seq_len_divisor`):**
   `seq_len % (tp * cp * 2) == 0` (checked in `parallelize_deepseekv3` in `parallelize.py`). With `tp = 4` and `cp = 2`, `seq_len` must be a multiple of $4 \times 2 \times 2 = 16$, because Sequence Parallelism splits by `tp` and load-balanced Context Parallelism splits each sequence into `2 * cp` chunks. Any sequence length not divisible by `16` is rejected.
3. **Attention Head Rule:**
   `n_heads % tp == 0` (checked in `parallelize_deepseekv3`), so every GPU gets an equal whole number of attention heads.
4. **Expert Borrowing Rule (when `ep > 1`):**
   Expert layers borrow GPUs from `dp_shard`, `cp`, and `tp` while keeping the total product unchanged:
   `dp_shard * cp * tp == efsdp * ep * etp` (for instance, $2 \times 2 \times 4 = 16$).
   `etp` must equal either `tp` or `1`:
   - If `etp == tp` (here `4`): `ep` must divide `dp_shard * cp` and be a multiple of `cp`. With `ep = 2`, `efsdp = 16 // (2 * 4) = 2`.
   - If `etp == 1`: `ep` must divide `dp_shard * cp * tp` and be a multiple of `cp * tp`. With `ep = 16`, `efsdp = 16 // (16 * 1) = 1`.

**Four Views of the Same GPUs (`ParallelDims.build_mesh()`):**
Instead of creating separate disconnected GPU lists, `build_mesh()` reshapes the 1D list of all GPUs into synchronized multi-dimensional grids:
- `dataloading_mesh`: `("pp", "batch", "cp", "tp")` where `batch = dp_replicate * dp_shard` — ensures GPUs working on the same document slice read the same text batch, and `loss_mesh` (`("batch", "cp")`) sums valid tokens globally.
- `dense_mesh`: `("pp", "dp_replicate", "fsdp", "tp")` where `fsdp = dp_shard * cp` — lets dense layers shard weights across both `dp_shard` and `cp` (`dense_fsdp_degree = 4` in our example).
- `sparse_mesh`: `("pp", "dp_replicate", "efsdp", "ep", "etp")` — lets expert layers trade `tp` and `cp` GPUs for `ep` GPUs.
Axes of size `1` use a `"fake"` no-op group, except `"fsdp"` (always kept real so mixed-precision rules apply) and `"efsdp"` when `ep > 1`.

**Strict Order of Application (`parallelize_deepseekv3` in `parallelize.py` and `apply_fsdp` in `model_parallel.py`):**
1. Apply Tensor + Sequence Parallelism on `tp_mesh` (innermost, fastest intra-node NVLink wires). Attention projections split by head; shared compressed projections (`wkv_a`, `wq_a`, `kv_norm`, `q_norm`) stay unsplit (`NoParallel(use_local_output=False)`).
2. Apply Expert Parallelism (`ep` / `etp`, plus `ReordererSequenceParallel` on `tp_mesh` when `etp_enabled=False`).
3. Apply Activation Checkpointing and `torch.compile` per transformer block (`fullgraph=False` on MoE blocks because token counts vary per step).
4. Apply FSDP / HSDP: dense modules and `router` / `shared_experts` shard over `dp_mesh`; routed `GroupedExperts` shard over `dp_replicate_efsdp_mesh` (switching from `Shard(0)` to `Shard(1)` if `efsdp_degree > num_local_experts` so no GPU gets an empty shard). When `pp_enabled=True`, `reshard_after_forward` defaults to `False`.

---

## 3. Three-Lens Reality Check & Gap Diagnosis

| Lens | Verified Finding |
| :--- | :--- |
| **Academia** | Multi-dimensional parallelism is a constrained grid-partitioning problem where integer divisibility, group alignment, and per-GPU memory budgets act as hard boundary conditions. |
| **Industrial Research Labs** | 5D `DeviceMesh` composition (`pp x dp_replicate x dp_shard x cp x tp` plus `ep/etp` borrowing) lets frontier sparse-expert models scale to thousands of GPUs without duplicating weights or leaving ranks idle. |
| **Industry Production** | Placing `tp` across slow inter-server cables instead of intra-server NVLink, or forgetting `seq_len % (2 * cp * tp) == 0`, causes immediate crashes or $5\times$–$10\times$ slowdowns. |
| **Gap Diagnosis** | Describing each parallelism method in isolation hides how they constrain each other: `fsdp` must absorb `cp`, `ep` must borrow cleanly from `dp_shard * cp * tp`, and `pp` must disable per-microbatch FSDP resharding. |

---

## 4. Falsifiable Disproof Test

On a 64-GPU cluster (`pp=2, dp_replicate=2, dp_shard=2, cp=2, tp=4`), test (1) a sequence length not divisible by `tp * cp * 2 = 16` (such as `seq_len = 24`), and (2) both expert configurations (`etp=4, ep=2 -> efsdp=2` and `etp=1, ep=16 -> efsdp=1`). If `seq_len = 24` passes without failing the divisibility boundary, or if `efsdp * ep * etp` fails to equal `dp_shard * cp * tp = 16`, the boundary explanation is falsified.
