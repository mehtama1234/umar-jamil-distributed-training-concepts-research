# Deep Survey 09: Combining All Five Splitting Methods on One Chip Grid

**Why must five splitting counts multiply to the exact cluster size—and why does a single ragged sequence length or misplaced axis crash or slow down a 64-chip run?**

Large training runs combine five ways of splitting work at once:
1. **Staged layers:** Different chips hold different model layers.
2. **Data copies:** Different server groups hold copies of the model and read different text batches.
3. **Weight slices:** Chips split each layer's weights and optimizer history into pieces.
4. **Long-text slices:** Chips split long documents along their word-piece length.
5. **Layer-width slices:** Chips split individual matrix multiplies inside each layer.

On top of those five, sparse specialist layers borrow chips so different chips hold different specialists. This hits a hard **`boundary_constraint`**: all splitting counts must multiply cleanly to the exact chip count (`64`), every sequence length and head count must divide evenly with zero ragged leftovers, and fast-talking splits must sit on the innermost fast intra-box wires while slower cross-box cables carry only light syncs. Breaking any divisibility rule crashes kernels immediately, and placing a per-layer sync on slow cross-box cables slows training by $5\times$ to $10\times$.

## How `ParallelDims` and `parallelize_deepseekv3` Enforce 5D DeviceMesh Rules

In `raw-material/torchfeather/torchfeather/distributed/parallel_dims.py` and `parallelize.py`, `ParallelDims` enforces four exact divisibility rules over `world_size`:
1. **Total GPU Count Rule:** `dp_replicate * dp_shard * cp * tp * pp == world_size` (for `64` GPUs: `pp=2, dp_replicate=2, dp_shard=2, cp=2, tp=4`, $2 \times 2 \times 2 \times 2 \times 4 = 64$).
2. **Sequence Length Rule (`seq_len_divisor`):** `seq_len % (tp * cp * 2) == 0` (checked in `parallelize_deepseekv3`). With `tp = 4, cp = 2`, `seq_len` must divide by **`16`**, because Sequence Parallelism splits by `tp` and balanced Context Parallelism (**CP**) splits each sequence into `2 * cp` chunks. Ragged lengths (such as `24`) are rejected.
3. **Attention Head Rule:** `n_heads % tp == 0`, so every GPU receives an equal whole number of heads.
4. **Expert Borrowing Rule (when `ep > 1`):** Sparse layers borrow GPUs from `dp_shard`, `cp`, and `tp` while keeping `dp_shard * cp * tp == efsdp * ep * etp` (`16` in our test). `etp` must equal `tp` or `1`:
   - `etp == 4, ep == 2` gives `efsdp_degree = 2`.
   - `etp == 1, ep == 16` gives `efsdp_degree = 1`.

`ParallelDims.build_mesh()` reshapes the flat GPU list into synchronized `DeviceMesh` views (`dataloading_mesh`, `loss_mesh`, `dense_mesh`, `sparse_mesh`) and `parallelize_deepseekv3` applies splits in strict order:
1. Tensor + Sequence Parallelism (**TP**/**SP**) on `tp_mesh` (intra-node **NVLink** wires), keeping shared compressed projections (`wkv_a`, `wq_a`, `kv_norm`, `q_norm`) unsplit (`NoParallel(use_local_output=False)`).
2. Expert Parallelism (**EP**/**ETP**, plus `ReordererSequenceParallel` on `tp_mesh` when `etp_enabled=False`).
3. Activation Checkpointing and `torch.compile` per transformer block (`fullgraph=False` on **MoE** blocks).
4. **FSDP** / **HSDP**: dense modules and `router`/`shared_experts` shard over `dp_mesh`; `GroupedExperts` shard over `dp_replicate_efsdp_mesh` (switching from `Shard(0)` to `Shard(1)` if `efsdp_degree > num_local_experts`), with `reshard_after_forward=False` when `pp_enabled=True`.

## Why Describing Each Parallelism Axis in Isolation Hides Cross-Axis Constraints

| Lens | Verified Finding |
| :--- | :--- |
| **Academia** | Multi-dimensional parallelism is a constrained grid-partitioning problem where integer divisibility, group alignment, and per-GPU memory budgets act as hard boundary conditions. |
| **Industrial Research Labs** | 5D `DeviceMesh` composition (`pp x dp_replicate x dp_shard x cp x tp` plus `ep/etp` borrowing) lets frontier sparse-expert models scale to thousands of GPUs without duplicating weights or leaving ranks idle. |
| **Industry Production** | Placing `tp` across slow inter-server cables instead of intra-server NVLink, or forgetting `seq_len % (2 * cp * tp) == 0`, causes immediate crashes or $5\times$–$10\times$ slowdowns. |
| **Gap Diagnosis** | Describing each parallelism method in isolation hides how they constrain each other: `fsdp` must absorb `cp`, `ep` must borrow cleanly from `dp_shard * cp * tp`, and `pp` must disable per-microbatch FSDP resharding. |

## Disproof Test: Ragged Sequences and Mismatched Sparse Products Must Be Rejected

On a 64-GPU cluster (`pp=2, dp_replicate=2, dp_shard=2, cp=2, tp=4`), test (1) a sequence length not divisible by `tp * cp * 2 = 16` (such as `seq_len = 24`), and (2) both expert configurations (`etp=4, ep=2 -> efsdp=2` and `etp=1, ep=16 -> efsdp=1`). If `seq_len = 24` passes without failing the divisibility boundary, or if `efsdp * ep * etp` fails to equal `dp_shard * cp * tp = 16`, the boundary explanation is falsified.

## Verified Local Sources for 5D Device Mesh Composition
- **Slug:** `09-device-meshes-and-5d-parallelism-composition` | **Fundamental Limit:** `boundary_constraint`
- `raw-material/torchfeather/torchfeather/distributed/parallel_dims.py`
- `raw-material/torchfeather/torchfeather/model/parallelize.py`
- `raw-material/torchfeather/torchfeather/distributed/model_parallel.py`
- **Cross-Course Links:** `berkeley-ee290-scalable-ai-concepts-research` (`multi-dimensional-parallelism-and-communication`), `stanford-cs336-lm-from-scratch-concepts-research` (`sharded-parallelism-and-distributed-scaling`)
