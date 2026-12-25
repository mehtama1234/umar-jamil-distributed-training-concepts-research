# Deep Survey 04: Sharing Weight Nudges and Global Checks Across Chips

**Why does skipping one cross-stage sum silently corrupt weight updates across a cluster—and why do frameworks split a global sum into two cheaper wire steps?**

When a model is too big or too slow for one chip, we split the work across many chips. Each chip now holds only a piece of the **information**: a slice of the training text, a slice of the model's layers, or a slice of each weight table (`information`). No single chip sees the whole picture on its own.

For a multi-chip cluster to compute the exact same weight nudges as one giant chip, chips must exchange missing numbers at exact moments:
1. **Summing local weight nudges:** If two chips hold the same weight and process different text slices, each computes only a partial weight nudge. Neither chip knows the true average nudge until they sum their partial nudges together.
2. **Splitting the sum into two cheaper steps:** Instead of sending every byte to one boss chip, a ring exchange splits an $M$-byte table into $P$ slices. First, every chip receives the summed result for only its $1/P$ slice (moving $\frac{P-1}{P} M$ bytes per chip). Second, if all chips need the full table, each chip shares its summed slice (another $\frac{P-1}{P} M$ bytes per chip, totaling `150.0 MB` per chip for a `100 MB` table across 4 chips).
3. **Global safety checks across staged layers:** Before updating weights, training measures the total size of all weight nudges across the entire model and scales them down if they exceed a safety limit. If layers are split across stages, Stage 0 only knows the nudge size of early layers and Stage 1 only knows late layers. Skipping the cross-stage sum leaves Stage 0 scaling by `0.8333` and Stage 1 by `0.625` instead of the true global `0.500`—a `0.3333` mismatch that silently breaks training.

## How `parallel_dims.py` and `utils.py` Coordinate GPU Meshes, Collectives, and Global Clipping

In `raw-material/torchfeather/torchfeather/distributed/parallel_dims.py` (lines 11–269) and `utils.py` (lines 26–375):
1. **Building Coordinated GPU Grids (`parallel_dims.py`, lines 58–148):**
   - `ParallelDims.build_mesh()` reshapes the flat list of all graphics chips (**GPUs**) into synchronized multi-dimensional coordinate views:
     - `dataloading_mesh`: `("pp", "batch", "cp", "tp")` — tells GPUs which slice of training text to load.
     - `dense_mesh`: `("pp", "dp_replicate", "fsdp", "tp")` where `fsdp = dp_shard * cp` — tells dense layers how to split weights and data.
     - `sparse_mesh`: `("pp", "dp_replicate", "efsdp", "ep", "etp")` where `dp_shard * cp * tp = efsdp * ep * etp` — lets specialist layers borrow GPUs from context and tensor groups.
   - Any axis of size `1` uses a no-op `"fake"` group (`_mesh_exist`, lines 58–80), except `fsdp` (kept real for mixed-precision rules) and `efsdp` (kept real whenever `ep > 1`).
2. **Collectives, Seeds, Timeouts, and Gradient Clipping (`utils.py`):**
   - **Ring Collective Equivalence:** Splitting `AllReduce` into `ReduceScatter` + `AllGather` moves `150.0 MB/rank` across 4 ranks and matches single-chip gradients to `8.88e-16` error.
   - `_dist_reduce` (`lines 26–49`): Uses PyTorch functional collectives (`funcol.all_reduce`) for `MAX`, `SUM`, or `AVG` across a GPU group after converting sharded tensors via `.full_tensor()`.
   - `set_determinism` (`lines 82–146`): Broadcasts GPU 0's random seed and adds an offset along `distinct_seed_mesh_dims` (default `["pp"]`) so GPUs running the same layer share dropout patterns while different pipeline stages stay independent.
   - `set_pg_timeouts` (`lines 211–232`): Runs `torch.distributed.barrier(...)` and `device_module.synchronize()` *before* tightening network timeouts, so fast GPUs do not time out while slower GPUs are still starting up.
   - `clip_grad_norm_` (`lines 236–375`): Computes local gradient norms on sharded weights (`DTensor` / `_NormPartial`), converts them to full numbers, and explicitly runs `dist.all_reduce` across `pp_mesh`, separating expert weights (`ep_params`) from non-expert weights (`non_ep_params`) so stages without experts do not double-count or miss terms.

## Why Treating Multi-GPU Training as "One Sync at the End" Breaks Global Math

| Lens | Verified Finding |
| :--- | :--- |
| **Academia** | Reverse-mode differentiation computes weight gradients $\nabla_W L = X^T \nabla_Y L$ and input gradients $\nabla_X L = \nabla_Y L W^T$. Whenever multiple GPUs share the same weight $W$, their local partial gradients must be summed to match single-GPU math. |
| **Industrial Research Labs** | Splitting `AllReduce` into `ReduceScatter` + `AllGather` (each moving $\frac{P-1}{P} M$ bytes per GPU) allows sharded training to overlap sending gradients with computing the next layer. |
| **Industry Production** | Large clusters put fast-switching collectives (`TP`, `CP`, `FSDP`) over fast intra-node **NVLink** wires and slower cross-node reductions (`PP`, `DP`) over **InfiniBand**/RoCE cables, guarded by startup barriers (`set_pg_timeouts`) and cross-stage norm sums (`clip_grad_norm_`). |
| **Gap Diagnosis** | Treating multi-GPU training as "single-GPU math plus one sync at the end" breaks whenever weights are split across multiple axes. Forgetting one cross-group reduction—such as omitting the pipeline reduction in gradient clipping—causes Stage 0 and Stage 1 to scale updates by different factors (`0.8333` vs `0.625` instead of global `0.5`). |

## Disproof Test: Omitting the Stage Reduction Must Create a 0.3333 Clip-Scale Mismatch

Run a 2-stage pipeline where Stage 0 has local gradient norm `3.0` and Stage 1 has local gradient norm `4.0` (global norm `5.0`, max allowed norm `2.5`, true global clip factor `0.5`). Remove the cross-pipeline `all_reduce` in `clip_grad_norm_`. Stage 0 will scale by `2.5 / 3.0 = 0.8333` and Stage 1 by `2.5 / 4.0 = 0.625` (a `0.3333` mismatch), proving that omitting the missing cross-stage information breaks mathematical equivalence.

## Verified Local Sources for Distributed Autograd and Collectives
- **Slug:** `04-distributed-autograd-and-collectives` | **Fundamental Limit:** `information`
- `raw-material/torchfeather/torchfeather/distributed/utils.py` (SHA-256: `2452f3afdec161e1d5b2520c5c94ba774a407033f357e64e693cfb2b1164ab65`)
- `raw-material/torchfeather/torchfeather/distributed/parallel_dims.py` (lines 11–269: `ParallelDims`, `build_mesh`, `unflatten_mesh`)
- **Cross-Course Links:** `cmu-10714-deep-learning-systems-concepts-research` (`reverse-mode-autodiff-cost`), `stanford-cs149-parallel-computing-concepts-research` (`communication-to-computation-surface-volume`)
