# Deep Survey 04: Sharing Gradients and Global Checks Across Multiple GPUs

- **Slug:** `04-distributed-autograd-and-collectives`
- **Primary Local Sources:**
  - `raw-material/torchfeather/torchfeather/distributed/utils.py` (SHA-256: `2452f3afdec161e1d5b2520c5c94ba774a407033f357e64e693cfb2b1164ab65`)
  - `raw-material/torchfeather/torchfeather/distributed/parallel_dims.py` (lines 11–269: `ParallelDims`, `build_mesh`, `unflatten_mesh`)
- **Fundamental Limit:** `information`
- **Cross-Course & Lesson Connections:**
  - `cmu-10714-deep-learning-systems-concepts-research`: `reverse-mode-autodiff-cost`
  - `stanford-cs149-parallel-computing-concepts-research`: `communication-to-computation-surface-volume`

---

## 1. Plain-Language Problem & First-Principles Cause-and-Effect

When a model is too big or too slow for one GPU, we split the work across $P$ GPUs. Each GPU now holds only a piece of the information: either a slice of the training text, a slice of the model's layers, or a slice of each weight table.

This hits the **`information`** limit: no single GPU sees the whole picture on its own. For the cluster of $P$ GPUs to compute the exact same weight updates as one giant imaginary GPU, the chips must exchange missing numbers at exact moments:
1. **Summing local learning signals (`AllReduce`):** If two GPUs hold the same weight $W$ and process different batches of text, each GPU computes its own partial weight-update gradient $\nabla_W L$. Neither GPU has the true average gradient until they sum their partial gradients together.
2. **Splitting the sum into two cheaper steps (`ReduceScatter` + `AllGather`):** Instead of sending $M$ bytes from every GPU to a single boss GPU, a ring exchange splits the $M$-byte gradient into $P$ pieces. First, every GPU receives the summed result for only its assigned $1/P$ piece (**`ReduceScatter`**, moving $\frac{P-1}{P} M$ bytes per GPU). Second, if all GPUs need the full summed table, each GPU broadcasts its $1/P$ piece to the others (**`AllGather`**, also moving $\frac{P-1}{P} M$ bytes per GPU). Total traffic is $2\frac{P-1}{P} M$ bytes per GPU (for example, $150\text{ MB}$ per GPU for a $100\text{ MB}$ table across $P = 4$ GPUs).
3. **Global safety checks across different model slices:** Before updating weights, training measures the total size (norm) of all gradients across the entire model and scales them down if they exceed a limit (gradient clipping). If the model's layers are split across a pipeline of GPUs, Stage 0 only knows the gradient size of early layers, and Stage 1 only knows the gradient size of late layers. Without summing the squared sizes across the pipeline GPU group, Stage 0 and Stage 1 scale their weights by different amounts—corrupting the math.

---

## 2. Verified Local Implementation Details (`torchfeather`)

In `raw-material/torchfeather/torchfeather/distributed/parallel_dims.py` (lines 11–269) and `utils.py` (lines 26–375):

1. **Building Coordinated GPU Grids (`parallel_dims.py`, lines 58–148):**
   - `ParallelDims.build_mesh()` starts with a single flat list of all GPUs (`"world"`) and reshapes it into three synchronized multi-dimensional coordinate views:
     - `dataloading_mesh`: `("pp", "batch", "cp", "tp")` — tells GPUs which slice of training text to load.
     - `dense_mesh`: `("pp", "dp_replicate", "fsdp", "tp")` where `fsdp = dp_shard * cp` — tells dense layers how to split weights and data.
     - `sparse_mesh`: `("pp", "dp_replicate", "efsdp", "ep", "etp")` where `dp_shard * cp * tp = efsdp * ep * etp` — lets expert layers borrow GPUs from context and tensor groups.
   - Any axis of size `1` uses a no-op `"fake"` group (`_mesh_exist`, lines 58–80), except `fsdp` (kept real so mixed-precision rules still run) and `efsdp` (kept real whenever `ep > 1`).
2. **Global Metrics, Random Seeds, Timeouts, and Gradient Clipping (`utils.py`):**
   - `_dist_reduce` (`lines 26–49`): Uses PyTorch functional collectives (`funcol.all_reduce`) to compute `MAX`, `SUM`, or `AVG` of a scalar across a GPU group after converting sharded tensors to full values via `.full_tensor()`.
   - `set_determinism` (`lines 82–146`): Sends GPU 0's random seed to all GPUs and adds an offset along `distinct_seed_mesh_dims` (default `["pp"]`) so GPUs running the same layer share identical random dropout patterns while different pipeline stages stay independent.
   - `set_pg_timeouts` (`lines 211–232`): Runs `torch.distributed.barrier(...)` and `device_module.synchronize()` *before* tightening network timeouts, so fast GPUs do not time out while slower GPUs are still starting up.
   - `clip_grad_norm_` (`lines 236–375`): Computes local gradient sizes on sharded weights (`DTensor` / `_NormPartial`), converts them to full numbers, and explicitly runs `dist.all_reduce` across the pipeline GPU group (`pp_mesh`). When Expert Parallelism is active, it separates expert weights (`ep_params`) from non-expert weights (`non_ep_params`) so pipeline stages that have no experts do not double-count or miss terms in the global norm.

---

## 3. Three-Lens Reality Check & Gap Diagnosis

| Lens | Verified Finding |
| :--- | :--- |
| **Academia** | Reverse-mode differentiation computes weight gradients $\nabla_W L = X^T \nabla_Y L$ and input gradients $\nabla_X L = \nabla_Y L W^T$. Whenever multiple GPUs share the same weight $W$, their local partial gradients must be summed to match single-GPU math. |
| **Industrial Research Labs** | Splitting `AllReduce` into `ReduceScatter` + `AllGather` (each moving $\frac{P-1}{P} M$ bytes per GPU) allows sharded training to overlap sending gradients with computing the next layer. |
| **Industry Production** | Large clusters put fast-switching collectives (`TP`, `CP`, `FSDP`) over high-speed intra-node links (NVLink) and slower point-to-point or cross-node reductions (`PP`, `DP`) over inter-node cables (InfiniBand/RoCE), guarded by startup barriers (`set_pg_timeouts`) and cross-stage norm sums (`clip_grad_norm_`). |
| **Gap Diagnosis** | Treating multi-GPU training as "single-GPU math plus one sync at the end" breaks whenever weights are split across multiple axes. Forgetting one cross-group reduction—such as omitting the pipeline reduction in gradient clipping—causes Stage 0 and Stage 1 to scale updates by different factors (`0.8333` vs `0.625` instead of global `0.5`). |

---

## 4. Falsifiable Disproof Test

Run a 2-stage pipeline where Stage 0 has local gradient norm `3.0` and Stage 1 has local gradient norm `4.0` (global norm `5.0`, max allowed norm `2.5`, true global clip factor `0.5`). Remove the cross-pipeline `all_reduce` in `clip_grad_norm_`. Stage 0 will scale by `2.5 / 3.0 = 0.8333` and Stage 1 by `2.5 / 4.0 = 0.625` (a `0.3333` mismatch), proving that omitting the missing cross-stage information breaks mathematical equivalence.
