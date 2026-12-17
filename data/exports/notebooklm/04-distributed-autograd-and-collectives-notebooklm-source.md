# umar-jamil-distributed-training-concepts-research — Distributed Autograd, Process Groups & Collectives

# Deep Survey 04: Distributed Autograd, Process Groups & Collectives

- **Slug:** `04-distributed-autograd-and-collectives`
- **Primary Local Sources:**
  - `raw-material/torchfeather/torchfeather/distributed/utils.py` (SHA-256: `2452f3afdec161e1d5b2520c5c94ba774a407033f357e64e693cfb2b1164ab65`)
  - `raw-material/torchfeather/torchfeather/distributed/parallel_dims.py` (lines 11–269: `ParallelDims`, `build_mesh`, `unflatten_mesh`)
- **Fundamental Limit:** `information`
- **Cross-Course & Lesson Connections:**
  - `cmu-10714-deep-learning-systems-concepts-research`: `reverse-mode-autodiff-cost`
  - `stanford-cs149-parallel-computing-concepts-research`: `communication-to-computation-surface-volume`

---

## 1. Verified Local Implementation Details (`torchfeather`)

1. **Process Group & Orthogonal Mesh Construction (`parallel_dims.py` lines 69–148):**
   - `ParallelDims.build_mesh()` initializes a 1D `world` mesh and unflattens it into orthogonal logical views:
     - `dataloading_mesh`: `("pp", "batch", "cp", "tp")`
     - `dense_mesh`: `("pp", "dp_replicate", "fsdp", "tp")` where `fsdp = dp_shard * cp`
     - `sparse_mesh`: `("pp", "dp_replicate", "efsdp", "ep", "etp")` where `dp_shard * cp * tp = efsdp * ep * etp`
   - Dimensions of degree 1 use `"fake"` backend overrides (`_mesh_exist`, lines 58–80), except `fsdp` (always real so `fully_shard()` can apply `MixedPrecisionPolicy`) and `efsdp` (always real when `ep > 1`).
2. **Distributed Reductions & Cross-Mesh Synchronization (`utils.py` lines 26–80, 211–375):**
   - `_dist_reduce` (`lines 26–49`) uses `torch.distributed._functional_collectives` (`funcol.all_reduce`) to reduce scalar metrics (`MAX`, `SUM`, `AVG`) across a `DeviceMesh` (and optional `extra_pg`) after unwrapping `DTensor` via `.full_tensor()`.
   - `set_determinism` (`lines 82–146`) broadcasts rank 0's RNG seed across the world and applies unique rank offsets across `distinct_seed_mesh_dims` (default `["pp"]`) so SPMD ranks share dropout masks while pipeline stages remain independent.
   - `set_pg_timeouts` (`lines 211–232`) executes `torch.distributed.barrier(...)` and `device_module.synchronize()` *before* shrinking process-group timeouts, preventing fast ranks from issuing collectives under a shorter timeout while slow ranks are still initializing.
   - `clip_grad_norm_` (`lines 236–375`) computes local norms on `DTensor` gradients, converts `_NormPartial` to a full tensor, and explicitly runs `dist.all_reduce` across `pp_mesh` (splitting `ep_params` and `non_ep_params` when EP is active so pipeline stages without MoE layers do not miscompute the global norm).

---

## 2. Three-Lens Triangulation & Gap Diagnosis

| Lens | Core Signal |
| :--- | :--- |
| **Academia** | Reverse-mode autodiff computes $\nabla_W L = X^T \nabla_Y L$ and $\nabla_X L = \nabla_Y L W^T$, requiring forward activations $X$ to be saved (or recomputed) and local partial gradients to be summed across ranks that share the same parameter $W$. |
| **Industrial Research Labs** | Ring/tree collectives decompose `AllReduce` of $M$ bytes across $P$ ranks into `ReduceScatter` + `AllGather`, each transferring $\frac{P-1}{P} M$ bytes per rank—allowing FSDP to overlap `AllGather` (weights) and `ReduceScatter` (gradients) directly with compute. |
| **Industry Production** | Multi-node clusters pair fast intra-node NVLink (for `TP`, `CP`, `FSDP` `AllGather`/`ReduceScatter`) with slower inter-node InfiniBand/RoCE (for `PP` point-to-point and `DP` `AllReduce`), plus careful timeout barriers (`set_pg_timeouts`) and cross-mesh norm reductions (`clip_grad_norm_`) to avoid silent divergence or hang. |
| **Gap Diagnosis** | Treating distributed autograd as "single-GPU autograd plus a magic sync at the end" breaks whenever parameters are sharded across multiple axes (`fsdp`, `ep`, `pp`): forgetting a single mesh reduction (like `pp_mesh` in gradient clipping) produces wrong global norms and silent training instability. |

---

## 3. First-Principles Mechanism & Fundamental Limit

- **Fundamental Limit:** `information` — each rank only observes a shard of the batch, sequence, or model; exact gradient updates and global norms require exchanging missing partial information across ranks without losing mathematical equivalence.
- **Collective Traffic Formula:** On $P$ ranks with payload $M$ bytes, naive `AllReduce` via `ReduceScatter` + `AllGather` moves $2 \frac{P-1}{P} M$ bytes per rank, whereas `AllToAll` (for token/expert dispatch) moves $\frac{P-1}{P} M$ bytes per rank under uniform routing.
- **Disproof Test:** Omit the `pp_mesh` `all_reduce` in `clip_grad_norm_` across a 2-stage pipeline with different gradient magnitudes on stage 0 vs stage 1; the resulting clipped step scales each stage by a different effective norm, proving that missing cross-mesh information breaks global optimization equivalence.

---

# Distributed Autograd, Process Groups & Collectives

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** split, share, sum, keep, check

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** How can dozens of separate chips train one shared model and get the exact same update as a single giant chip?

Each chip sees only its own split of the data or layers, so no single chip knows the full update on its own. To learn, each chip must keep its forward answers until the backward pass, then share and sum its partial updates with the other chips. A final check across every group makes sure all chips agree on the same step size and random seeds. That equivalence breaks if even one group is left out of the sum.

## 5-Rung Why-Ladder (Fundamental Limit: `information`)
1. **What changed:** Added orthogonal DeviceMesh process groups (ParallelDims) with collective reductions (_dist_reduce), synchronized timeout barriers (set_pg_timeouts), and cross-mesh gradient norm clipping (clip_grad_norm_).
2. **Why it helps:** Decomposing AllReduce into ReduceScatter + AllGather and reducing partial norms across pp_mesh and ep_params ensures every rank reconstructs exact global gradients and identical clipping scales without redundant traffic.
3. **Why that matters:** Each rank only holds local activations and partial gradients; missing cross-rank information causes divergent weights or wrong global gradient norms.
4. **Simple picture:** Four accountants each tally one quarter of a company's receipts; they must sum their four subtotals and agree on the total budget before anyone signs a check.
5. **What would disprove it:** Skip the pp_mesh all_reduce inside clip_grad_norm_ across a 2-stage pipeline with unbalanced layer norms; if the resulting parameter updates match single-GPU training, cross-mesh information exchange was unnecessary.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** A team of editors each proofreading different chapters of a book, then pooling their word-count totals and style corrections before printing.
- **Where the analogy breaks:** In distributed training, each rank also has to retain intermediate forward activations in memory for reverse-mode autodiff, and collectives like AllReduce = ReduceScatter + AllGather must overlap with compute.
- **Boundary / counterexample:** Collectives assume all ranks in a process group reach the same collective in the same order; mismatched control flow or asymmetric timeouts without a barrier cause distributed deadlocks.
- **Transfer puzzle:** Two bank branches count cash independently at closing time, and each branch caps its own total at $10,000 before reporting to headquarters. *Why does capping locally give a different answer than summing first and capping the company total, and what step fixes it?*
  - *Strong answer:* Explains that local clipping/capping loses information about the other branch's magnitude, and a global sum (AllReduce) before scaling restores exact equivalence.
  - *Common misconception:* Assumes clipping each rank's local gradient independently is mathematically identical to global gradient clipping.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **Reverse-Mode Autodiff** (computing parameter and input gradients backward using saved forward activations), **AllReduce (ReduceScatter + AllGather)** (summing partial vectors across P ranks and distributing the result in 2*(P-1)/P*M traffic), **DeviceMesh** (structured multi-dimensional grid mapping each parallelism axis to hardware process groups)
- **Source:** `raw-material/torchfeather/torchfeather/distributed/utils.py` (SHA-256: `2452f3afdec161e1…`)
- **What proof does not establish:** utils.py and parallel_dims.py implement exact PyTorch DTensor mesh construction, determinism, timeout barriers, and EP/PP-aware gradient norm clipping, but require a multi-rank runtime to measure actual NVLink vs. InfiniBand latency.
