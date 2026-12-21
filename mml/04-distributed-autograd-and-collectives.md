# Distributed Autograd, Process Groups & Collectives

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** split, share, sum, keep, check

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** How can dozens of separate chips train one shared model and get the exact same update as a single giant chip?

Each chip sees only its own split of the data or layers, so no single chip knows the full update on its own. To learn, each chip must keep its forward answers until the backward pass, then share and sum its partial updates with the other chips. A final check across every group makes sure all chips agree on the same step size and random seeds. That equivalence breaks if even one group is left out of the sum.

## 5-Rung Why-Ladder (Fundamental Limit: `information`)
1. **What changed:** Added orthogonal DeviceMesh process groups (ParallelDims) with collective reductions (_dist_reduce), synchronized timeout barriers (set_pg_timeouts), and cross-mesh gradient norm clipping (clip_grad_norm_).
2. **Why it helps:** Decomposing AllReduce into ReduceScatter + AllGather and reducing partial norms across pp_mesh and ep_params ensures every rank reconstructs exact global gradients and identical clipping scales without redundant traffic.
3. **Why that matters:** Each rank only holds local activations and partial gradients; missing cross-rank information causes divergent weights or wrong global gradient norms.
4. **Simple picture:** Four GPUs each compute a partial update on their own slice of data, sum those slices into one shared total, and apply the exact same global scaling factor so their weights never drift apart.
5. **What would disprove it:** Skip the pp_mesh all_reduce inside clip_grad_norm_ across a 2-stage pipeline with unbalanced layer norms; if the resulting parameter updates match single-GPU training, cross-mesh information exchange was unnecessary.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** Four GPUs each run one quarter of a training batch, hold their forward answers until the backward pass, sum their partial weight updates together, and compute one shared step-size scale across all stages.
- **Where the analogy breaks:** This simplified picture omits that each GPU must also overlap collective sums with layer math and agree on identical random seeds and timeout barriers across every orthogonal process group.
- **Boundary / counterexample:** Collectives assume all ranks in a process group reach the same collective in the same order; mismatched control flow or asymmetric timeouts without a barrier cause distributed deadlocks.
- **Transfer puzzle:** Two bank branches count cash independently at closing time, and each branch caps its own total at $10,000 before reporting to headquarters. *Why does capping locally give a different answer than summing first and capping the company total, and what step fixes it?*
  - *Strong answer:* Explains that local clipping/capping loses information about the other branch's magnitude, and a global sum (AllReduce) before scaling restores exact equivalence.
  - *Common misconception:* Assumes clipping each rank's local gradient independently is mathematically identical to global gradient clipping.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **Reverse-Mode Autodiff** (computing parameter and input gradients backward using saved forward activations), **AllReduce (ReduceScatter + AllGather)** (summing partial vectors across P ranks and distributing the result in 2*(P-1)/P*M traffic), **DeviceMesh** (structured multi-dimensional grid mapping each parallelism axis to hardware process groups)
- **Source:** `raw-material/torchfeather/torchfeather/distributed/utils.py` (SHA-256: `2452f3afdec161e1…`)
- **What proof does not establish:** utils.py and parallel_dims.py implement exact PyTorch DTensor mesh construction, determinism, timeout barriers, and EP/PP-aware gradient norm clipping, but require a multi-rank runtime to measure actual NVLink vs. InfiniBand latency.
