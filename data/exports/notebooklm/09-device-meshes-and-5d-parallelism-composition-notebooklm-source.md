# umar-jamil-distributed-training-concepts-research — Device Meshes & Multi-Dimensional Parallelism Composition

# Deep Survey 09: Device Meshes & Multi-Dimensional Parallelism Composition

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

## 1. First-Principles Problem & Topology Constraints

Scaling a transformer across hundreds or thousands of GPUs requires composing multiple parallelism axes simultaneously: Pipeline Parallelism (`pp`), Data Parallelism replication (`dp_replicate`), Data Parallelism sharding / FSDP (`dp_shard`), Context Parallelism (`cp`), Tensor Parallelism (`tp`), Expert Parallelism (`ep`), and Expert Tensor Parallelism (`etp`).

In `raw-material/torchfeather/torchfeather/distributed/parallel_dims.py`, `ParallelDims` enforces strict divisibility and product invariants over a flat `world_size`:

1. **Global Product Invariant:**
   `dp_replicate * dp_shard * cp * tp * pp == world_size`
   (If `dp_shard == -1`, it is inferred as `world_size // (dp_replicate * cp * tp * pp)`.)
2. **Sequence Length Divisibility Boundary (`seq_len_divisor`):**
   `seq_len % (tp * cp * 2) == 0` (enforced in `parallelize_deepseekv3` in `parallelize.py`), because Sequence Parallelism shards along `seq_len` by `tp` and Context Parallelism with load balancing splits sequences into `2 * cp` chunks.
3. **Attention Head Divisibility Boundary:**
   `n_heads % tp == 0` (enforced in `parallelize_deepseekv3`), preventing ragged head shards across TP ranks.
4. **Sparse MoE Mesh Borrowing Invariant (when `ep > 1`):**
   `etp` must equal either `tp` or `1`:
   - If `etp == tp`: `ep % cp == 0` and `(dp_shard * cp) % ep == 0` (EP borrows all `cp` and part of `dp_shard`).
   - If `etp == 1`: `ep % (cp * tp) == 0` and `(dp_shard * cp * tp) % ep == 0` (EP borrows all `cp`, all `tp`, and part of `dp_shard`).

---

## 2. Orthogonal DeviceMesh Views in `ParallelDims.build_mesh()`

Rather than building ad-hoc `ProcessGroup` lists, `ParallelDims.build_mesh()` initializes a 1D `"world"` `DeviceMesh` and unflattens it into **four synchronized multi-dimensional views** over the exact same physical ranks:

| Mesh View | Axes & Degrees | Purpose |
| :--- | :--- | :--- |
| `dataloading_mesh` | `("pp", "batch", "cp", "tp")` where `batch = dp_replicate * dp_shard` | Ensures ranks with identical `(batch, cp)` coordinates load identical data batches, while `loss_mesh` flattens `("batch", "cp")` for global valid-token and loss reductions. |
| `dense_mesh` | `("pp", "dp_replicate", "fsdp", "tp")` where `fsdp = dp_shard * cp` | Maps FSDP (`fully_shard`) across `fsdp = dp_shard * cp` (or HSDP across `["dp_replicate", "fsdp"]`) so context-parallel ranks also shard parameters. |
| `sparse_mesh` | `("pp", "dp_replicate", "efsdp", "ep", "etp")` where `efsdp = (dp_shard * cp * tp) // (etp * ep)` | Allows MoE experts to borrow parallelism degrees from `dp_shard`, `cp`, and `tp` while keeping `dp_shard * cp * tp == efsdp * ep * etp`. |

Axes of size `1` are overridden with `"fake"` backend (except `"fsdp"`, which is always kept real so `fully_shard()` can apply `MixedPrecisionPolicy` even at degree 1, and `"efsdp"` whenever `ep > 1`).

---

## 3. SOTA 5D DeviceMesh Topology Mapping & Application Order

In `parallelize.py` (`parallelize_deepseekv3`) and `model_parallel.py` (`apply_fsdp`), parallelism is applied in a strict compositional order so inner collectives align with faster intra-node interconnects (NVLink) and outer collectives align with inter-node fabrics (InfiniBand/RoCE):

1. **Non-MoE Tensor Parallelism + Sequence Parallelism (`apply_non_moe_tp`):**
   Applied on `tp_mesh` (innermost dimension, fastest intra-node links). Norms (`attention_norm`, `ffn_norm`, `norm`) use `SequenceParallel()`, attention projections use `ColwiseParallel` / `RowwiseParallel`, and MLA latent projections (`wkv_a`, `wq_a`, `kv_norm`, `q_norm`) use `NoParallel(use_local_output=False)` because they are not per-head.
2. **MoE Expert Parallelism / ETP (`apply_moe_ep_tp`):**
   Applied on `ep_mesh` or `["ep", "etp"]` (plus `ReordererSequenceParallel` on `tp_mesh` when `etp_enabled=False`).
3. **Activation Checkpointing & `torch.compile`:**
   Applied per `TransformerBlock` (with `fullgraph=False` on MoE blocks due to dynamic token counts).
4. **FSDP / HSDP (`apply_fsdp`):**
   - Dense modules and non-routed MoE components (`router`, `shared_experts`) shard over `dp_mesh` (`["dp_replicate", "fsdp"]` for HSDP or `"fsdp"`).
   - Routed `GroupedExperts` shard over `dp_replicate_efsdp_mesh` (`["dp_replicate", "efsdp"]` or `"efsdp"`). When `efsdp_degree > num_local_experts`, `model_parallel.py` shards along dim 1 instead of dim 0 so no EFSDP rank receives an empty shard.
   - When `pp_enabled=True`, `reshard_after_forward` defaults to `False` to avoid expensive per-microbatch `AllGather` collectives.

---

## 4. 3-Lens Triangulation

- **Academia:** Multi-dimensional parallelism is a constrained tensor-factorization and graph-partitioning problem where divisibility, collective group alignment, and activation/weight memory budgets form hard boundary conditions.
- **Industrial Lab:** 5D `DeviceMesh` composition (`PP x DP_replicate x DP_shard x CP x TP` with `EP/ETP` borrowing) lets frontier models (e.g., DeepSeek-V3) scale sparse MoE + dense attention without duplicating weights or wasting ranks.
- **Industry Production:** Misaligned mesh ordering (e.g., placing `TP` across InfiniBand instead of NVLink, or forgetting `seq_len % (2 * cp * tp) == 0`) causes immediate collective stalls, ragged-tensor crashes, or 5–10x step-time regressions.

---

# Device Meshes & Multi-Dimensional Parallelism Composition

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** grid, slice, fast, slow, match

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** How can a team of workers split a huge job along five different directions at once without leaving anyone idle or mismatching their shared notes?

You arrange all workers on a single grid so each direction uses the right speed of wire. Fast local links carry heavy slice chatter, while slow outer links carry rare summary notes. This works only if every worker count and task size divides cleanly to match the grid.

## 5-Rung Why-Ladder (Fundamental Limit: `boundary_constraint`)
1. **What changed:** ParallelDims builds one flat world grid and unflatten-maps it into four synchronized multi-dimensional DeviceMesh views (dataloading, loss, dense, and sparse) with strict divisibility checks.
2. **Why it helps:** Each collective operation stays on its own orthogonal axis, placing heavy tensor-slice traffic on fast intra-node links and rare gradient or stage handoffs on slower inter-node links while sharing ranks safely.
3. **Why that matters:** Removes the boundary constraint where mismatched group sizes, ragged sequence splits, or cross-node tensor collectives stall or crash multi-GPU runs.
4. **Simple picture:** A factory floor where desks are numbered by aisle, table, and seat so neighbors pass heavy parts across the table while supervisors only walk between aisles once per shift.
5. **What would disprove it:** If placing tensor parallelism across slow inter-node links or using a sequence length not divisible by tp * 2 * cp ran at the same speed without shape or collective errors, topology alignment and divisibility boundaries would not matter.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** A kitchen brigade organizing cooks by station, shift, and dish so two cooks sharing one cutting board talk constantly while the head chef only checks in between courses.
- **Where the analogy breaks:** Cooks can improvise when an odd number of carrots arrives, whereas distributed tensor kernels require exact integer divisibility across every mesh axis.
- **Boundary / counterexample:** Breaks whenever world_size, attention head count, or sequence length violates exact divisibility, or when efsdp_degree exceeds local experts without switching FSDP sharding from dim 0 to dim 1.
- **Transfer puzzle:** A warehouse team of 16 packers splits orders by aisle (2), shelf (2), and bin (4), with each bin worker needing an even pair of items per box. *What happens if an order arrives with 10 items instead of a multiple of 16, or if bin partners are placed in separate buildings?*
  - *Strong answer:* Predicts both failures: 10 items violate the exact divisibility boundary leaving uneven or crashed splits, and placing high-frequency bin partners across buildings forces heavy chatter over slow links.
  - *Common misconception:* Assumes the system automatically pads arbitrary remainders or that all network links have the same cost regardless of mesh axis order.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **DeviceMesh (ParallelDims)** (The coordinate grid mapping physical ranks onto orthogonal parallelism axes.), **5D Parallelism (PP, DP_replicate, DP_shard/FSDP, CP, TP + EP/ETP)** (Splitting layers, batches, weights, sequences, and experts simultaneously along five axes.), **seq_len_divisor (tp * 2 * cp)** (The exact match requirement preventing ragged token slices across sequence and context parallel ranks.)
- **Source:** `raw-material/torchfeather/torchfeather/distributed/parallel_dims.py` (SHA-256: `a8b0e849fd9c669e…`)
- **What proof does not establish:** Does not benchmark physical NVLink vs InfiniBand throughput numbers on a live multi-node cluster; establishes exact mesh construction, borrowing invariants, and divisibility guards.
