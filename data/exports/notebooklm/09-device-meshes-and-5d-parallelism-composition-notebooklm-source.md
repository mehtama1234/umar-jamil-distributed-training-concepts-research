# umar-jamil-distributed-training-concepts-research — Device Meshes & Multi-Dimensional Parallelism Composition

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
4. **Simple picture:** Sixty-four GPUs are indexed by box and slot so frequent per-layer syncs travel only across short intra-box wires, while infrequent stage and batch-end syncs cross inter-box cables.
5. **What would disprove it:** If placing tensor parallelism across slow inter-node links or using a sequence length not divisible by tp * 2 * cp ran at the same speed without shape or collective errors, topology alignment and divisibility boundaries would not matter.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** A 64-GPU cluster maps 8-way width and sequence splits onto fast intra-box wires while placing 2-way stage handoffs and data-copy syncs onto slower inter-box cables, keeping both standard and specialist layer products equal to 64.
- **Where the analogy breaks:** This simplified grid layout omits that sequence length must be an exact multiple of tp * 2 * cp and that specialist layers re-map the same 64 GPUs into an independent (efsdp, ep, etp) view.
- **Boundary / counterexample:** Breaks whenever world_size, attention head count, or sequence length violates exact divisibility, or when efsdp_degree exceeds local experts without switching FSDP sharding from dim 0 to dim 1.
- **Transfer puzzle:** A warehouse team of 16 packers splits orders by aisle (2), shelf (2), and bin (4), with each bin worker needing an even pair of items per box. *What happens if an order arrives with 10 items instead of a multiple of 16, or if bin partners are placed in separate buildings?*
  - *Strong answer:* Predicts both failures: 10 items violate the exact divisibility boundary leaving uneven or crashed splits, and placing high-frequency bin partners across buildings forces heavy chatter over slow links.
  - *Common misconception:* Assumes the system automatically pads arbitrary remainders or that all network links have the same cost regardless of mesh axis order.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **DeviceMesh (ParallelDims)** (The coordinate grid mapping physical ranks onto orthogonal parallelism axes.), **5D Parallelism (PP, DP_replicate, DP_shard/FSDP, CP, TP + EP/ETP)** (Splitting layers, batches, weights, sequences, and experts simultaneously along five axes.), **seq_len_divisor (tp * 2 * cp)** (The exact match requirement preventing ragged token slices across sequence and context parallel ranks.)
- **Source:** `raw-material/torchfeather/torchfeather/distributed/parallel_dims.py` (SHA-256: `a8b0e849fd9c669e…`)
- **What proof does not establish:** Does not benchmark physical NVLink vs InfiniBand throughput numbers on a live multi-node cluster; establishes exact mesh construction, borrowing invariants, and divisibility guards.
