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
