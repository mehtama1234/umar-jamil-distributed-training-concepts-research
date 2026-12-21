# Data Parallelism, FSDP & HSDP Sharding

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** split, share, box, fetch, fast, link

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** How can a cluster of GPUs train a model that is too big for any single chip's memory, without spending all their time passing weights over slow cables?

Each GPU keeps only a small split of the model in its own memory and borrows missing pieces right before each layer runs. Once that step ends, it drops the borrowed pieces and shares only its updates. When the link between boxes is slow, you split weights only inside each fast box and keep full copies across boxes.

## 5-Rung Why-Ladder (Fundamental Limit: `waiting_or_movement`)
1. **What changed:** Instead of every GPU storing a full copy of parameters, gradients, and optimizer states, FSDP shards them across ranks, gathers weights right before each layer runs, and scatters summed gradients right after backward; HSDP restricts this sharding to fast intra-node links and replicates across nodes.
2. **Why it helps:** Sharding cuts static memory per GPU by the shard group size, while keeping sharded gathers inside fast NVLink islands avoids waiting on slow inter-node network links during every layer.
3. **Why that matters:** Removes the single-GPU memory wall while bounding the network waiting time caused by moving full layer weights across slow inter-node fabrics.
4. **Simple picture:** Eight GPUs in one box each store one-eighth of the model weights, pull a neighbor's piece across fast local wires just before each layer runs, and drop it right after so memory stays 8x smaller without crossing slow box cables.
5. **What would disprove it:** If you run full FSDP across slow inter-node Ethernet on a model that already fits in one node's memory, step time will worsen compared to HSDP or DDP because inter-node AllGather waiting exceeds compute time.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** Eight GPUs inside one server box split a 112 GB model into 14 GB per chip and swap layers over fast 900 GB/s intra-box wires, while separate boxes keep independent copies and sync updates once per step over slower 50 GB/s cables.
- **Where the analogy breaks:** In real training, each GPU does not merely read weights; it must also run backward math, reduce-scatter gradients, and update its owned optimizer state, and pipeline microbatching may hold gathered weights across microbatches.
- **Boundary / counterexample:** If the model is small enough that 16*Psi fits in single-GPU HBM, or if batch size is too small to overlap AllGather with compute, DDP is faster than FSDP because it communicates only once per step instead of before every layer.
- **Transfer puzzle:** A team scales training from 1 node (8 GPUs on NVLink) to 8 nodes (64 GPUs on InfiniBand) using pure 64-way FSDP, and sees GPU utilization drop from 52% to 18%. *Why did utilization collapse, and what mesh change fixes it without running out of memory?*
  - *Strong answer:* Identifies that 64-way FSDP sends per-layer AllGather/ReduceScatter traffic over slow inter-node InfiniBand, causing waiting_or_movement stalls; switches to HSDP (8-way FSDP intra-node on NVLink, 8-way DP replicate inter-node).
  - *Common misconception:* Assumes adding more GPUs with pure FSDP always speeds up training or that increasing batch size alone eliminates inter-node AllGather latency.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **DDP (Distributed Data Parallel)** (every worker keeps a full copy on their desk and averages updates once per step), **FSDP (Fully Sharded Data Parallel / ZeRO-3)** (workers split weights, gradients, and optimizer states, fetching pieces just in time), **HSDP (Hybrid Sharded Data Parallel)** (split inside a fast room (intra-node NVLink) and copy across rooms (inter-node DP)), **AllGather / ReduceScatter** (collectives that borrow missing splits before a step and return summed updates after), **Selective Activation Checkpointing (SAC)** (discarding cheap intermediate results and recomputing them during backward to save desk space)
- **Source:** `raw-material/torchfeather/torchfeather/distributed/model_parallel.py` (SHA-256: `9c9d69635aaa7b61…`)
- **What proof does not establish:** model_parallel.py defines the FSDP2, DDP, MoE-EFSDP, and prefetching configuration in torchfeather; it does not contain hardware benchmark numbers on multi-node InfiniBand clusters.
