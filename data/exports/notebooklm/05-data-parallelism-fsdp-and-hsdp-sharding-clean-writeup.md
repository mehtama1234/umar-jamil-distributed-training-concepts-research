# Data Parallelism, FSDP & HSDP Sharding — Clean Companion Writeup

> **Domain:** `umar-jamil-distributed-training-concepts-research` · **Fundamental Limit:** `waiting_or_movement` · **Status:** `draft_awaiting_meaning_review`

## 1. Plain-Language Takeaway
**Puzzle:** How can a cluster of GPUs train a model that is too big for any single chip's memory, without spending all their time passing weights over slow cables?

Each GPU keeps only a small split of the model in its own memory and borrows missing pieces right before each layer runs. Once that step ends, it drops the borrowed pieces and shares only its updates. When the link between boxes is slow, you split weights only inside each fast box and keep full copies across boxes.

## 2. 5-Rung Why-Ladder
1. **What changed:** Instead of every GPU storing a full copy of parameters, gradients, and optimizer states, FSDP shards them across ranks, gathers weights right before each layer runs, and scatters summed gradients right after backward; HSDP restricts this sharding to fast intra-node links and replicates across nodes.
2. **Why it helps:** Sharding cuts static memory per GPU by the shard group size, while keeping sharded gathers inside fast NVLink islands avoids waiting on slow inter-node network links during every layer.
3. **Why that matters:** Removes the single-GPU memory wall while bounding the network waiting time caused by moving full layer weights across slow inter-node fabrics.
4. **Simple picture:** Eight GPUs in one box each store one-eighth of the model weights, pull a neighbor's piece across fast local wires just before each layer runs, and drop it right after so memory stays 8x smaller without crossing slow box cables.
5. **What would disprove it:** If you run full FSDP across slow inter-node Ethernet on a model that already fits in one node's memory, step time will worsen compared to HSDP or DDP because inter-node AllGather waiting exceeds compute time.

## 3. Analogy & Where It Breaks
- **Familiar example:** Eight GPUs inside one server box split a 112 GB model into 14 GB per chip and swap layers over fast 900 GB/s intra-box wires, while separate boxes keep independent copies and sync updates once per step over slower 50 GB/s cables.
- **Where it breaks:** In real training, each GPU does not merely read weights; it must also run backward math, reduce-scatter gradients, and update its owned optimizer state, and pipeline microbatching may hold gathered weights across microbatches.

## 4. Active-Recall Transfer Check
- **Scenario:** A team scales training from 1 node (8 GPUs on NVLink) to 8 nodes (64 GPUs on InfiniBand) using pure 64-way FSDP, and sees GPU utilization drop from 52% to 18%.
- **Question:** *Why did utilization collapse, and what mesh change fixes it without running out of memory?*
- **Strong answer:** Identifies that 64-way FSDP sends per-layer AllGather/ReduceScatter traffic over slow inter-node InfiniBand, causing waiting_or_movement stalls; switches to HSDP (8-way FSDP intra-node on NVLink, 8-way DP replicate inter-node).
- **Common misconception:** Assumes adding more GPUs with pure FSDP always speeds up training or that increasing batch size alone eliminates inter-node AllGather latency.
