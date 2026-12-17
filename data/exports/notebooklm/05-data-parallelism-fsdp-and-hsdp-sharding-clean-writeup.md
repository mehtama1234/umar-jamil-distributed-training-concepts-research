# Data Parallelism, FSDP & HSDP Sharding — Clean Companion Writeup

> **Domain:** `umar-jamil-distributed-training-concepts-research` · **Fundamental Limit:** `waiting_or_movement` · **Status:** `draft_awaiting_meaning_review`

## 1. Plain-Language Takeaway
**Puzzle:** How can a team of workers train a model that is too big for any single worker's desk, without spending all their time passing parts back and forth?

Each worker keeps only a small split of the model on their desk and borrows missing pieces right before each step. Once that step ends, they drop the borrowed pieces and share only their updates. If the link between desks is slow, you only split inside a fast room and keep full copies across rooms.

## 2. 5-Rung Why-Ladder
1. **What changed:** Instead of every GPU storing a full copy of parameters, gradients, and optimizer states, FSDP shards them across ranks, gathers weights right before each layer runs, and scatters summed gradients right after backward; HSDP restricts this sharding to fast intra-node links and replicates across nodes.
2. **Why it helps:** Sharding cuts static memory per GPU by the shard group size, while keeping sharded gathers inside fast NVLink islands avoids waiting on slow inter-node network links during every layer.
3. **Why that matters:** Removes the single-GPU memory wall while bounding the network waiting time caused by moving full layer weights across slow inter-node fabrics.
4. **Simple picture:** Eight cooks share one giant recipe binder by each holding one chapter at their station, grabbing a neighbor's chapter across the counter only when cooking that dish, and returning it right after.
5. **What would disprove it:** If you run full FSDP across slow inter-node Ethernet on a model that already fits in one node's memory, step time will worsen compared to HSDP or DDP because inter-node AllGather waiting exceeds compute time.

## 3. Analogy & Where It Breaks
- **Familiar example:** A warehouse crew splits a heavy parts catalog across eight tablets on the same fast local Wi-Fi, pulling a page only when scanning that aisle, while two separate buildings keep independent copies of the catalog and sync totals once per shift.
- **Where it breaks:** In a warehouse, reading a catalog page does not change the page; in training, each GPU must also compute, reduce-scatter, and apply optimizer updates to its owned shard, and pipeline microbatching may require keeping gathered weights resident across microbatches.

## 4. Active-Recall Transfer Check
- **Scenario:** A team scales training from 1 node (8 GPUs on NVLink) to 8 nodes (64 GPUs on InfiniBand) using pure 64-way FSDP, and sees GPU utilization drop from 52% to 18%.
- **Question:** *Why did utilization collapse, and what mesh change fixes it without running out of memory?*
- **Strong answer:** Identifies that 64-way FSDP sends per-layer AllGather/ReduceScatter traffic over slow inter-node InfiniBand, causing waiting_or_movement stalls; switches to HSDP (8-way FSDP intra-node on NVLink, 8-way DP replicate inter-node).
- **Common misconception:** Assumes adding more GPUs with pure FSDP always speeds up training or that increasing batch size alone eliminates inter-node AllGather latency.
