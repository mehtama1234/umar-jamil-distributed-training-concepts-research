# umar-jamil-distributed-training-concepts-research — Data Parallelism, FSDP & HSDP Sharding

# Deep Survey 05: Data Parallelism, FSDP & HSDP Sharding

- **Slug:** `05-data-parallelism-fsdp-and-hsdp-sharding`
- **Fundamental Limit:** `waiting_or_movement`
- **Primary Local Sources:**
  - `raw-material/torchfeather/torchfeather/distributed/model_parallel.py`
  - `raw-material/torchfeather/torchfeather/distributed/activation_checkpoint.py`
- **Cross-Course & Lesson Connections:**
  - `mit-65940-efficient-ai-concepts-research`: `distributed-training-and-zero-fsdp`
  - `stanford-cs336-lm-from-scratch-concepts-research`: `sharded-parallelism-and-distributed-scaling`
  - `cmu-10714-deep-learning-systems-concepts-research`: `activation-checkpointing-tradeoff`

---

## 1. First-Principles Problem: Why Replication Breaks Before Compute Does

In standard Distributed Data Parallelism (DDP), every rank holds a full replica of model parameters $\Psi$, gradients, and optimizer states. In mixed-precision AdamW training (FP16/BF16 parameters and gradients plus FP32 master weights, momentum, and variance), static state consumes roughly $16\Psi$ bytes per GPU. Once $\Psi$ exceeds single-GPU HBM capacity, training cannot start—not because the GPUs lack FLOPs, but because **memory capacity and data movement** (`waiting_or_movement`) force the cluster to either shrink batch size or shard state across ranks.

In `raw-material/torchfeather/torchfeather/distributed/model_parallel.py`, `apply_ddp` (lines 13–29) uses PyTorch's composable `replicate(model, device_mesh=dp_mesh, bucket_cap_mb=100)` and configures `torch._dynamo.config.optimize_ddp` (`"python_reducer_without_compiled_forward"` when `enable_compiled_autograd` is set, else `"ddp_optimizer"`). DDP communicates gradients once per backward pass via `AllReduce`, which is communication-light when the model fits in memory, but duplicates all $16\Psi$ bytes on every rank.

---

## 2. FSDP2 (`fully_shard`) & Communication-Memory Scheduling in `torchfeather`

`apply_fsdp` (`model_parallel.py`, lines 32–169) replaces full replication with PyTorch FSDP2 (`torch.distributed.fsdp.fully_shard`) and `MixedPrecisionPolicy(param_dtype=param_dtype, reduce_dtype=reduce_dtype, cast_forward_inputs=False)`. Instead of storing every parameter on every rank, FSDP shards parameters, gradients, and optimizer states across the `dp_mesh` and reconstructs weights on demand:

1. **Before Forward / Backward (`AllGather`):** Each rank gathers the missing parameter shards for the upcoming module.
2. **During Compute:** The full layer weight is temporarily materialized in HBM, used for matrix multiplication, and (optionally) freed immediately afterward.
3. **After Backward (`ReduceScatter`):** Gradients are reduced and scattered back so each rank keeps only its $1/N$ shard for the optimizer step.

### Resharding Policy & Pipeline Parallelism Interaction
`model_parallel.py` (lines 49–60) exposes `reshard_after_forward_policy` (`"always"`, `"never"`, `"default"`):
- Under `"default"`, `reshard_after_forward = not pp_enabled`. When Pipeline Parallelism (PP) is active, resharding after forward would force an extra, non-overlapped `AllGather` for every microbatch; keeping parameters unsharded across microbatches trades parameter memory for avoided collective waiting.
- For the final `[norm, output]` modules (lines 111–117), `reshard_after_forward` is only enabled when `reshard_after_forward_policy == "always"`, because backward begins immediately at the output layer and FSDP would otherwise prefetch those weights right after forward.
- `disable_fsdp_gradient_division` (lines 171–178) sets `module.set_gradient_divide_factor(1.0)` on every `FSDPModule` so loss scaling can be normalized manually by the global token count.

### MoE + Expert Parallelism + Explicit Prefetching
When Mixture-of-Experts (`moe_enabled`) is combined with Expert Parallelism (`ep_degree > 1`, lines 78–109), `moe.experts` is sharded on `dp_replicate_efsdp_mesh` instead of `dp_mesh`. If `efsdp_degree * ep_degree > moe.experts.num_experts`, `Shard(0)` (expert dimension) would leave some EFSDP ranks with empty shards, so `model_parallel.py` switches to `Shard(1)` (hidden dimension). Furthermore, because device-to-host (D2H) syncs in EP interfere with FSDP's implicit prefetching, lines 126–169 wire explicit `set_modules_to_forward_prefetch` and `set_modules_to_backward_prefetch` chains across transformer blocks.

---

## 3. HSDP (Hybrid Sharded Data Parallelism) & Activation Checkpointing

Pure FSDP across many nodes pushes `AllGather` and `ReduceScatter` collectives over slower inter-node InfiniBand/RoCE links, turning **waiting on network movement** into the dominant bottleneck. **HSDP** splits the data-parallel group into a 2D mesh `(dp_replicate, dp_shard)`:
- **Intra-node (`dp_shard`):** FSDP shards weights, gradients, and optimizer states over fast NVLink/NVSwitch.
- **Inter-node (`dp_replicate`):** Replicates the sharded group across nodes and synchronizes gradients once per step via `AllReduce`.

To fit large activations alongside sharded weights, `raw-material/torchfeather/torchfeather/distributed/activation_checkpoint.py` (`apply_ac`, lines 143–166) pairs FSDP with two Activation Checkpointing modes:
- **Full AC (`_apply_full_ac`):** Wraps each transformer block with `ptd_checkpoint_wrapper(..., preserve_rng_state=False)`, trading extra forward recomputation for minimal saved activation memory.
- **Selective AC (`_apply_layer_sac` / `_apply_op_sac`):** Either checkpoints every `N`-th layer (`selective_ac_option` as integer) or uses `create_selective_checkpoint_contexts` (`"op"` mode) to save high-cost ops in `op_sac_save_list` while recomputing every second `aten.mm.default` / `aten.linear.default` (plus any linear layers matching `per_op_sac_force_recompute_mm_shapes_by_fqns`). It also disables Dynamo's LRU cache (`torch._C._dynamo.eval_frame._set_lru_cache(False)`) to prevent assertion errors when PP sends multiple microbatches through the same SAC-wrapped layer.

---

## 4. Three-Lens Triangulation & Gap Diagnosis

| Lens | Core Mechanism & Reality |
| :--- | :--- |
| **Academia** | ZeRO/FSDP formalizes the memory-communication Pareto frontier: sharding optimizer states, gradients, and parameters reduces per-GPU state from $16\Psi$ to $16\Psi / N$ at the cost of $1.5\times$ collective volume ($3\Psi$ vs $2\Psi$ in DDP). |
| **Industrial Lab** | PyTorch FSDP2 (`fully_shard` on `DTensor`) + HSDP + Selective Operator Activation Checkpointing (`_apply_op_sac`) overlap `AllGather`/`ReduceScatter` with compute and avoid recomputing FlashAttention. |
| **Industry Production** | Cross-node `AllGather` stalls on congested fabrics or straggler ranks; HSDP confines FSDP to NVLink islands (e.g., 8 GPUs) and uses `dp_replicate` across nodes, while `reshard_after_forward=False` is used whenever PP microbatching is active. |
| **Gap Diagnosis** | Naive FSDP assumes collectives overlap cleanly with compute, but under small batch sizes, PP microbatches, or MoE D2H syncs, `AllGather` latency is exposed unless prefetching and resharding policies are explicitly tuned. |

---

# Data Parallelism, FSDP & HSDP Sharding

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** split, share, desk, fetch, fast, link

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** How can a team of workers train a model that is too big for any single worker's desk, without spending all their time passing parts back and forth?

Each worker keeps only a small split of the model on their desk and borrows missing pieces right before each step. Once that step ends, they drop the borrowed pieces and share only their updates. If the link between desks is slow, you only split inside a fast room and keep full copies across rooms.

## 5-Rung Why-Ladder (Fundamental Limit: `waiting_or_movement`)
1. **What changed:** Instead of every GPU storing a full copy of parameters, gradients, and optimizer states, FSDP shards them across ranks, gathers weights right before each layer runs, and scatters summed gradients right after backward; HSDP restricts this sharding to fast intra-node links and replicates across nodes.
2. **Why it helps:** Sharding cuts static memory per GPU by the shard group size, while keeping sharded gathers inside fast NVLink islands avoids waiting on slow inter-node network links during every layer.
3. **Why that matters:** Removes the single-GPU memory wall while bounding the network waiting time caused by moving full layer weights across slow inter-node fabrics.
4. **Simple picture:** Eight cooks share one giant recipe binder by each holding one chapter at their station, grabbing a neighbor's chapter across the counter only when cooking that dish, and returning it right after.
5. **What would disprove it:** If you run full FSDP across slow inter-node Ethernet on a model that already fits in one node's memory, step time will worsen compared to HSDP or DDP because inter-node AllGather waiting exceeds compute time.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** A warehouse crew splits a heavy parts catalog across eight tablets on the same fast local Wi-Fi, pulling a page only when scanning that aisle, while two separate buildings keep independent copies of the catalog and sync totals once per shift.
- **Where the analogy breaks:** In a warehouse, reading a catalog page does not change the page; in training, each GPU must also compute, reduce-scatter, and apply optimizer updates to its owned shard, and pipeline microbatching may require keeping gathered weights resident across microbatches.
- **Boundary / counterexample:** If the model is small enough that 16*Psi fits in single-GPU HBM, or if batch size is too small to overlap AllGather with compute, DDP is faster than FSDP because it communicates only once per step instead of before every layer.
- **Transfer puzzle:** A team scales training from 1 node (8 GPUs on NVLink) to 8 nodes (64 GPUs on InfiniBand) using pure 64-way FSDP, and sees GPU utilization drop from 52% to 18%. *Why did utilization collapse, and what mesh change fixes it without running out of memory?*
  - *Strong answer:* Identifies that 64-way FSDP sends per-layer AllGather/ReduceScatter traffic over slow inter-node InfiniBand, causing waiting_or_movement stalls; switches to HSDP (8-way FSDP intra-node on NVLink, 8-way DP replicate inter-node).
  - *Common misconception:* Assumes adding more GPUs with pure FSDP always speeds up training or that increasing batch size alone eliminates inter-node AllGather latency.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **DDP (Distributed Data Parallel)** (every worker keeps a full copy on their desk and averages updates once per step), **FSDP (Fully Sharded Data Parallel / ZeRO-3)** (workers split weights, gradients, and optimizer states, fetching pieces just in time), **HSDP (Hybrid Sharded Data Parallel)** (split inside a fast room (intra-node NVLink) and copy across rooms (inter-node DP)), **AllGather / ReduceScatter** (collectives that borrow missing splits before a step and return summed updates after), **Selective Activation Checkpointing (SAC)** (discarding cheap intermediate results and recomputing them during backward to save desk space)
- **Source:** `raw-material/torchfeather/torchfeather/distributed/model_parallel.py` (SHA-256: `9c9d69635aaa7b61…`)
- **What proof does not establish:** model_parallel.py defines the FSDP2, DDP, MoE-EFSDP, and prefetching configuration in torchfeather; it does not contain hardware benchmark numbers on multi-node InfiniBand clusters.
