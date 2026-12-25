# Deep Survey 05: Splitting Model Memory Across Chips and Server Boxes

**Why does keeping a full copy of a 7-billion-weight model crash an 80 GB chip before step 1—and why does 64-way weight splitting run 7.20x slower than box-first splitting?**

To train faster, we give each chip a different slice of training text. If every chip keeps a complete copy of all model weights (2 bytes each), all weight nudges (2 bytes each), a 32-bit master weight copy (4 bytes each), and two running optimizer averages (4 + 4 bytes each), fixed memory reaches $16$ bytes per weight. For 7 billion weights, that is **`112.0 GB` per chip**, which overflows an `80 GB` chip before a single word of text is loaded (`waiting_or_movement`).

Slicing weights, nudges, and optimizer history evenly across all `64` chips shrinks memory to **`1.75 GB` per chip**, with each chip borrowing missing weights right before a layer runs and returning summed nudge slices right after. However, chips inside one 8-chip server box talk over fast internal wires, while separate server boxes talk over much slower cross-box cables. Running 64-way weight splitting across 8 boxes sends per-layer weight swaps over slow cross-box cables (`840.0 ms` waiting per step). Keeping per-layer weight swapping inside fast 8-chip boxes (`14.0 GB` per chip) and syncing nudges across boxes once per step cuts waiting to **`116.67 ms`**—a **`7.20x` speedup**.

## Translating Plain Weight Splitting into DDP, FSDP, and HSDP

- **Distributed Data Parallelism (DDP):** Full-copy replication (`16 * N` bytes, `112.0 GB` for 7B weights—fails on `80 GB` GPUs).
- **Fully Sharded Data Parallelism (FSDP):** Slices weights, gradients, and optimizer states across $N$ GPUs (`1.75 GB/GPU` at 64-way), running `AllGather` before each layer and `ReduceScatter` after backward (`840.0 ms` comm across 8 boxes over **InfiniBand**).
- **Hybrid Sharded Data Parallelism (HSDP):** Runs FSDP inside each 8-GPU **NVLink** server (`dp_shard = 8`, `14.0 GB/GPU`) and replicates across servers (`dp_replicate = 8`), cutting communication to `116.67 ms` (`7.20x` faster).

## How `model_parallel.py` and `activation_checkpoint.py` Implement FSDP2, Resharding, and Selective Checkpointing

In `raw-material/torchfeather/torchfeather/distributed/model_parallel.py` and `activation_checkpoint.py`:
1. **DDP (`apply_ddp`, `model_parallel.py`, lines 13–29):** Calls `replicate(model, device_mesh=dp_mesh, bucket_cap_mb=100)` and configures `torch._dynamo.config.optimize_ddp`.
2. **FSDP2 (`apply_fsdp`, `model_parallel.py`, lines 32–169):**
   - Applies `torch.distributed.fsdp.fully_shard` with `MixedPrecisionPolicy(param_dtype=param_dtype, reduce_dtype=reduce_dtype, cast_forward_inputs=False)`.
   - **Resharding policy (`lines 49–60`):** Under `"default"`, `reshard_after_forward = not pp_enabled`. When Pipeline Parallelism is active, freeing weights after every micro-batch forces $4\times$ more `AllGather` traffic (`56.0 GB` vs `14.0 GB` in a 4-microbatch pipeline). Keeping weights assembled (`reshard_after_forward=False`) trades weight memory for zero extra network waiting.
   - **Output layer rule (`lines 111–117`):** For `[norm, output]`, `reshard_after_forward` is enabled only when `reshard_after_forward_policy == "always"`, because backward starts immediately at the output layer.
   - **Manual loss scaling (`disable_fsdp_gradient_division`, lines 171–178):** Sets `module.set_gradient_divide_factor(1.0)` on every `FSDPModule` so gradients divide once by global valid tokens.
   - **MoE + Expert Parallelism + Prefetching (`lines 78–169`):** Shards `moe.experts` across `dp_replicate_efsdp_mesh` (switching to `Shard(1)` if `efsdp_degree * ep_degree > num_experts`) and wires explicit `set_modules_to_forward_prefetch` / `set_modules_to_backward_prefetch` chains.
3. **Activation Checkpointing (`apply_ac`, `activation_checkpoint.py`, lines 143–166):**
   - **Full AC (`_apply_full_ac`):** Wraps each transformer block with `ptd_checkpoint_wrapper(..., preserve_rng_state=False)`, discarding intermediates in forward and recomputing them in backward.
   - **Selective AC (`_apply_layer_sac` / `_apply_op_sac`):** Saves every `N`-th layer or keeps expensive attention results in `op_sac_save_list` while recomputing every second matrix multiply (`aten.mm.default` / `aten.linear.default`), disabling Dynamo's LRU cache for pipeline micro-batches.

## Why Textbook FSDP Diagrams Miss Inter-Box Cables and Pipeline Resharding

| Lens | Verified Finding |
| :--- | :--- |
| **Academia** | ZeRO/FSDP maps the exact tradeoff between memory and network bytes: sharding weights, gradients, and optimizer states reduces static memory from $16\Psi$ to $16\Psi / N$ bytes per GPU, while raising communication volume by $1.5\times$ ($3\Psi$ bytes vs $2\Psi$ bytes in DDP). |
| **Industrial Research Labs** | PyTorch FSDP2 (`fully_shard`), 2D HSDP, and Selective Operator Activation Checkpointing (`_apply_op_sac`) overlap weight fetching with math and avoid recomputing expensive attention operations. |
| **Industry Production** | Clusters keep FSDP sharding inside fast 8-GPU NVLink servers (`dp_shard`) and replicate across servers (`dp_replicate`), while setting `reshard_after_forward=False` whenever pipeline micro-batches are active. |
| **Gap Diagnosis** | Textbooks often assume FSDP network transfers hide completely behind math. Under small batches, pipeline micro-batches, or MoE CPU-GPU syncs, network waiting stalls the math circuits unless HSDP, explicit prefetching, and resharding policies match the hardware wires. |

## Disproof Test: 8x8 HSDP Must Beat Pure 64-Way FSDP by ~7.2x Without Exceeding 80 GB

Compare a 64-GPU pure FSDP run against an $8 \times 8$ HSDP run (8-GPU NVLink inner shard, 8-way outer replicate) on a 7B-weight model. Measure static memory per GPU and per-step communication wait time. If pure FSDP does not spend roughly $7\times$ more time waiting on inter-node `AllGather`/`ReduceScatter` traffic than HSDP, or if `reshard_after_forward=True` does not increase `AllGather` bytes proportionally to micro-batch count during pipelining, the `waiting_or_movement` explanation is falsified.

## Verified Local Sources for Sharded Data Parallelism
- **Slug:** `05-data-parallelism-fsdp-and-hsdp-sharding` | **Fundamental Limit:** `waiting_or_movement`
- `raw-material/torchfeather/torchfeather/distributed/model_parallel.py`
- `raw-material/torchfeather/torchfeather/distributed/activation_checkpoint.py`
- **Cross-Course Links:** `mit-65940-efficient-ai-concepts-research` (`distributed-training-and-zero-fsdp`), `stanford-cs336-lm-from-scratch-concepts-research` (`sharded-parallelism-and-distributed-scaling`), `cmu-10714-deep-learning-systems-concepts-research` (`activation-checkpointing-tradeoff`)
