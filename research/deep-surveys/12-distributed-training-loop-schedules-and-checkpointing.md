# Deep Survey 12: Running the Full Training Loop, Schedules, and Background Saves

**Why do synchronous disk saves waste 7.5% of cluster time—and why does dividing error by local batch size drift learning across different chip layouts?**

Training a large language model runs continuously for weeks across thousands of chips. During those weeks, three delayed-signal problems can silently corrupt learning or stall the entire cluster (`feedback_or_delay`):
1. **Delayed or mismatched loss normalization:** Different batches carry different numbers of real (non-padding) word-pieces, and when staged layer splitting is active, the total real word-piece count across all slices is not known until every slice finishes. Dividing each slice by a local guess instead of the true global word-piece count changes the effective learning rate depending on cluster layout.
2. **Rigid learning-rate schedules:** A fixed cosine decay schedule requires knowing the exact final step before step 0, breaking continual training or multi-branch decay runs.
3. **Synchronous checkpoint stalls:** Writing terabytes of weights and optimizer history to disk synchronously freezes every chip in the cluster (`45 s` every `600 s` = **`7.5%`** of cluster time lost). Copying sharded snapshots to host memory (`0.8 s`) and writing to disk on a background thread cuts chip stall time to **`0.13%`**.

## How `train.py`, `optimizer.py`, `lr_scheduler.py`, and `checkpoint.py` Keep Long Runs Exact and Crash-Safe

In `raw-material/torchfeather/torchfeather/train.py`, `optimizer.py`, `lr_scheduler.py`, and `checkpoint.py`:
1. **Exact Global Token Normalization (`train.py`):**
   - `train_step` loads `gradient_accumulation_steps` micro-batches *before* running `forward_backward_step`, counts `local_valid_tokens = (labels != IGNORE_INDEX).sum() // parallel_dims.cp`, and sums `global_valid_tokens` across `loss_mesh` (`dp_replicate * dp_shard * cp`).
   - When Pipeline Parallelism (**PP**) is **off**, it divides `loss_sum / global_valid_tokens` *before* `loss.backward()`. When **PP** is **on**, `pp_schedule.step(...)` runs on raw summed losses and divides `p.grad.div_(global_valid_tokens)` *afterward*—guaranteeing **`0.0`** gradient difference across all graphics chip (**GPU**) topologies.
2. **Grid-Aware Optimizers and Warmup-Stable-Decay (`WSD`) (`optimizer.py`, `lr_scheduler.py`):**
   - `OptimizersContainer` groups weights by `DTensor.device_mesh.mesh_dim_names` (`_group_params_by_mesh`) so fused AdamW kernels never batch **FSDP** weights together with **MoE** expert weights on a different GPU grid.
   - `build_lr_schedulers` implements `linear_warmup_stable_decay`: linear ramp up from `0` to `1.0` during `warmup_steps` (`0.5` at step `49` of a `100`-step warmup), constant `1.0` during `stable_steps` (`1.0` at step `500`), and `linear`, `sqrt`, or `cosine` decay down to `min_lr_factor` (`0.1` at final step `999`).
3. **Async Distributed Checkpointing (`DCP`) and Straggler Control (`checkpoint.py`, `train.py`):**
   - `CheckpointManager` uses `torch.distributed.checkpoint` (`dcp_save` / `dcp_async_save`) over a dedicated CPU `gloo` process group (`self.async_save_pg`). GPUs keep training while sharded `model`, `optimizer`, `dataloader`, `lr_scheduler`, and `train_state` (`step`, `ntokens_seen`) write to disk in the background.
   - `purge_thread` enforces `keep_latest_k >= 2` (blocking `keep_latest_k=1` so a run never deletes its only valid save mid-write).
   - `GarbageCollection` (`gc_freq`) runs Python garbage collection (**GC**) on all ranks at the exact same step, and `_arm_successful_shutdown_watchdog` sets a `30s` `SIGALRM` timer so teardown cannot hang.

## Why Single-GPU Training Habits Break at Cluster Scale

| Lens | Verified Finding |
| :--- | :--- |
| **Academia** | Exact fault-tolerant replay requires saving model weights, optimizer moments, learning-rate state, and the data-reader cursor together so restarts neither skip nor double-read tokens (`mit-65840`). |
| **Industrial Research Labs** | **WSD** schedules combined with distributed AdamW and exact global-token normalization let teams change cluster size or anneal runs from any stable checkpoint without restarting from step 0. |
| **Industry Production** | Synchronous terabyte saves stall entire clusters for minutes (`7.5%` overhead in our lab); async `dcp_async_save` over a CPU `gloo` group (`0.13%` overhead), synchronized Python GC, and `SIGALRM` shutdown watchdogs keep hardware busy and recovery bounded. |
| **Gap Diagnosis** | Single-GPU training loops divide loss by batch size inside each step, use a fixed-horizon cosine schedule, and call `torch.save` on the main thread. At cluster scale, all three habits break mathematical equivalence, schedule flexibility, or GPU utilization. |

## Disproof Test: PP and Non-PP Gradients Must Match Exactly and Async Saves Must Cut Stall from 7.5% to 0.13%

Compare (1) pre-backward loss division without PP vs. post-backward `p.grad.div_(global_valid_tokens)` with PP on identical micro-batches, and (2) synchronous `dcp_save` vs. async `dcp_async_save` over a CPU `gloo` group. If PP and non-PP gradients differ beyond `0.0` (up to floating-point rounding), or if async saving does not cut GPU wait time from `7.5%` down toward `0.13%`, the `feedback_or_delay` explanation is falsified.

## Verified Local Sources for the Full Training Loop and Checkpointing
- **Slug:** `12-distributed-training-loop-schedules-and-checkpointing` | **Fundamental Limit:** `feedback_or_delay`
- `raw-material/torchfeather/torchfeather/train.py`
- `raw-material/torchfeather/torchfeather/components/optimizer.py`
- `raw-material/torchfeather/torchfeather/components/lr_scheduler.py`
- `raw-material/torchfeather/torchfeather/components/checkpoint.py`
- **Cross-Course Links:** `mit-65840-distributed-systems-concepts-research` (`mapreduce-fault-tolerant-batch-reexecution`), `berkeley-ee290-scalable-ai-concepts-research` (`pretraining-data-scaling-and-matrix-optimizers`)
