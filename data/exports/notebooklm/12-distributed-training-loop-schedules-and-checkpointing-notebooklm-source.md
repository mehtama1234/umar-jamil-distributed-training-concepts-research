# umar-jamil-distributed-training-concepts-research — Distributed Training Loop, Optimizers, LR Schedules & Checkpointing

# Deep Survey 12: Running the Full Training Loop, Learning-Rate Schedules, and Background Saves

- **Slug:** `12-distributed-training-loop-schedules-and-checkpointing`
- **Primary Local Sources:**
  - `raw-material/torchfeather/torchfeather/train.py`
  - `raw-material/torchfeather/torchfeather/components/optimizer.py`
  - `raw-material/torchfeather/torchfeather/components/lr_scheduler.py`
  - `raw-material/torchfeather/torchfeather/components/checkpoint.py`
- **Fundamental Limit:** `feedback_or_delay`
- **Cross-Course & Lesson Connections:**
  - `mit-65840-distributed-systems-concepts-research`: `mapreduce-fault-tolerant-batch-reexecution`
  - `berkeley-ee290-scalable-ai-concepts-research`: `pretraining-data-scaling-and-matrix-optimizers`

---

## 1. Plain-Language Problem & First-Principles Cause-and-Effect

Training a large language model runs continuously for weeks across thousands of GPUs. During those weeks, three delayed-signal problems can silently corrupt learning or stall the entire cluster (**`feedback_or_delay`**):
1. **Delayed or mismatched loss normalization:** Different batches can have different numbers of real (non-padding) tokens, and when Pipeline Parallelism is enabled, the total token count across all micro-batches is not known until every micro-batch finishes. Dividing each micro-batch by a local guess instead of the true global valid-token count changes the effective learning rate depending on how many GPUs you use.
2. **Rigid learning-rate schedules:** A standard cosine decay schedule requires knowing the exact total number of training steps before step 0. If you want to extend training or branch off a run midway, the learning rate is already at the wrong point.
3. **Synchronous checkpoint stalls:** Saving terabytes of model and optimizer weights to disk synchronously forces every GPU in the cluster to stop computing and wait ($45\text{ s}$ every $600\text{ s}$ = **$7.5\%$** of all cluster time wasted in our lab model). Offloading the save to a background CPU thread cuts GPU stall time to **$0.13\%$** ($0.8\text{ s}$ to copy/pin in host memory).

---

## 2. Verified Local Implementation Details (`torchfeather`)

In `raw-material/torchfeather/torchfeather/train.py`, `optimizer.py`, `lr_scheduler.py`, and `checkpoint.py`:

1. **Exact Global Token Normalization (`train.py`):**
   - `train_step` loads `gradient_accumulation_steps` micro-batches *before* running `forward_backward_step`.
   - It counts `local_valid_tokens = (labels != IGNORE_INDEX).sum()`, divided by `parallel_dims.cp` because each Context-Parallel GPU loads the full sequence before taking its slice.
   - It sums `global_valid_tokens` across `loss_mesh` (`dp_replicate * dp_shard * cp`).
   - When Pipeline Parallelism is **off**, it divides `loss_sum / global_valid_tokens` *before* `loss.backward()`. When Pipeline Parallelism is **on** (`pp_enabled=True`), `pp_schedule.step(...)` runs on raw summed losses and divides `p.grad.div_(global_valid_tokens)` *afterward*—guaranteeing `0.0` gradient difference across all GPU topologies.
2. **Grid-Aware Optimizers & Warmup-Stable-Decay (`optimizer.py`, `lr_scheduler.py`):**
   - `OptimizersContainer` groups weights by `DTensor.device_mesh.mesh_dim_names` (`_group_params_by_mesh`) so fused AdamW kernels never try to batch regular FSDP weights together with MoE expert weights that live on a different GPU grid.
   - `build_lr_schedulers` implements **Warmup-Stable-Decay (WSD)** (`linear_warmup_stable_decay`): linear ramp up from `0` to `1.0` during `warmup_steps` (e.g., `0.5` at step `49` of a `100`-step warmup), constant `1.0` during `stable_steps` (e.g., `1.0` at step `500`), and `linear`, `sqrt`, or `cosine` decay down to `min_lr_factor` (`0.1` at final step `999`) over `decay_steps`. Because the middle phase is flat, training can run indefinitely or branch into decay at any checkpoint.
3. **Async Distributed Checkpointing & Straggler Control (`checkpoint.py`, `train.py`):**
   - `CheckpointManager` uses `torch.distributed.checkpoint` (`dcp_save` / `dcp_async_save`) over a dedicated CPU `gloo` process group (`self.async_save_pg`). GPUs keep training while sharded `model`, `optimizer`, `dataloader`, `lr_scheduler`, and `train_state` (`step`, `ntokens_seen`) write to disk in the background.
   - A background `purge_thread` deletes old checkpoints (`keep_latest_k`, explicitly blocking `keep_latest_k=1` so a run never deletes its only valid save while a new save is still writing).
   - `GarbageCollection` (`gc_freq`) runs Python garbage collection on all ranks at the exact same step so uncoordinated GC pauses never turn one GPU into a cluster straggler, and `_arm_successful_shutdown_watchdog` sets a `30s` `SIGALRM` timer so teardown cannot hang indefinitely.

---

## 3. Three-Lens Reality Check & Gap Diagnosis

| Lens | Verified Finding |
| :--- | :--- |
| **Academia** | Exact fault-tolerant replay requires saving model weights, optimizer moments, learning-rate state, and the data-reader cursor together so restarts neither skip nor double-read tokens (`mit-65840`). |
| **Industrial Research Labs** | WSD schedules combined with distributed AdamW and exact global-token normalization let teams change cluster size or anneal runs from any stable checkpoint without restarting from step 0. |
| **Industry Production** | Synchronous terabyte saves stall entire clusters for minutes (`7.5%` overhead in our lab); async `dcp_async_save` over a CPU `gloo` group (`0.13%` overhead), synchronized Python GC, and `SIGALRM` shutdown watchdogs keep hardware busy and recovery bounded. |
| **Gap Diagnosis** | Single-GPU training loops divide loss by batch size inside each step, use a fixed-horizon cosine schedule, and call `torch.save` on the main thread. At cluster scale, all three habits break mathematical equivalence, schedule flexibility, or GPU utilization. |

---

## 4. Falsifiable Disproof Test

Compare (1) pre-backward loss division without PP vs. post-backward `p.grad.div_(global_valid_tokens)` with PP on identical micro-batches, and (2) synchronous `dcp_save` vs. async `dcp_async_save` over a CPU `gloo` group. If PP and non-PP gradients differ beyond `0.0` (up to floating-point rounding), or if async saving does not cut GPU wait time from `7.5%` down toward `0.13%`, the `feedback_or_delay` explanation is falsified.

---

# Distributed Training Loop, Optimizers, LR Schedules & Checkpointing

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** save, pause, step, crash, clock

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** How do you run a weeks-long training job across many machines so crashes do not erase progress, pauses do not stall everyone, and step sizes adapt smoothly?

You save snapshots in the background on a separate CPU lane so workers keep computing without a long pause. You also sync cleanup clocks, scale every step by the true global token count, and follow a warmup-stable-decay pace. Progress stays safe only if snapshots capture model, optimizer, and data cursor together.

## 5-Rung Why-Ladder (Fundamental Limit: `feedback_or_delay`)
1. **What changed:** Trainer coordinates global-valid-token normalization across the loss mesh, mesh-grouped AdamW, Warmup-Stable-Decay (WSD) LR scheduling, synchronized GarbageCollection, and async dcp_async_save over a CPU gloo group.
2. **Why it helps:** Offloading checkpoint I/O to a background gloo thread removes synchronous save stalls, synchronized GC prevents random rank pauses, and capturing full Stateful state prevents silent drift after a crash.
3. **Why that matters:** Minimizes feedback or delay where checkpoint stalls, uncoordinated GC pauses, or delayed crash recovery waste cluster-hours and corrupt optimization trajectories.
4. **Simple picture:** GPUs hand off a copy of their weights, optimizer states, and data positions to a background CPU thread that writes to disk while the GPUs immediately start the next training step.
5. **What would disprove it:** If synchronous checkpointing caused zero step-time spikes, or if resuming without saving optimizer and dataloader state matched continuous training loss, async stateful checkpointing would be unnecessary.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** Saving a multi-gigabyte training checkpoint on a separate background CPU thread cuts GPU stall time from 7.5% to 0.13% of step time, while saving model weights, optimizer moments, and data cursors together.
- **Where the analogy breaks:** This simplified timing comparison assumes enough host CPU RAM and PCIe bandwidth to stage sharded GPU state without colliding with dataloader prefetching.
- **Boundary / counterexample:** Setting keep_latest_k=1 is forbidden because deleting the prior snapshot while a new async save is in flight risks total loss on crash; changing training.steps or warmup_steps on resume breaks LRScheduler state loading.
- **Transfer puzzle:** A 64-server simulation cluster checkpoints every 1,000 steps synchronously (taking 3 minutes per save) and only keeps the 1 most recent file. *What two failure/delay risks does this setup create, and how do async saving and keep_latest_k >= 2 fix them?*
  - *Strong answer:* Identifies both synchronous stall waste (delay) and crash-during-overwrite data loss when keep_latest_k=1; explains that async CPU-lane saving hides I/O latency and keeping >=2 snapshots ensures a valid fallback.
  - *Common misconception:* Assumes keeping 1 checkpoint is always safe because the new save finishes before anything can go wrong.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **Distributed Checkpointing (dcp_async_save)** (Background sharded snapshot saving over a CPU gloo group so GPUs keep running.), **Warmup-Stable-Decay (WSD) Schedule** (A three-phase learning-rate clock: ramp up, hold steady for flexible length, then decay.), **Global Valid Token Normalization** (Dividing loss or gradients by the true non-ignored token count summed across all DP and CP ranks.)
- **Source:** `raw-material/torchfeather/torchfeather/train.py` (SHA-256: `719702547d7fc898…`)
- **What proof does not establish:** Does not measure multi-node NVMe/Lustre disk bandwidth during live failures; establishes the exact training loop, token normalization, WSD schedule, mesh-grouped optimizer, and async DCP manager.
