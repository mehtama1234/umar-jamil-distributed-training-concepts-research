# umar-jamil-distributed-training-concepts-research — Distributed Training Loop, Optimizers, LR Schedules & Checkpointing

# Deep Survey 12: Distributed Training Loop, Optimizers, LR Schedules & Checkpointing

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

## 1. The `feedback_or_delay` Limit in Long-Running Cluster Training

Training a frontier LLM spans weeks across thousands of GPUs where hardware failures, stragglers, and delayed signals are routine. Three infrastructure mechanisms govern whether a training loop turns cluster-hours into steady loss reduction or wastes them on stalls, corrupted gradients, and lost progress:

1. **Global Token Normalization & Gradient Accumulation (`train.py`):**
   - `train_step` collects `gradient_accumulation_steps` microbatches *before* running `forward_backward_step`, counting `local_valid_tokens = (labels != IGNORE_INDEX).sum()` (divided by `parallel_dims.cp` because each CP rank loads the full sequence before splitting).
   - It all-reduces `global_valid_tokens` across `loss_mesh` (`dp_replicate * dp_shard * cp`).
   - Non-PP divides `loss_sum / global_valid_tokens` *before* `loss.backward()`, whereas PP (`pp_enabled=True`) runs `pp_schedule.step(...)` on raw sum losses and divides `p.grad.div_(global_valid_tokens)` afterward—guaranteeing mathematically identical gradient scaling across all parallelism topologies.
2. **Mesh-Aware Optimizers & WSD Learning-Rate Schedule (`optimizer.py`, `lr_scheduler.py`):**
   - `OptimizersContainer` groups parameters by `DTensor.device_mesh.mesh_dim_names` (`_group_params_by_mesh`) so `fused`/`foreach` AdamW ops never batch regular FSDP parameters with EP expert parameters living on a different mesh.
   - `build_lr_schedulers` implements **Warmup-Stable-Decay (WSD)** (`linear_warmup_stable_decay`): linear warmup for `warmup_steps`, constant `1.0` multiplier during `stable_steps`, and configurable `linear`, `sqrt`, or `cosine` decay down to `min_lr_factor` over `decay_steps`. WSD allows continuous pretraining or mid-run branch-offs without committing to a fixed total horizon at step 0.
3. **Async Distributed Checkpointing & Straggler Control (`checkpoint.py`, `train.py`):**
   - `CheckpointManager` uses PyTorch Distributed Checkpointing (`torch.distributed.checkpoint`, `dcp_save` / `dcp_async_save`) over a dedicated CPU `gloo` process group (`self.async_save_pg`) so GPU training continues while sharded `model`, `optimizer`, `dataloader`, `lr_scheduler`, and `train_state` (`step`, `ntokens_seen`) are written to storage.
   - A background `purge_thread` deletes stale checkpoints (`keep_latest_k`, explicitly forbidding `keep_latest_k=1` to avoid deleting the only valid checkpoint while a new one is in flight).
   - `GarbageCollection` (`gc_freq`) manually synchronizes Python GC across ranks to prevent uncoordinated GC pauses from creating distributed stragglers, and `_arm_successful_shutdown_watchdog` uses `SIGALRM` (30s) to prevent rank hangs during teardown.

---

## 2. 3-Lens Triangulation

- **Academia:** Fault-tolerant distributed execution requires deterministic state capture (model, optimizer moments, LR state, dataloader cursor) so recovery replays exact trajectories without silent distribution shift or double-seen tokens (`mit-65840`).
- **Industrial Lab:** WSD schedules paired with distributed AdamW and exact global-token normalization let labs scale batch sizes and resume/anneal checkpoints flexibly across changing cluster topologies.
- **Industry Production:** Synchronous checkpointing at terabyte scale stalls entire GPU clusters for minutes per save; async `dcp_async_save` over a CPU `gloo` group, synchronized Python GC, and `SIGALRM` shutdown watchdogs are mandatory to keep Model FLOPs Utilization (MFU) high and failure recovery bounded.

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
4. **Simple picture:** A marathon relay where a support van photographs the runners' exact positions in motion without stopping the race, so if anyone trips, the team restarts from the exact stride.
5. **What would disprove it:** If synchronous checkpointing caused zero step-time spikes, or if resuming without saving optimizer and dataloader state matched continuous training loss, async stateful checkpointing would be unnecessary.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** Auto-saving a large video game in the background while playing so a power outage only loses a few minutes instead of freezing the screen every five minutes.
- **Where the analogy breaks:** A single-player game has one state file, whereas distributed training must atomically coordinate sharded weights, optimizer moments, LR step, and per-rank dataloader cursors across all GPUs.
- **Boundary / counterexample:** Setting keep_latest_k=1 is forbidden because deleting the prior snapshot while a new async save is in flight risks total loss on crash; changing training.steps or warmup_steps on resume breaks LRScheduler state loading.
- **Transfer puzzle:** A 64-server simulation cluster checkpoints every 1,000 steps synchronously (taking 3 minutes per save) and only keeps the 1 most recent file. *What two failure/delay risks does this setup create, and how do async saving and keep_latest_k >= 2 fix them?*
  - *Strong answer:* Identifies both synchronous stall waste (delay) and crash-during-overwrite data loss when keep_latest_k=1; explains that async CPU-lane saving hides I/O latency and keeping >=2 snapshots ensures a valid fallback.
  - *Common misconception:* Assumes keeping 1 checkpoint is always safe because the new save finishes before anything can go wrong.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **Distributed Checkpointing (dcp_async_save)** (Background sharded snapshot saving over a CPU gloo group so GPUs keep running.), **Warmup-Stable-Decay (WSD) Schedule** (A three-phase learning-rate clock: ramp up, hold steady for flexible length, then decay.), **Global Valid Token Normalization** (Dividing loss or gradients by the true non-ignored token count summed across all DP and CP ranks.)
- **Source:** `raw-material/torchfeather/torchfeather/train.py` (SHA-256: `719702547d7fc898…`)
- **What proof does not establish:** Does not measure multi-node NVMe/Lustre disk bandwidth during live failures; establishes the exact training loop, token normalization, WSD schedule, mesh-grouped optimizer, and async DCP manager.
