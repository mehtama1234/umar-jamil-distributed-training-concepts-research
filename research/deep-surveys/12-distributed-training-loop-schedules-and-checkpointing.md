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
