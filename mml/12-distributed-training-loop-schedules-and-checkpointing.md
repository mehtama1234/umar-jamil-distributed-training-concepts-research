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
