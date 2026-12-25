# Distributed Training Loop, Optimizers, LR Schedules & Checkpointing

> How do you run a weeks-long training job across many machines so crashes do not erase progress, pauses do not stall everyone, and step sizes adapt smoothly?

## The Core Answer

You save snapshots in the background on a separate CPU lane so workers keep computing without a long pause. You also sync cleanup clocks, scale every step by the true global token count, and follow a warmup-stable-decay pace. Progress stays safe only if snapshots capture model, optimizer, and data cursor together.

## Five Steps Down to the Root Limit (Feedback Or Delay)
1. **What changed:** Trainer coordinates global-valid-token normalization across the loss mesh, mesh-grouped AdamW, Warmup-Stable-Decay (WSD) LR scheduling, synchronized GarbageCollection, and async dcp_async_save over a CPU gloo group.
2. **Why it helps:** Offloading checkpoint I/O to a background gloo thread removes synchronous save stalls, synchronized GC prevents random rank pauses, and capturing full Stateful state prevents silent drift after a crash.
3. **Why that matters:** Minimizes feedback or delay where checkpoint stalls, uncoordinated GC pauses, or delayed crash recovery waste cluster-hours and corrupt optimization trajectories.
4. **Concrete picture:** A marathon relay where a support van photographs the runners' exact positions in motion without stopping the race, so if anyone trips, the team restarts from the exact stride.
5. **What would disprove it:** If synchronous checkpointing caused zero step-time spikes, or if resuming without saving optimizer and dataloader state matched continuous training loss, async stateful checkpointing would be unnecessary.

## Where This Applies — and Where It Stops
- **Familiar situation:** Auto-saving a large video game in the background while playing so a power outage only loses a few minutes instead of freezing the screen every five minutes.
- **Where this stops matching:** A single-player game has one state file, whereas distributed training must atomically coordinate sharded weights, optimizer moments, LR step, and per-rank dataloader cursors across all GPUs.
- **Boundary / counterexample:** Setting keep_latest_k=1 is forbidden because deleting the prior snapshot while a new async save is in flight risks total loss on crash; changing training.steps or warmup_steps on resume breaks LRScheduler state loading.
- **Transfer check:** A 64-server simulation cluster checkpoints every 1,000 steps synchronously (taking 3 minutes per save) and only keeps the 1 most recent file. *What two failure/delay risks does this setup create, and how do async saving and keep_latest_k >= 2 fix them?*
  - *Strong answer:* Identifies both synchronous stall waste (delay) and crash-during-overwrite data loss when keep_latest_k=1; explains that async CPU-lane saving hides I/O latency and keeping >=2 snapshots ensures a valid fallback.
  - *Common misconception:* Assumes keeping 1 checkpoint is always safe because the new save finishes before anything can go wrong.

## Technical Terms & Sources
- **Technical terms:** **Distributed Checkpointing (dcp_async_save)** (Background sharded snapshot saving over a CPU gloo group so GPUs keep running.), **Warmup-Stable-Decay (WSD) Schedule** (A three-phase learning-rate clock: ramp up, hold steady for flexible length, then decay.), **Global Valid Token Normalization** (Dividing loss or gradients by the true non-ignored token count summed across all DP and CP ranks.)
- **Source:** `raw-material/torchfeather/torchfeather/train.py` (SHA-256: `719702547d7fc898…`)
- **Scope limits:** Does not measure multi-node NVMe/Lustre disk bandwidth during live failures; establishes the exact training loop, token normalization, WSD schedule, mesh-grouped optimizer, and async DCP manager.

*Draft under human review.*
