# Deep Survey 06: Splitting Layers Across Chips Without Idle Gaps

**Why does alternating forward and backward slices halve saved memory yet leave 27.27% of the cluster sitting idle—and how does splitting backward math drop idle time to 4.0%?**

When a model's layers are split in order across $P$ chip stages, Stage $s+1$ cannot start its forward calculation until Stage $s$ finishes its layers and sends the output numbers across the wire. Likewise, Stage $s$ cannot run its backward step until Stage $s+1$ finishes and sends back the error signal (`feedback_or_delay`). While the first batch slice travels down the line and back, upstream and downstream chips sit idle.

Slicing a batch into $M$ smaller slices lets different stages work on different slices at once, yet running all $M$ forwards before any backward saves $M$ slices of intermediate numbers (`8` slices at `P=4, M=8`) and still leaves `27.27%` of slots idle (`33` total slots). Alternating one forward and one backward cuts peak saved slices in half (`8 -> 4`), **but keeps the same `27.27%` idle gap** because Stage 0 still waits for slice 0's full round-trip. Splitting each backward step into two parts—urgent input-error signals needed right away by earlier stages, and local weight nudges that no other stage waits for—lets stages pack local weight nudges into those idle startup and finish gaps, dropping idle time from `27.27%` down to **`4.0%`** (`25` total slots).

## Comparing Wait-First (GPipe), Alternating (1F1B), and Split-Backward (Zero Bubble) Schedules

1. **GPipe (all forwards, then all backwards):** Runs forward on all $M$ micro-batches before starting any backward step. With $P = 4$ stages and $M = 8$ micro-batches, total time slots are `33`, bubble fraction is $(P - 1) / (M + P - 1) = 3 / 11 \approx 27.27\%$, and peak saved activations are `O(M) = 8`.
2. **1F1B (One Forward, One Backward):** Alternates 1 forward and 1 backward micro-batch in steady state. Bubble fraction stays `27.27%`, **but peak saved activations drop from `8` down to `P = 4`** (`O(P)`).
3. **Zero Bubble (`ZB-V` / V-schedule):** Splits backward math into **$B$** (input-error gradient needed by the previous stage) and **$W$** (local weight-update gradient that only needs to finish before the optimizer step). Packing $W$ into empty gaps cuts the bubble from `27.27%` down to **`4.0%`** (`25` total slots), while folding two symmetric stages per chip in a V-schedule keeps peak saved activations capped at `4`.

## How `pp_gpipe.py` and `pipeline_parallel.py` Schedule Stages and Virtual Loops

In `raw-material/torchfeather/minimal_examples/pp_gpipe.py` and `raw-material/torchfeather/torchfeather/distributed/pipeline_parallel.py`:
1. **Explicit GPipe Schedule (`pp_gpipe.py`):** Models a 2-stage pipeline (`PP_SIZE = 2`, `DP_REPLICATE_SIZE = 4`, `LOCAL_BATCH_SIZE = 8`, `MICRO_BATCH_SIZE = 2`, giving $M = 4$ micro-batches) using explicit timestamp schedules (`build_stage_zero_schedule`, lines 86–115; `build_stage_one_schedule`, lines 118–144), sending activations via non-blocking `dist.isend` / `dist.irecv` and finishing with `ALL_REDUCE_GRADS`.
2. **Single-Stage vs. Multi-Stage Schedules (`pipeline_parallel.py`, lines 30–118, 282–332):**
   - `pipeline_llm` chooses between `PipelineScheduleSingle` (1 stage per GPU: GPipe, 1F1B) and `PipelineScheduleMulti` ($\ge 2$ virtual stages per GPU: Interleaved 1F1B, `ScheduleZBVZeroBubble`).
   - `pipeline_module_split` (lines 282–332) places virtual stages in **`loop` style** (GPU $i$ holds $i, i + P, \dots$) or **`v` style** (`ScheduleZBVZeroBubble`: GPU $i$ holds symmetric V-pair $(i, 2P - 1 - i)$, so for $P=4, S=8$, GPU 0 holds `(0, 7)` and GPU 1 holds `(1, 6)`).

## Why Uneven Stages and Weight Resharding Reopen Pipeline Bubbles

| Lens | Verified Finding |
| :--- | :--- |
| **Academia** | Sequential stage dependencies enforce a $(P-1)/(M+P-1)$ idle floor (Amdahl's Law on the critical path) unless backward math is split into critical-path $B$ and deferrable $W$. |
| **Industrial Research Labs** | Zero Bubble (`arXiv:2401.10241`) drives pipeline bubbles near zero by packing $W$ into idle slots without using stale weights. Controllable-memory V-schedules (`arXiv:2405.15362`: `V-Half`, `V-Min`, `V-ZB`) pair symmetric stages per GPU (`style == "v"`) to keep peak memory at or below 1F1B. |
| **Industry Production** | Teams place pipeline stages across slower inter-node cables because only small activation tensors cross between stages, set `reshard_after_forward=False` in FSDP so GPUs do not re-fetch weights per micro-batch, and balance embedding/output layers (`input_weight`, `output_weight`). |
| **Gap Diagnosis** | Textbook GPipe and 1F1B diagrams assume every stage takes identical time and weight fetching is free. In real clusters, uneven first/last layers, FSDP resharding, and cross-stage norm checks reopen idle bubbles unless stages are balanced and $B$/$W$ are scheduled explicitly. |

## Disproof Test: Split-Backward V-Scheduling Must Cut Bubbles Below 27.27% Without Exceeding 4 Saved Slices

Run a 4-stage pipeline with 8 micro-batches under 1F1B and under `ScheduleZBVZeroBubble` (with equal forward, $B$, and $W$ slot durations). Measure total step slots, bubble ratio, and peak stored micro-batch activations. If `ScheduleZBVZeroBubble` does not reduce the bubble ratio below $(P-1)/(M+P-1)$ (`27.27%`) while keeping peak activation storage $\le P$ (`4` micro-batches), the $B$/$W$ dependency-splitting explanation is falsified.

## Verified Local Sources for Staged Layer Splitting
- **Slug:** `06-pipeline-parallelism-gpipe-1f1b-zero-bubble` | **Fundamental Limit:** `feedback_or_delay`
- `raw-material/frontier-sources/zero-bubble-and-controllable-memory-pp.md`
- `raw-material/torchfeather/minimal_examples/pp_gpipe.py`
- `raw-material/torchfeather/torchfeather/distributed/pipeline_parallel.py`
- **Cross-Course Links:** `berkeley-ee290-scalable-ai-concepts-research` (`multi-dimensional-parallelism-and-communication`), `stanford-cs336-lm-from-scratch-concepts-research` (`sharded-parallelism-and-distributed-scaling`), `stanford-cs149-parallel-computing-concepts-research` (`amdahls-law-serial-bottleneck`, `latency-hiding-hardware-multithreading`)
