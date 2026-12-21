# Deep Survey 06: Splitting Layers Across GPUs Without Idle Gaps (Pipeline Parallelism)

- **Slug:** `06-pipeline-parallelism-gpipe-1f1b-zero-bubble`
- **Fundamental Limit:** `feedback_or_delay`
- **Primary Local Sources:**
  - `raw-material/frontier-sources/zero-bubble-and-controllable-memory-pp.md`
  - `raw-material/torchfeather/minimal_examples/pp_gpipe.py`
  - `raw-material/torchfeather/torchfeather/distributed/pipeline_parallel.py`
- **Cross-Course & Lesson Connections:**
  - `berkeley-ee290-scalable-ai-concepts-research`: `multi-dimensional-parallelism-and-communication`
  - `stanford-cs336-lm-from-scratch-concepts-research`: `sharded-parallelism-and-distributed-scaling`
  - `stanford-cs149-parallel-computing-concepts-research`: `amdahls-law-serial-bottleneck`, `latency-hiding-hardware-multithreading`

---

## 1. Plain-Language Problem & First-Principles Cause-and-Effect

When a model's layers are split sequentially across $P$ GPUs (called **pipeline stages**), GPU $s+1$ cannot start its forward calculation on a piece of data until GPU $s$ finishes its layers and sends the output numbers across the wire. Likewise, during learning, GPU $s$ cannot run its backward step until GPU $s+1$ finishes and sends back the error signal.

This sequential wait is the **`feedback_or_delay`** limit. While the first batch travels down the line and back, upstream and downstream GPUs sit idle. Those empty idle slots are called the **pipeline bubble**.

To shrink idle time, we slice the training batch into $M$ smaller **micro-batches** so different GPUs can work on different micro-batches at the same time. Three schedules handle this differently:
1. **GPipe (all forwards, then all backwards):** Each GPU runs forward on all $M$ micro-batches before starting any backward step. With $P = 4$ stages and $M = 8$ micro-batches, total time slots are $33$, the bubble fraction is $(P - 1) / (M + P - 1) = 3 / 11 \approx 27.27\%$, and each GPU must store saved intermediate numbers for all $8$ micro-batches at once (`O(M)` peak memory).
2. **1F1B (One Forward, One Backward):** After filling the pipeline, each GPU alternates 1 forward micro-batch and 1 backward micro-batch. The bubble fraction stays the same ($27.27\%$), **but peak saved memory drops from $M = 8$ down to $P = 4$** (`O(P)`), because finished backward steps free their saved memory immediately.
3. **Zero Bubble (`ZB-V` / V-schedule):** Standard 1F1B treats each backward step as one indivisible block. In reality, backward math has two independent parts:
   - **$B$ (input-error gradient):** Computes the error signal needed by the previous stage—this is on the critical waiting path.
   - **$W$ (weight-update gradient):** Computes how much to adjust this stage's own weights—other GPUs do **not** need this result at all! It only has to finish before the final optimizer update.
   By splitting backward into $B$ and $W$ and sliding $W$ tasks into the empty idle gaps, **Zero Bubble** cuts the bubble fraction on $P=4, M=8$ from $27.27\%$ down to **$4.0\%$** ($25$ total slots instead of $33$) while keeping peak memory at $4$ units.

---

## 2. Verified Local Implementation Details (`torchfeather` & Frontier Sources)

In `raw-material/torchfeather/minimal_examples/pp_gpipe.py` and `raw-material/torchfeather/torchfeather/distributed/pipeline_parallel.py`:

1. **Explicit GPipe Schedule (`pp_gpipe.py`):**
   - Models a 2-stage pipeline (`PP_SIZE = 2`, `DP_REPLICATE_SIZE = 4`, `LOCAL_BATCH_SIZE = 8`, `MICRO_BATCH_SIZE = 2`, giving $M = 4$ micro-batches) using explicit timestamp schedules (`build_stage_zero_schedule`, lines 86–115; `build_stage_one_schedule`, lines 118–144).
   - Stage 0 sends activations to Stage 1 via non-blocking `dist.isend` / `dist.irecv` and `wait()`, finishes all $4$ forwards, waits for Stage 1's backward error signals, runs all $4$ backwards, and finishes with `ALL_REDUCE_GRADS` across the data-parallel group.
2. **Single-Stage vs. Multi-Stage Schedules (`pipeline_parallel.py`, lines 30–118, 282–332):**
   - `pipeline_llm` chooses between `PipelineScheduleSingle` (1 stage per GPU: GPipe, 1F1B) and `PipelineScheduleMulti` ($\ge 2$ virtual stages per GPU: Interleaved 1F1B, `ScheduleZBVZeroBubble`).
   - `pipeline_module_split` (lines 282–332) places virtual stages onto physical GPUs in two ways:
     - **`loop` style:** GPU $i$ holds stages $i, i + P, i + 2P, \dots$ (for $P=4$ GPUs and $8$ stages: GPU 0 holds `(0, 4)`, GPU 1 holds `(1, 5)`).
     - **`v` style (`ScheduleZBVZeroBubble`):** GPU $i$ holds a symmetric V-pair `(i, 2P - 1 - i)` (for $P=4, S=8$, the stage path is `0, 1, 2, 3, 3, 2, 1, 0`, so GPU 0 holds `(0, 7)` and GPU 1 holds `(1, 6)`).

---

## 3. Three-Lens Reality Check & Gap Diagnosis

| Lens | Verified Finding |
| :--- | :--- |
| **Academia** | Sequential stage dependencies enforce a $(P-1)/(M+P-1)$ idle floor (Amdahl's Law on the critical path) unless backward math is split into critical-path $B$ and deferrable $W$. |
| **Industrial Research Labs** | Zero Bubble (`arXiv:2401.10241`) drives pipeline bubbles near zero by packing $W$ into idle slots without using stale weights. Controllable-memory V-schedules (`arXiv:2405.15362`: `V-Half`, `V-Min`, `V-ZB`) pair symmetric stages per GPU (`style == "v"`) to keep peak memory at or below 1F1B. |
| **Industry Production** | Teams place pipeline stages across slower inter-node cables because only small activation tensors cross between stages. They also set `reshard_after_forward=False` in FSDP so GPUs do not re-fetch weights on every micro-batch, and balance embedding/output layers (`input_weight`, `output_weight` in `generate_llm_fqn_per_model_part`). |
| **Gap Diagnosis** | Textbook GPipe and 1F1B diagrams assume every stage takes identical time and weight fetching is free. In real clusters, uneven first/last layers (embeddings and vocabulary output), FSDP resharding, and cross-stage norm checks reopen idle bubbles unless stages are balanced and $B$/$W$ are scheduled explicitly. |

---

## 4. Falsifiable Disproof Test

Run a 4-stage pipeline with 8 micro-batches under 1F1B and under `ScheduleZBVZeroBubble` (with equal forward, $B$, and $W$ slot durations). Measure total step slots, bubble ratio, and peak stored micro-batch activations. If `ScheduleZBVZeroBubble` does not reduce the bubble ratio below $(P-1)/(M+P-1)$ ($27.27\%$) while keeping peak activation storage $\le P$ ($4$ micro-batches), the $B$/$W$ dependency-splitting explanation is falsified.
