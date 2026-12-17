# umar-jamil-distributed-training-concepts-research — Pipeline Parallelism: GPipe, 1F1B & Zero Bubble

# Deep Survey 06: Pipeline Parallelism — GPipe, 1F1B & Zero Bubble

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

## 1. First-Principles Problem: Serial Data Dependencies Create Pipeline Bubbles

When a model is split across $P$ pipeline stages (each holding a contiguous slice of layers), stage $s+1$ cannot run forward on a microbatch until stage $s$ finishes and sends its activations. Likewise, stage $s$ cannot run backward until stage $s+1$ returns activation gradients. This **feedback/dependency delay** (`feedback_or_delay`) leaves upstream and downstream GPUs idle during pipeline fill and drain phases—the **pipeline bubble**.

In `raw-material/torchfeather/minimal_examples/pp_gpipe.py`, a 2-stage pipeline (`PP_SIZE = 2`, `DP_REPLICATE_SIZE = 4`, `LOCAL_BATCH_SIZE = 8`, `MICRO_BATCH_SIZE = 2`, giving $M = 4$ microbatches) is implemented explicitly via discrete timestamps (`build_stage_zero_schedule`, lines 86–115; `build_stage_one_schedule`, lines 118–144) with non-blocking `dist.isend` / `dist.irecv` and `wait()` synchronization. Stage 0 runs all $M$ forward passes first, waits for stage 1's backward gradients, then runs all $M$ backward passes, and finally runs `ALL_REDUCE_GRADS` across the DP group.

---

## 2. GPipe vs. 1F1B vs. Interleaved & V-Schedules in `torchfeather`

From `raw-material/frontier-sources/zero-bubble-and-controllable-memory-pp.md` and `raw-material/torchfeather/torchfeather/distributed/pipeline_parallel.py`:

1. **GPipe (`O(M)` Activation Memory):**
   - Executes all $M$ forward microbatches before starting backward.
   - Peak activation memory scales as $O(M)$ (every in-flight microbatch's activations must be stored until backward).
   - Bubble fraction is $(P - 1) / (M + P - 1)$.

2. **1F1B (`O(P)` Activation Memory):**
   - Interleaves 1 forward and 1 backward pass per steady-state step after warmup.
   - Caps peak activation memory at $O(P)$ (pipeline depth) instead of $O(M)$, while keeping the same bubble ratio $(P - 1) / (M + P - 1)$.

3. **Multi-Stage Schedules in `pipeline_parallel.py`:**
   - `pipeline_llm` (lines 30–118) distinguishes `PipelineScheduleSingle` (1 stage per rank: GPipe, 1F1B) from `PipelineScheduleMulti` ($\ge 2$ virtual stages per rank: Interleaved 1F1B, `ScheduleZBVZeroBubble`).
   - `pipeline_module_split` (lines 282–332) implements two virtual-stage placement styles:
     - **`loop` style:** Rank $i$ owns stages $i, i + P, i + 2P, \dots$ (e.g., for $P=4$ ranks and $8$ stages, rank 0 owns `(0, 4)`, rank 1 owns `(1, 5)`).
     - **`v` style (`ScheduleZBVZeroBubble`):** Rank $i$ owns a symmetric V-pair `(i, 2P - 1 - i)` (for $P=4, S=8$, rank path is `0, 1, 2, 3, 3, 2, 1, 0`, so rank 0 owns `(0, 7)`, rank 1 owns `(1, 6)`).

---

## 3. SOTA Frontier: Zero Bubble B/W Split & Controllable Memory (`arXiv:2401.10241`, `arXiv:2405.15362`)

- **Zero Bubble Pipeline Parallelism (`arXiv:2401.10241`):** Traditional 1F1B treats backward as an indivisible block. Zero Bubble (ZB-1P / ZB-2P / ZB-V) splits each backward pass into two independent operations:
  - **B** ($\nabla_x L$): activation gradient, which *must* be sent immediately to the previous stage on the critical path.
  - **W** ($\nabla_W L$): weight gradient, which has *no* cross-stage dependency and is only needed before the optimizer step.
  By scheduling **W** blocks into the idle pipeline slots left by **F** and **B** dependencies, synchronous pipeline bubbles are driven near zero without asynchronous weight staleness.
- **Controllable Memory (`arXiv:2405.15362`):** Standard Zero Bubble schedules can increase activation memory (up to $2\times$ 1F1B in ZB-2P). V-schedules (`V-Half`, `V-Min`, `V-ZB`) assign two stages per device in a symmetric V-shape (matching `style == "v"` in `torchfeather`'s `pipeline_module_split`), cutting peak activation memory below 1F1B while preserving near-zero bubbles.

---

## 4. Three-Lens Triangulation & Gap Diagnosis

| Lens | Core Mechanism & Reality |
| :--- | :--- |
| **Academia** | Amdahl's Law & critical-path scheduling: serial stage-to-stage dependencies enforce a $(P-1)/(M+P-1)$ bubble floor unless backward computation is decomposed into critical-path **B** and deferrable **W**. |
| **Industrial Lab** | PyTorch `torch.distributed.pipelining` (`ScheduleZBVZeroBubble`) and Megatron-Core V-schedules pack **W** into bubbles and pair PP with `reshard_after_forward=False` in FSDP to avoid per-microbatch `AllGather` stalls. |
| **Industry Production** | PP is placed across slow inter-node links (only point-to-point activation tensors cross nodes), but requires $M \gg P$ or V-schedules to keep GPU utilization high; uneven layer/embedding costs (`input_weight`, `output_weight` in `generate_llm_fqn_per_model_part`) reintroduce straggler bubbles. |
| **Gap Diagnosis** | Textbook GPipe/1F1B diagrams assume uniform stage times and zero P2P overhead; in real clusters, embedding/loss stages, `AllReduce` barriers, and FSDP resharding re-open bubbles unless stages are balanced and **B/W** are scheduled explicitly. |

---

# Pipeline Parallelism: GPipe, 1F1B & Zero Bubble

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** line, piece, wait, gap, shelf, split

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** Why do stations on an assembly line sit idle waiting for downstream work to come back, and how can you fill those empty gaps without running out of shelf space?

An assembly line sits idle because later stations must wait for earlier ones to pass a piece forward and send feedback back. Breaking the return job into two parts lets a station do local cleanup during the wait gap instead of sitting still. If you also fold the line into a V shape, you shrink the shelf space needed for half-finished pieces.

## 5-Rung Why-Ladder (Fundamental Limit: `feedback_or_delay`)
1. **What changed:** 1F1B interleaves forward and backward microbatches to bound activation memory at O(P) instead of GPipe's O(M), Zero Bubble splits backward into activation gradient (B) and weight gradient (W) to pack W into idle gaps, and V-schedules fold two stages per device in a symmetric V.
2. **Why it helps:** Weight gradients (W) do not depend on downstream stages and are not needed by upstream stages, so scheduling W into pipeline bubbles removes idle waiting without breaking synchronous updates.
3. **Why that matters:** Eliminates the feedback and dependency delay that forces upstream stages to sit idle while waiting for activation gradients to return from the end of the pipeline.
4. **Simple picture:** A car-wash line where workers cannot dry the next car until the polisher finishes; while waiting for the next car to return, a worker sweeps their own bay (W) instead of standing idle.
5. **What would disprove it:** If backward cannot be split into independent B and W kernels, or if W compute takes zero time relative to B, then Zero Bubble scheduling will leave the exact same (P-1)/(M+P-1) idle bubble as 1F1B.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** A bakery assembly line where one person mixes dough, another bakes, and a third frosts cakes; instead of baking all 20 cakes before frosting any (GPipe), they frost each cake as soon as it cools (1F1B) and wash their own bowls during wait gaps (W).
- **Where the analogy breaks:** Washing bowls does not affect the next batch's recipe, whereas W computes the exact weight gradients required before the optimizer step; also, a V-schedule assigns two non-adjacent stages (e.g., mixing and boxing) to the same worker.
- **Boundary / counterexample:** If the number of microbatches M is smaller than P, or if stage compute times are heavily imbalanced (e.g., uncompensated embedding/output layers), pipeline bubbles remain even with 1F1B or Zero Bubble.
- **Transfer puzzle:** A 4-stage pipeline runs with 8 microbatches using 1F1B, leaving a 3/(8+3) = 27.3% idle bubble, and activation memory is already near the GPU limit. *How can you cut the bubble toward zero without exceeding 1F1B's peak activation memory?*
  - *Strong answer:* Uses Zero Bubble B/W split combined with a Controllable Memory V-schedule (e.g., ZB-V / V-Half), assigning two symmetric stages per rank so W fills bubbles while peak activations stay at or below 1F1B.
  - *Common misconception:* Claims 1F1B reduces the pipeline bubble compared to GPipe, or that Zero Bubble requires asynchronous stale weights.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **GPipe** (run all pieces forward first, then all pieces backward, needing O(M) shelf space), **1F1B (One-Forward-One-Backward)** (alternate one forward and one backward piece to cap shelf space at O(P)), **Zero Bubble (B/W Split)** (split backward into urgent neighbor-feedback (B) and local cleanup (W) to fill wait gaps), **V-Schedule (ZBV / Controllable Memory)** (fold the line into a symmetric V so each worker holds two stages with less shelf space)
- **Source:** `raw-material/frontier-sources/zero-bubble-and-controllable-memory-pp.md` (SHA-256: `d4cbb3e50fff9e1f…`)
- **What proof does not establish:** The local frontier source and torchfeather pipeline_parallel.py establish the schedule structure and memory/bubble scaling formulas; actual hardware throughput depends on P2P interconnect latency and stage balance.
