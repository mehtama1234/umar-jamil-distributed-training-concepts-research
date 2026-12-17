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
