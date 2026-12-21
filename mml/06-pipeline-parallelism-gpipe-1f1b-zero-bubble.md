# Pipeline Parallelism: GPipe, 1F1B & Zero Bubble

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** chain, slice, wait, gap, memory, split

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** Why do GPUs in a staged layer chain sit idle waiting for downstream work to come back, and how can you fill those empty gaps without running out of memory?

A chain of GPUs sits idle because earlier stages must wait for later ones to pass a slice forward and send error signals back. Splitting the backward job into two parts lets a GPU run local weight nudges during the wait gap instead of sitting still. Folding the chain into a V shape also shrinks the memory needed for half-finished slices.

## 5-Rung Why-Ladder (Fundamental Limit: `feedback_or_delay`)
1. **What changed:** 1F1B interleaves forward and backward microbatches to bound activation memory at O(P) instead of GPipe's O(M), Zero Bubble splits backward into activation gradient (B) and weight gradient (W) to pack W into idle gaps, and V-schedules fold two stages per device in a symmetric V.
2. **Why it helps:** Weight gradients (W) do not depend on downstream stages and are not needed by upstream stages, so scheduling W into pipeline bubbles removes idle waiting without breaking synchronous updates.
3. **Why that matters:** Eliminates the feedback and dependency delay that forces upstream stages to sit idle while waiting for activation gradients to return from the end of the pipeline.
4. **Simple picture:** Four GPUs arranged in a chain pass data slices forward and error signals back; while an earlier GPU waits for the next error signal to return, it computes local weight updates in the empty time slot instead of idling.
5. **What would disprove it:** If backward cannot be split into independent B and W kernels, or if W compute takes zero time relative to B, then Zero Bubble scheduling will leave the exact same (P-1)/(M+P-1) idle bubble as 1F1B.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** In a 4-GPU layer chain processing 8 data slices, alternating forward and backward slices caps saved inputs at 4 instead of 8, and splitting backward work lets each GPU compute local weight nudges during the 27.27% wait window to cut idle time to 4.0%.
- **Where the analogy breaks:** This simplified count assumes equal forward, activation-backward, and weight-backward step times and ignores inter-stage network latency and memory fragmentation.
- **Boundary / counterexample:** If the number of microbatches M is smaller than P, or if stage compute times are heavily imbalanced (e.g., uncompensated embedding/output layers), pipeline bubbles remain even with 1F1B or Zero Bubble.
- **Transfer puzzle:** A 4-stage pipeline runs with 8 microbatches using 1F1B, leaving a 3/(8+3) = 27.3% idle bubble, and activation memory is already near the GPU limit. *How can you cut the bubble toward zero without exceeding 1F1B's peak activation memory?*
  - *Strong answer:* Uses Zero Bubble B/W split combined with a Controllable Memory V-schedule (e.g., ZB-V / V-Half), assigning two symmetric stages per rank so W fills bubbles while peak activations stay at or below 1F1B.
  - *Common misconception:* Claims 1F1B reduces the pipeline bubble compared to GPipe, or that Zero Bubble requires asynchronous stale weights.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **GPipe** (run all pieces forward first, then all pieces backward, needing O(M) shelf space), **1F1B (One-Forward-One-Backward)** (alternate one forward and one backward piece to cap shelf space at O(P)), **Zero Bubble (B/W Split)** (split backward into urgent neighbor-feedback (B) and local cleanup (W) to fill wait gaps), **V-Schedule (ZBV / Controllable Memory)** (fold the line into a symmetric V so each worker holds two stages with less shelf space)
- **Source:** `raw-material/frontier-sources/zero-bubble-and-controllable-memory-pp.md` (SHA-256: `d4cbb3e50fff9e1f…`)
- **What proof does not establish:** The local frontier source and torchfeather pipeline_parallel.py establish the schedule structure and memory/bubble scaling formulas; actual hardware throughput depends on P2P interconnect latency and stage balance.
