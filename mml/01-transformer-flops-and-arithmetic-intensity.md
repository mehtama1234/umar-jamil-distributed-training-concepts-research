# Model Architecture, Parameters & Arithmetic Intensity

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** math, fetch, batch, wait, reuse

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** Why can a fast processor sit mostly idle when generating one word at a time, even though it runs at full speed when reading a whole page?

A chip can only do math after it finishes the fetch of weights from slow main memory. When you group many words in a batch, you reuse each fetched weight across many calculations so the math units stay busy. When you generate one word at a time, you fetch the entire weight table just to use it once, so the chip must wait on memory. That changes as soon as you batch enough requests together so reuse outpaces the fetch time.

## 5-Rung Why-Ladder (Fundamental Limit: `waiting_or_movement`)
1. **What changed:** Partitioned model parameters into active vs. sparse sets in get_nparams_and_flops and compared total arithmetic operations (6ND + attention) against memory bytes moved per step.
2. **Why it helps:** Comparing operations per byte moved against the chip's compute-to-bandwidth ratio tells us whether adding faster math cores or shrinking memory traffic will speed up a step.
3. **Why that matters:** Every matrix multiply must move weights and activations from slow off-chip memory into fast on-chip buffers before any arithmetic can happen.
4. **Simple picture:** A GPU loading a multi-gigabyte weight table across slow memory wires for a single word spends almost all its time waiting on the wires, whereas loading that same table once for thousands of words keeps the math units busy.
5. **What would disprove it:** Double the batch size during single-token generation while keeping model size fixed; if time per step stays flat instead of barely rising, the step was limited by arithmetic rather than byte movement.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** Reading a 4,096-word page on a GPU reuses every fetched weight 4,096 times, whereas generating 1 reply word fetches the exact same weight table from slow chip memory just to use it once.
- **Where the analogy breaks:** This simplified contrast assumes batch size can grow freely; on a real GPU, larger batches eventually hit chip memory limits for saved forward activations and cached past-word lists.
- **Boundary / counterexample:** Counting only FLOPs breaks down at small batch sizes (such as single-request decoding) or for tiny un-fused elementwise kernels where latency is dominated by memory bandwidth and kernel launch overhead.
- **Transfer puzzle:** A warehouse robot can pack 100 boxes per minute, but its elevator only brings 2 boxes per minute from the basement. *If you buy a robot that packs 500 boxes per minute, how much faster will orders ship, and what change actually fixes the bottleneck?*
  - *Strong answer:* Predicts shipping speed stays stuck at 2 boxes per minute because the elevator (movement) is the limit, and explains that widening the elevator or batching trips fixes it.
  - *Common misconception:* Assumes a 5x faster packer always yields 5x higher total throughput.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **Arithmetic Intensity** (ratio of math operations performed to bytes fetched from memory), **Roofline Ridge Point** (the exact reuse threshold where a chip switches from waiting on memory to saturating math units), **Active Parameters (N_active)** (weights actually fetched and multiplied for a single token in a sparse model)
- **Source:** `raw-material/torchfeather/torchfeather/model/model_args.py` (SHA-256: `2d1267e4ca2c6a0b…`)
- **What proof does not establish:** get_nparams_and_flops computes theoretical FLOPs per token and active parameter counts, but does not directly profile kernel-level HBM traffic or cache hit rates on physical GPUs.
