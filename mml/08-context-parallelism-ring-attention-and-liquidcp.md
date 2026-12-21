# Context Parallelism, Ring Attention & LiquidCP

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** book, pass, ring, score, early, idle

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** How can multiple workers read a book that is too long for any single desk, without leaving early-chapter workers sitting idle?

Each worker holds one chapter of the book and passes notes around a ring while updating a running score. Because early chapters cannot peek at later chapters, workers holding early chapters finish fast and sit idle waiting at the ring. Splitting the work into balanced regions removes that idle wait when chapters have uneven rules.

## 5-Rung Why-Ladder (Fundamental Limit: `boundary_constraint`)
1. **What changed:** Ring Attention shards Q, K, V along the sequence dimension and rotates K, V blocks around a P-GPU ring using online softmax rescaling; LiquidCP decouples fine-grained attention region tasks from rigid ring steps (MegaRing / MegaDCP).
2. **Why it helps:** Online softmax lets each GPU compute exact attention incrementally without materializing the full SxS matrix, while task decoupling balances causal triangles and variable-length batches across GPUs.
3. **Why that matters:** Breaks the single-GPU sequence-length memory boundary and fixes the causal load-imbalance boundary where contiguous ring shards leave early ranks idle.
4. **Simple picture:** Four GPUs connected in a ring pass past-word blocks step by step; under causal rules, early-position GPUs finish quickly and wait on late-position GPUs until uneven triangular work is split into equal tasks.
5. **What would disprove it:** If attention is bidirectional (no causal mask) on fixed-length sequences, contiguous Ring Attention already has equal work per rank and LiquidCP task decoupling will show negligible load-balance gain.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** Four GPUs each hold a quarter of a 32,768-word document and pass key-value blocks around a ring; because causal masking blocks peeking ahead, GPU 0 finishes after 1 block while GPU 3 must score all 4 blocks unless tasks are rebalanced.
- **Where the analogy breaks:** This simplified step count omits online log-sum-exp rescaling needed to merge partial attention scores into an exact softmax output across ring steps.
- **Boundary / counterexample:** DeepSpeed Ulysses fails when context-parallel degree P exceeds the number of KV heads (n_kv), while naive contiguous Ring Attention suffers severe causal load imbalance unless paired with zig-zag/striped placement or LiquidCP.
- **Transfer puzzle:** A model with 8 KV heads is trained on 1M-token sequences across 16 GPUs using contiguous Ring Attention with causal masking. *Why can't Ulysses be used directly at P=16, and what bottleneck appears in contiguous Ring Attention?*
  - *Strong answer:* Notes that Ulysses requires P <= n_kv (16 > 8 violates the head-count boundary without duplicating KV), and contiguous Ring Attention leaves rank 0 doing 1/16th the causal compute of rank 15 unless zig-zag placement or LiquidCP MegaRing is used.
  - *Common misconception:* Assumes Ring Attention automatically balances work across all 16 GPUs because each GPU holds the same number of tokens.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **Ring Attention** (keep local queries stationary and pass key/value blocks around a circle using running softmax scores), **Online Softmax Rescaling** (updating the running max and sum as each new block arrives so partial scores stay exact), **DeepSpeed Ulysses** (all-to-all swap from sequence-split to head-split, bounded by the number of KV heads), **LiquidCP (MegaRing / MegaDCP)** (decoupling small attention region tasks from rigid ring steps to eliminate causal idle gaps)
- **Source:** `raw-material/frontier-sources/context-parallelism-ring-ulysses-liquidcp.md` (SHA-256: `412768dcef810966…`)
- **What proof does not establish:** The local frontier source and ring_attention.py establish the exact online softmax math, causal-skip imbalance, Ulysses n_kv head bound, and LiquidCP architecture; hardware speedups depend on sequence length and cluster topology.
