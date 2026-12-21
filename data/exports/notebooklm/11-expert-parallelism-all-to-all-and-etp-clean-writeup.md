# Expert Parallelism, All-to-All Dispatch & Expert Tensor Parallelism — Clean Companion Writeup

> **Domain:** `umar-jamil-distributed-training-concepts-research` · **Fundamental Limit:** `waiting_or_movement` · **Status:** `draft_awaiting_meaning_review`

## 1. Plain-Language Takeaway
**Puzzle:** When specialists live on different GPUs, how do you send every word to the right specialist and bring the answers back without everyone waiting on one overloaded chip?

Each GPU first trades quick headcounts so everyone knows how many items to send and receive, then ships each word directly to the GPU holding its specialist. After the specialists finish, a second swap returns answers to their senders. Wait time shrinks only when words are balanced across GPUs and packed to hardware alignment.

## 2. 5-Rung Why-Ladder
1. **What changed:** ExpertParallel replaces dense AllReduce with a two-stage variable-split all_to_all_single dispatch/combine, Triton-based _permute alignment to multiples of 8, and optional ExpertTensorParallel (ETP) 2D sharding.
2. **Why it helps:** Sharding whole experts across EP ranks eliminates expert-weight duplication while variable-split All-to-All avoids fixed-capacity token drops, and ETP slices oversized experts across a 2D (ep, etp) sub-mesh.
3. **Why that matters:** Reduces the waiting or movement limit where cross-rank token transfers, uneven hot-expert queues, and unaligned memory blocks stall distributed MoE execution.
4. **Simple picture:** GPUs exchange word counts, ship each word directly to the chip holding its assigned specialist, pad each specialist's batch to a multiple of 8 rows for fast matrix math, and ship the answers back.
5. **What would disprove it:** If all ranks had to wait equally long regardless of token skew, or if unaligned token counts ran grouped matrix multiplies at full tensor-core speed without padding, data movement and alignment would not be the bottleneck.

## 3. Analogy & Where It Breaks
- **Familiar example:** Across 4 GPUs each sending 32 words, if GPU 2 receives 35 words while GPU 0 receives 31, all GPUs wait on GPU 2's 35-word queue, and GPU 0's 31 words must be padded up to 48 rows to satisfy multiple-of-8 matrix hardware.
- **Where it breaks:** This simplified 4-GPU example omits the two-stage variable-split all_to_all_single exchange and optional 2D ExpertTensorParallel slicing when a single expert exceeds one GPU's memory.

## 4. Active-Recall Transfer Check
- **Scenario:** Four translation booths split 128 incoming sentences, but 80 of them request the same rare-language booth.
- **Question:** *Why does the whole team finish much later than the average of 32 sentences per booth, and what breaks if the network swap uses fixed 32-sentence slots?*
- **Strong answer:** Identifies that total latency is bounded by the 80-sentence straggler booth (waiting_or_movement), and fixed 32-slot swaps would drop 48 sentences while variable-split swaps preserve them at the cost of waiting.
- **Common misconception:** Assumes total time depends only on the average 32 sentences per booth or that All-to-All automatically balances compute across booths.
