# Expert Parallelism, All-to-All Dispatch & Expert Tensor Parallelism — Clean Companion Writeup

> **Domain:** `umar-jamil-distributed-training-concepts-research` · **Fundamental Limit:** `waiting_or_movement` · **Status:** `draft_awaiting_meaning_review`

## 1. Plain-Language Takeaway
**Puzzle:** When specialists live on different machines, how do you send every question to the right specialist and bring the answers back without everyone waiting on one overloaded desk?

Each worker first trades quick headcounts so everyone knows how many items to send and receive, then ships each token directly to the desk holding its specialist. After the specialists finish, a second swap returns answers to their senders. Wait time shrinks only when tokens are balanced across desks and packed to hardware alignment.

## 2. 5-Rung Why-Ladder
1. **What changed:** ExpertParallel replaces dense AllReduce with a two-stage variable-split all_to_all_single dispatch/combine, Triton-based _permute alignment to multiples of 8, and optional ExpertTensorParallel (ETP) 2D sharding.
2. **Why it helps:** Sharding whole experts across EP ranks eliminates expert-weight duplication while variable-split All-to-All avoids fixed-capacity token drops, and ETP slices oversized experts across a 2D (ep, etp) sub-mesh.
3. **Why that matters:** Reduces the waiting or movement limit where cross-rank token transfers, uneven hot-expert queues, and unaligned memory blocks stall distributed MoE execution.
4. **Simple picture:** Mailroom clerks sort letters by destination zip code, swap mailbags directly with other branches, process each bag in neat bundles of eight, and swap replies back.
5. **What would disprove it:** If all ranks had to wait equally long regardless of token skew, or if unaligned token counts ran grouped matrix multiplies at full tensor-core speed without padding, data movement and alignment would not be the bottleneck.

## 3. Analogy & Where It Breaks
- **Familiar example:** A tax-prep office where each specialist handles different forms: receptionists count how many forms go to each desk, hand over bundles, and collect finished returns.
- **Where it breaks:** Paper clerks can process 11 forms as easily as 8, whereas GPU grouped matrix-multiply kernels require padding each expert's batch to a multiple of TOKEN_GROUP_ALIGN_SIZE_M=8.

## 4. Active-Recall Transfer Check
- **Scenario:** Four translation booths split 128 incoming sentences, but 80 of them request the same rare-language booth.
- **Question:** *Why does the whole team finish much later than the average of 32 sentences per booth, and what breaks if the network swap uses fixed 32-sentence slots?*
- **Strong answer:** Identifies that total latency is bounded by the 80-sentence straggler booth (waiting_or_movement), and fixed 32-slot swaps would drop 48 sentences while variable-split swaps preserve them at the cost of waiting.
- **Common misconception:** Assumes total time depends only on the average 32 sentences per booth or that All-to-All automatically balances compute across booths.
