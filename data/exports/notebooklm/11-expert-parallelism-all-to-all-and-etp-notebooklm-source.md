# umar-jamil-distributed-training-concepts-research — Expert Parallelism, All-to-All Dispatch & Expert Tensor Parallelism

# Deep Survey 11: Sending Tokens to Experts Across GPUs (Expert Parallelism and All-to-All)

- **Slug:** `11-expert-parallelism-all-to-all-and-etp`
- **Primary Local Sources:**
  - `raw-material/torchfeather/torchfeather/distributed/expert_parallel.py`
  - `raw-material/torchfeather/torchfeather/model/moe/utils.py`
  - `raw-material/torchfeather/torchfeather/model/moe/kernels.py`
  - `raw-material/frontier-sources/moe-deepseek-v3-aux-free-and-ep.md`
- **Fundamental Limit:** `waiting_or_movement`
- **Cross-Course & Lesson Connections:**
  - `mit-65840-distributed-systems-concepts-research`: `sharding-and-hot-key-skew`
  - `stanford-cs149-parallel-computing-concepts-research`: `dynamic-work-stealing-load-balance`

---

## 1. Plain-Language Problem & First-Principles Cause-and-Effect

In a Mixture-of-Experts (MoE) layer with dozens or hundreds of experts, storing all experts on every GPU wastes memory. On the other hand, slicing each small expert across GPUs with Tensor Parallelism shrinks each matrix multiply into tiny pieces that starve the math circuits.

**Expert Parallelism (EP)** puts whole experts on different GPUs: each EP GPU holds `num_local_experts = num_experts // ep_degree` complete experts. Because a token sitting on GPU 0 might need an expert living on GPU 3, every MoE layer performs **two all-to-all exchanges**:
1. **Dispatch (`_token_dispatch`):** Every GPU sends each token to whichever GPU owns its chosen expert.
2. **Combine (`_token_combine`):** After the experts finish, every GPU sends the processed tokens back to their original GPUs.

This hits the **`waiting_or_movement`** limit in two ways:
1. **Dynamic network traffic:** Every GPU must send and receive variable numbers of tokens on every step.
2. **Straggler waiting from skew:** Even if the average GPU receives $32$ tokens, one GPU holding a popular expert might receive $35$ tokens while another receives $29$. Because all GPUs must wait at the combine step, the entire cluster runs at the speed of the busiest GPU ($9.38\%$ straggler overhead in our lab example).
3. **Tile alignment padding:** Fast GPU grouped matrix-multiply kernels (`torch._grouped_mm`) require each expert's row count to be a multiple of $8$. Padding irregular token counts up to multiples of $8$ adds dummy zero rows ($48$ aligned rows vs $31$ real tokens on GPU 0 in our lab—a $54.84\%$ padding overhead at small batch sizes).

---

## 2. Verified Local Implementation Details (`torchfeather`)

In `raw-material/torchfeather/torchfeather/distributed/expert_parallel.py`, `model/moe/utils.py`, and `model/moe/kernels.py`, `torchfeather` avoids dropping tokens by using variable-length `all_to_all_single_autograd`:

1. **Splitting Tokens Across Tensor GPUs (`ReordererSequenceParallel`):**
   When `ep_mesh` is active and `etp_enabled=False`, EP borrows GPUs from Tensor Parallelism. `ReordererSequenceParallel` splits `(batch_size * seq_len, top_k)` across `tp_mesh` so each GPU handles `batch_size * seq_len // tp_degree` tokens before `TokenReorderer` sorts them by global expert ID.
2. **Exchanging Row Counts First (`_token_dispatch`):**
   Each GPU sends its `num_tokens_per_expert` counts (`ep_degree * num_local_experts`) via `all_to_all_single` (awaited with `wait_tensor`) so every GPU learns `output_splits`—the exact number of token rows it will receive from each peer. In the `expert_parallel.py` worked example (`dp_shard=4, tp=2, ep=4, top_k=4, 16 tokens, 12 experts`), GPU 0 sends `[8, 8, 10, 6]` ($32$ rows), while GPUs 0–3 receive **`31, 29, 35, and 33`** rows respectively.
3. **Moving Tokens, Reordering, and Padding to Multiples of 8 (`_permute`):**
   `all_to_all_single_autograd` moves the token vectors grouped by *sender GPU*. A Triton GPU kernel (`generate_permute_indices` in `kernels.py`) reorders those rows so they are grouped by *local expert ID*, and pads each local expert's row count to a multiple of `TOKEN_GROUP_ALIGN_SIZE_M = 8` (pointing padding slots to a dummy zero row at index `-1`).
4. **Grouped Multiply, Unpad, and Return (`_token_combine`):**
   `GroupedExperts` runs `torch._grouped_mm` across the aligned local experts. `_unpermute` strips the dummy zero rows and puts tokens back in sender order, and a second `all_to_all_single_autograd` (with swapped `input_splits` and `output_splits`) returns every result to its home GPU.
5. **Combining EP with Expert Tensor Parallelism (`apply_moe_ep_tp` in `expert_parallel.py`):**
   - **TP-only (`ep_mesh=None`):** Slices `w1`/`w3` (`Shard(1)`) and `w2` (`Shard(2)`) across `tp_mesh`.
   - **EP without ETP (`etp_enabled=False`):** Splits experts across `ep_mesh` (`Shard(0)`), and splits tokens across `tp_mesh`.
   - **EP + ETP (`ExpertTensorParallel`):** Uses the 2D `("ep", "etp")` sub-grid (`Shard(0)` on `ep`, `Shard(1)`/`Shard(2)` on `etp`), allowing very large experts to be both spread across EP GPUs and sliced across ETP GPUs, while marking `routed_input` as `Partial()` in backward so gradients sum across `etp_mesh`.

---

## 3. Three-Lens Reality Check & Gap Diagnosis

| Lens | Verified Finding |
| :--- | :--- |
| **Academia** | Variable-length `AllToAll` token dispatch has the same tail-latency physics as a distributed database shuffle (`mit-65840`): total step time is governed by $\max_r \text{tokens}(r)$, not the mean. |
| **Industrial Research Labs** | DeepSeek-V3 overlaps `AllToAll` dispatch/combine with shared-expert math and dual-microbatch pipelines, pairing EP with aux-free balancing to bound skew without dropping tokens. |
| **Industry Production** | Without `TOKEN_GROUP_ALIGN_SIZE_M = 8` padding, grouped matrix-multiply kernels miss hardware tile boundaries; without careful `non_blocking` handling of `input_splits`/`output_splits` CPU-GPU syncs, the CPU stalls the dispatch pipeline. |
| **Gap Diagnosis** | Textbook diagrams often show `AllToAll` sending equal-sized blocks. In real routed MoE layers, variable routing splits force a two-step metadata-then-payload exchange, row-count padding to multiples of 8, and straggler waiting on the hottest rank. |

---

## 4. Falsifiable Disproof Test

Replay the `expert_parallel.py` 4-GPU routing matrix (`[8, 8, 10, 6]` from GPU 0; received totals `[31, 29, 35, 33]`), and pad each local expert's token count to a multiple of `8`. Measure straggler wait (`(max - mean) / mean`) and alignment padding overhead (`(aligned - real) / real`). If every GPU finishes in `32` tokens of time (`0%` skew overhead) or requires `0` padding rows, the `waiting_or_movement` skew-and-alignment explanation is falsified.

---

# Expert Parallelism, All-to-All Dispatch & Expert Tensor Parallelism

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** send, wait, pack, pad, return

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** When specialists live on different GPUs, how do you send every word to the right specialist and bring the answers back without everyone waiting on one overloaded chip?

Each GPU first trades quick headcounts so everyone knows how many items to send and receive, then ships each word directly to the GPU holding its specialist. After the specialists finish, a second swap returns answers to their senders. Wait time shrinks only when words are balanced across GPUs and packed to hardware alignment.

## 5-Rung Why-Ladder (Fundamental Limit: `waiting_or_movement`)
1. **What changed:** ExpertParallel replaces dense AllReduce with a two-stage variable-split all_to_all_single dispatch/combine, Triton-based _permute alignment to multiples of 8, and optional ExpertTensorParallel (ETP) 2D sharding.
2. **Why it helps:** Sharding whole experts across EP ranks eliminates expert-weight duplication while variable-split All-to-All avoids fixed-capacity token drops, and ETP slices oversized experts across a 2D (ep, etp) sub-mesh.
3. **Why that matters:** Reduces the waiting or movement limit where cross-rank token transfers, uneven hot-expert queues, and unaligned memory blocks stall distributed MoE execution.
4. **Simple picture:** GPUs exchange word counts, ship each word directly to the chip holding its assigned specialist, pad each specialist's batch to a multiple of 8 rows for fast matrix math, and ship the answers back.
5. **What would disprove it:** If all ranks had to wait equally long regardless of token skew, or if unaligned token counts ran grouped matrix multiplies at full tensor-core speed without padding, data movement and alignment would not be the bottleneck.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** Across 4 GPUs each sending 32 words, if GPU 2 receives 35 words while GPU 0 receives 31, all GPUs wait on GPU 2's 35-word queue, and GPU 0's 31 words must be padded up to 48 rows to satisfy multiple-of-8 matrix hardware.
- **Where the analogy breaks:** This simplified 4-GPU example omits the two-stage variable-split all_to_all_single exchange and optional 2D ExpertTensorParallel slicing when a single expert exceeds one GPU's memory.
- **Boundary / counterexample:** Variable-split All-to-All requires a device-to-host sync on output_splits and creates straggler stalls if routing is heavily skewed; when experts are too large for one GPU, ETP=1 fails memory limits unless ETP=TP is enabled.
- **Transfer puzzle:** Four translation booths split 128 incoming sentences, but 80 of them request the same rare-language booth. *Why does the whole team finish much later than the average of 32 sentences per booth, and what breaks if the network swap uses fixed 32-sentence slots?*
  - *Strong answer:* Identifies that total latency is bounded by the 80-sentence straggler booth (waiting_or_movement), and fixed 32-slot swaps would drop 48 sentences while variable-split swaps preserve them at the cost of waiting.
  - *Common misconception:* Assumes total time depends only on the average 32 sentences per booth or that All-to-All automatically balances compute across booths.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **ExpertParallel (all_to_all_single_autograd)** (Direct rank-to-rank token swap that sends each token only to the desk owning its chosen expert.), **TOKEN_GROUP_ALIGN_SIZE_M = 8** (The block-size packing rule ensuring every local expert's token count is a multiple of 8 for grouped GEMM.), **ExpertTensorParallel (ETP)** (Slicing each individual expert's weight matrices across a 2D (ep, etp) sub-mesh when one desk is too small.)
- **Source:** `raw-material/torchfeather/torchfeather/distributed/expert_parallel.py` (SHA-256: `afed23eca13e203a…`)
- **What proof does not establish:** Does not measure physical InfiniBand/NVLink All-to-All latency on hardware; establishes the exact split computation, 31/29/35/33 skew example, Triton permutation padding, and ETP 2D sharding.
