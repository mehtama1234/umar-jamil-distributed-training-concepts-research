# Deep Survey 11: Expert Parallelism, All-to-All Dispatch & Expert Tensor Parallelism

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

## 1. Why Expert Parallelism Hits the `waiting_or_movement` Limit

In dense models, Tensor Parallelism (`TP`) slices every FFN layer across ranks and requires an `AllReduce` per block. In MoE models with `num_experts` experts (e.g., 12 to 256+), replicating all experts on every rank wastes HBM, while pure `TP` slices each small expert into tiny, bandwidth-starved GEMMs.

**Expert Parallelism (`EP`)** shards experts along the expert dimension (`Shard(0)` in `ExpertParallel._partition_fn`) so each EP rank holds `num_local_experts = num_experts // ep_degree` whole experts. Because any token on any rank can route to an expert living on any other rank, `EP` replaces `AllReduce` with **two dynamic `AllToAll` collectives** (`_token_dispatch` before `GroupedExperts`, `_token_combine` after `GroupedExperts`). The fundamental bottleneck is **data movement across the interconnect** and **straggler waiting** when hot experts receive more tokens than other ranks.

---

## 2. Exact Two-Stage All-to-All & Alignment Mechanics in `torchfeather`

In `raw-material/torchfeather/torchfeather/distributed/expert_parallel.py` and `model/moe/utils.py`, `torchfeather` avoids fixed-capacity token dropping by using **variable-split `all_to_all_single_autograd`**:

1. **Sequence-Parallel Token Splitting (`ReordererSequenceParallel`):**
   When `ep_mesh` is enabled and `etp_enabled=False`, `EP` borrows from `TP`. `ReordererSequenceParallel` splits `(batch_size * seq_len, top_k)` across `tp_mesh` so each rank processes `batch_size * seq_len // tp_degree` tokens before `TokenReorderer` sorts them by global expert ID.
2. **Metadata All-to-All (`_token_dispatch`):**
   Each rank sends its `num_tokens_per_expert` histogram (`ep_degree * num_local_experts`) via `all_to_all_single` (awaited with `wait_tensor`) to learn `output_splits`—the exact number of rows it will receive from every peer rank. In the `expert_parallel.py` worked example (`dp_shard=4, tp=2, ep=4, top_k=4, 16 tokens, 12 experts`), each rank sends 32 local rows, but ranks 0–3 receive **31, 29, 35, and 33** rows respectively—demonstrating how routing skew creates unequal rank workloads.
3. **Payload All-to-All + Local Permutation & Alignment (`_permute`):**
   `all_to_all_single_autograd` moves the hidden states in source-major order. `_permute` (using Triton kernel `generate_permute_indices`) reorders rows into **local-expert-major** order and pads each local expert's token count to a multiple of `TOKEN_GROUP_ALIGN_SIZE_M = 8` (appending a dummy zero row at index `-1` for padding).
4. **Grouped GEMM & Unpermute + Combine (`_token_combine`):**
   `GroupedExperts` runs `torch._grouped_mm` over the aligned local experts. `_unpermute` scatters outputs back to source-major order (dropping the dummy zero row), and a symmetric `all_to_all_single_autograd` with swapped splits (`self.input_splits`, `self.output_splits`) returns results to the originating ranks.

---

## 3. Composing `EP` with Expert Tensor Parallelism (`ETP`) & `FSDP`

`apply_moe_ep_tp` in `expert_parallel.py` supports three modes:
- **TP-only (`ep_mesh=None`):** `TensorParallel` slices `w1`/`w3` (`Shard(1)`) and `w2` (`Shard(2)`) across `tp_mesh`.
- **EP without ETP (`etp_enabled=False`):** `ExpertParallel` shards experts across `ep_mesh` (`Shard(0)`), while `ReordererSequenceParallel` splits tokens across `tp_mesh`.
- **EP + ETP (`ExpertTensorParallel`):** Uses the 2D `("ep", "etp")` sub-mesh (`Shard(0)` on `ep`, `Shard(1)`/`Shard(2)` on `etp`), enabling experts too large for a single GPU's HBM to be both distributed across EP ranks and sliced across ETP ranks, while marking `routed_input` as `Partial()` in backward so gradients reduce cleanly across `etp_mesh`.

---

## 4. 3-Lens Triangulation

- **Academia:** Variable-length `AllToAll` dispatch is isomorphic to distributed hash-join / MapReduce shuffle (`mit-65840`: `sharding-and-hot-key-skew`), where tail latency is bounded by $\max_r \text{tokens}(r)$ rather than the mean.
- **Industrial Lab:** DeepSeek-V3 overlaps `AllToAll` dispatch/combine with computation (e.g., shared-expert FFN and dual-pipe communication-computation overlap) and pairs `EP` with aux-free balancing to bound skew without dropping tokens.
- **Industry Production:** Without `TOKEN_GROUP_ALIGN_SIZE_M` alignment, grouped GEMM kernels cannot hit tensor-core tile boundaries; without `input_splits`/`output_splits` D2H sync awareness (`non_blocking=True` vs `False`), CPU-GPU synchronization bubbles stall the dispatch pipeline.
