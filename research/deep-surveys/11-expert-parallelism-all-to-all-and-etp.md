# Deep Survey 11: Sending Words to Specialists Across Chips

**Why does sending words directly to specialist chips add +9.38% straggler waiting and +54.84% zero-row padding even when total load looks balanced?**

Storing hundreds of specialists on every chip overflows memory, while slicing each small specialist across chips shrinks matrix multiplies into tiny pieces that starve math units. Placing whole specialists on different chips means each chip sends each word-piece directly to whichever chip owns its chosen specialist, then receives processed answers back (`waiting_or_movement`).

Even with variable-length exchanges that drop zero words, routing skew leaves one chip receiving **`35`** word-pieces while peers receive `31`, `29`, and `33` (`32.0` mean). Because every chip must wait at the return barrier, the entire cluster runs at the speed of the busiest chip (**`+9.38%`** straggler wait). Worse, fast grouped matrix-multiply kernels require each local specialist's row count to be a multiple of **`8`**, forcing Chip 0 to pad `31` real word-pieces up to **`48`** aligned matrix rows (**`+54.84%`** padding overhead).

## How Expert Parallelism (EP), AllToAll Dispatch, and Expert Tensor Parallelism (ETP) Work

In `raw-material/torchfeather/torchfeather/distributed/expert_parallel.py`, `model/moe/utils.py`, and `model/moe/kernels.py`, `torchfeather` avoids dropping tokens using variable-length `all_to_all_single_autograd`:
1. **Splitting Tokens Across Tensor GPUs (`ReordererSequenceParallel`):** When `ep_mesh` is active and `etp_enabled=False`, **EP** borrows graphics chips (**GPUs**) from Tensor Parallelism (**TP**). `ReordererSequenceParallel` splits `(batch_size * seq_len, top_k)` across `tp_mesh` before `TokenReorderer` sorts tokens by global expert ID.
2. **Exchanging Row Counts First (`_token_dispatch`):** Each GPU sends its `num_tokens_per_expert` counts (`ep_degree * num_local_experts`) via `all_to_all_single` (awaited with `wait_tensor`) so every GPU learns `output_splits`. In the `expert_parallel.py` worked example (`dp_shard=4, tp=2, ep=4, top_k=4, 16 tokens, 12 experts`), GPU 0 sends `[8, 8, 10, 6]` (`32` rows), while GPUs 0–3 receive **`31, 29, 35, and 33`** rows.
3. **Moving Tokens, Reordering, and Align-8 Padding (`_permute`):** `all_to_all_single_autograd` moves token vectors grouped by sender GPU. A Triton GPU kernel (`generate_permute_indices` in `kernels.py`) reorders rows by local expert ID and pads each local expert's count to a multiple of `TOKEN_GROUP_ALIGN_SIZE_M = 8` (pointing padding slots to dummy zero row `-1`).
4. **Grouped Multiply, Unpad, and Return (`_token_combine`):** `GroupedExperts` runs `torch._grouped_mm` across aligned local experts. `_unpermute` strips dummy zero rows, and a second `all_to_all_single_autograd` returns results to their home GPUs.
5. **Combining EP with ETP (`apply_moe_ep_tp`):** Supports TP-only (`ep_mesh=None`), EP without ETP (`etp_enabled=False`), and 2D `("ep", "etp")` (`ExpertTensorParallel`, marking `routed_input` as `Partial()` in backward so gradients sum across `etp_mesh`).

## Why Variable-Length Shuffles Are Governed by Tail Skew and Kernel Alignment

| Lens | Verified Finding |
| :--- | :--- |
| **Academia** | Variable-length `AllToAll` token dispatch has the same tail-latency physics as a distributed database shuffle (`mit-65840`): total step time is governed by $\max_r \text{tokens}(r)$, not the mean. |
| **Industrial Research Labs** | DeepSeek-V3 overlaps `AllToAll` dispatch/combine with shared-expert math and dual-microbatch pipelines, pairing EP with aux-free balancing to bound skew without dropping tokens. |
| **Industry Production** | Without `TOKEN_GROUP_ALIGN_SIZE_M = 8` padding, grouped matrix-multiply kernels miss hardware tile boundaries; without careful `non_blocking` handling of `input_splits`/`output_splits` CPU-GPU syncs, the CPU stalls the dispatch pipeline. |
| **Gap Diagnosis** | Textbook diagrams often show `AllToAll` sending equal-sized blocks. In real routed **MoE** layers, variable routing splits force a two-step metadata-then-payload exchange, row-count padding to multiples of 8, and straggler waiting on the hottest rank. |

## Disproof Test: Skewed Routing Must Produce +9.38% Straggler Wait and +54.84% Align-8 Padding

Replay the `expert_parallel.py` 4-GPU routing matrix (`[8, 8, 10, 6]` from GPU 0; received totals `[31, 29, 35, 33]`), and pad each local expert's token count to a multiple of `8`. Measure straggler wait (`(max - mean) / mean`) and alignment padding overhead (`(aligned - real) / real`). If every GPU finishes in `32` tokens of time (`0%` skew overhead) or requires `0` padding rows, the `waiting_or_movement` skew-and-alignment explanation is falsified.

## Verified Local Sources for Specialist Dispatch and Alignment
- **Slug:** `11-expert-parallelism-all-to-all-and-etp` | **Fundamental Limit:** `waiting_or_movement`
- `raw-material/torchfeather/torchfeather/distributed/expert_parallel.py`
- `raw-material/torchfeather/torchfeather/model/moe/utils.py`
- `raw-material/torchfeather/torchfeather/model/moe/kernels.py`
- `raw-material/frontier-sources/moe-deepseek-v3-aux-free-and-ep.md`
- **Cross-Course Links:** `mit-65840-distributed-systems-concepts-research` (`sharding-and-hot-key-skew`), `stanford-cs149-parallel-computing-concepts-research` (`dynamic-work-stealing-load-balance`)
