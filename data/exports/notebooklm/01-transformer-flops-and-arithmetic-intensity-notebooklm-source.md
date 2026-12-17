# umar-jamil-distributed-training-concepts-research — Model Architecture, Parameters & Arithmetic Intensity

# Deep Survey 01: Model Architecture, Parameters & Arithmetic Intensity

- **Slug:** `01-transformer-flops-and-arithmetic-intensity`
- **Primary Local Sources:**
  - `raw-material/torchfeather/torchfeather/model/model_args.py` (SHA-256: `2d1267e4ca2c6a0b71c01cc22934e3447ea30ec8e8597cb029f687c6e6bc4dd2`)
  - `raw-material/torchfeather/torchfeather/model/model.py` (lines 325–454: `TransformerBlock`, `DeepSeekV3Model`)
- **Fundamental Limit:** `waiting_or_movement`
- **Cross-Course & Lesson Connections:**
  - `stanford-cs336-lm-from-scratch-concepts-research`: `gpu-arithmetic-intensity-and-flash-attention`
  - `berkeley-ee290-scalable-ai-concepts-research`: `roofline-io-and-kernel-tiling`
  - `mit-65940-efficient-ai-concepts-research`: `roofline-io-aware-gpu-execution`

---

## 1. Verified Local Implementation Details (`torchfeather`)

In `raw-material/torchfeather/torchfeather/model/model_args.py`, `DeepSeekV3ModelArgs` defines the reference model configuration:
- `dim = 2048`, `inter_dim = 10944`, `moe_inter_dim = 1408`, `n_layers = 27`, `n_dense_layers = 1`, `n_heads = 16`, `vocab_size = 102400`, `max_seq_len = 4096 * 4` (16,384).
- MLA dimensions: `kv_lora_rank = 512`, `qk_nope_head_dim = 128`, `qk_rope_head_dim = 64`, `v_head_dim = 128`.

In `DeepSeekV3ModelArgs.get_nparams_and_flops(self, model, seq_len)` (`model_args.py` lines 39–81):
1. **Parameter Partitioning:** Parameters are bucketed into `nparams_embedding`, `nparams_dense`, `nparams_moe_router`, `nparams_shared_experts`, and `nparams_experts`. Active sparse parameters count only routed experts actually executed per token:
   `nparams_sparse_active = nparams_moe_router + nparams_shared_experts + nparams_experts * top_k // num_experts`.
2. **FLOPs-per-Token Accounting (`model_args.py` lines 76–79):**
   ```python
   head_dims = self.qk_nope_head_dim + self.qk_rope_head_dim + self.v_head_dim
   num_flops_per_token = (
       6 * (nparams_dense - nparams_embedding + nparams_sparse_active)
       + 6 * n_layers * n_heads * head_dims * seq_len
   )
   ```
   The first term (`6 * N_active`) captures forward (`2 * N_active`) plus backward (`4 * N_active`: activation gradient + weight gradient) matrix-multiply FLOPs per token, excluding embedding lookups. The second term (`6 * n_layers * n_heads * head_dims * seq_len`) captures the quadratic $O(S^2)$ attention score and context-aggregation FLOPs across all layers during training.

In `raw-material/torchfeather/torchfeather/model/model.py` (`TransformerBlock`, lines 325–366), layer 0 (`layer_id < n_dense_layers`) uses a dense SwiGLU `FeedForward(dim, inter_dim)`, while layers 1–26 use `MoE(moe_args, dim, moe_inter_dim)` with pre-norm `RMSNorm` and residual connections.

---

## 2. Three-Lens Triangulation & Gap Diagnosis

| Lens | Core Signal |
| :--- | :--- |
| **Academia** | Chinchilla scaling ($C \approx 6ND$) measures total arithmetic operations, while the hardware **Roofline model** bounds achieved throughput by $\min(\text{Peak FLOP/s},\; \text{Arithmetic Intensity} \times \text{Memory Bandwidth})$. |
| **Industrial Research Labs** | Frontier MoE architectures (e.g., DeepSeek-V3) decouple *total parameters* (capacity) from *active parameters per token* (`nparams_dense + nparams_sparse_active`) so training FLOPs scale with active weights, while attention FLOPs scale linearly with `seq_len` per token. |
| **Industry Production** | Prefill (long prompt, large $B \times S$ GEMMs) sits above the GPU ridge point (compute-bound), whereas autoregressive single-token decode ($S_{\text{step}} = 1$) streams all active weights and the KV cache from HBM for ~2 FLOPs/element, landing far below the ridge point (HBM-bandwidth-bound). |
| **Gap Diagnosis** | Counting only FLOPs ($6ND$) predicts training cost reasonably well at large batch sizes, *but* mispredicts inference latency and small-batch MoE routing overhead because hardware spends most cycles **waiting on byte movement** from HBM rather than saturating tensor cores. |

---

## 3. First-Principles Mechanism & Fundamental Limit

- **Fundamental Limit:** `waiting_or_movement` — every matrix multiply must move weights and activations across the memory hierarchy (HBM $\leftrightarrow$ SRAM/registers) before arithmetic units can compute.
- **Arithmetic Intensity ($I$):** $I = \frac{\text{FLOPs}}{\text{Bytes Moved}}$. For a matrix multiply $(M \times K) \times (K \times N)$ in BF16 (2 bytes/element):
  $$I = \frac{2MNK}{2(MK + KN + MN)} = \frac{MNK}{MK + KN + MN}.$$
  When batch-token count $M$ is large (training / prefill), $I \approx \min(K, N)$ or $M$, easily exceeding a modern GPU ridge point (e.g., $\sim 295$ FLOP/byte on H100 SXM FP16/BF16). When $M = 1$ (single-request decode), $I \approx 1$ FLOP/byte—tensor cores sit >99% idle waiting on HBM.
- **Disproof Test:** Increase batch size $M$ during decode (or fuse/quantize weights to shrink bytes moved) while holding FLOPs constant; if tokens-per-second scales linearly with $M$ (until reaching the ridge point) rather than staying flat, the workload was limited by byte movement, not arithmetic capacity.

---

# Model Architecture, Parameters & Arithmetic Intensity

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** math, fetch, batch, wait, reuse

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** Why can a fast processor sit mostly idle when generating one word at a time, even though it runs at full speed when reading a whole page?

A chip can only do math after it finishes the fetch of weights from slow main memory. When you group many words in a batch, you reuse each fetched weight across many calculations so the math units stay busy. When you generate one word at a time, you fetch the entire weight table just to use it once, so the chip must wait on memory. That changes as soon as you batch enough requests together so reuse outpaces the fetch time.

## 5-Rung Why-Ladder (Fundamental Limit: `waiting_or_movement`)
1. **What changed:** Partitioned model parameters into active vs. sparse sets in get_nparams_and_flops and compared total arithmetic operations (6ND + attention) against memory bytes moved per step.
2. **Why it helps:** Comparing operations per byte moved against the chip's compute-to-bandwidth ratio tells us whether adding faster math cores or shrinking memory traffic will speed up a step.
3. **Why that matters:** Every matrix multiply must move weights and activations from slow off-chip memory into fast on-chip buffers before any arithmetic can happen.
4. **Simple picture:** A chef who walks to a distant pantry for one carrot per dish spends all day walking; bringing a crate of carrots to cook fifty dishes at once keeps the stove busy.
5. **What would disprove it:** Double the batch size during single-token generation while keeping model size fixed; if time per step stays flat instead of barely rising, the step was limited by arithmetic rather than byte movement.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** A delivery truck carrying one letter across town spends almost all its time driving rather than handing over mail, while a truck carrying a thousand letters to one office building spends its time delivering.
- **Where the analogy breaks:** In a real GPU, you cannot infinitely grow the batch size without running out of memory capacity for saved activations and cached past tokens.
- **Boundary / counterexample:** Counting only FLOPs breaks down at small batch sizes (such as single-request decoding) or for tiny un-fused elementwise kernels where latency is dominated by memory bandwidth and kernel launch overhead.
- **Transfer puzzle:** A warehouse robot can pack 100 boxes per minute, but its elevator only brings 2 boxes per minute from the basement. *If you buy a robot that packs 500 boxes per minute, how much faster will orders ship, and what change actually fixes the bottleneck?*
  - *Strong answer:* Predicts shipping speed stays stuck at 2 boxes per minute because the elevator (movement) is the limit, and explains that widening the elevator or batching trips fixes it.
  - *Common misconception:* Assumes a 5x faster packer always yields 5x higher total throughput.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **Arithmetic Intensity** (ratio of math operations performed to bytes fetched from memory), **Roofline Ridge Point** (the exact reuse threshold where a chip switches from waiting on memory to saturating math units), **Active Parameters (N_active)** (weights actually fetched and multiplied for a single token in a sparse model)
- **Source:** `raw-material/torchfeather/torchfeather/model/model_args.py` (SHA-256: `2d1267e4ca2c6a0b…`)
- **What proof does not establish:** get_nparams_and_flops computes theoretical FLOPs per token and active parameter counts, but does not directly profile kernel-level HBM traffic or cache hit rates on physical GPUs.
