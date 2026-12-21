# umar-jamil-distributed-training-concepts-research — Model Architecture, Parameters & Arithmetic Intensity

# Deep Survey 01: Model Size, Math Operations, and Memory-Waiting Limits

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

## 1. Plain-Language Problem & First-Principles Cause-and-Effect

A language model reads and writes text one small word-piece at a time. Each word-piece is called a **token**. Inside the computer chip (a graphics processing unit, or GPU), the model stores millions or billions of adjustable numbers called **weights**. To predict the next token, the chip multiplies grids of input numbers by grids of stored weights.

A GPU has two very different parts:
1. **A large main memory bank** (called HBM) that holds all the weights and intermediate results, but delivers numbers across a narrow wire.
2. **Fast math circuits** right next to a tiny local workspace. These circuits can multiply and add hundreds of trillions of numbers per second, **but only if the numbers have already arrived in the local workspace**.

This creates a physical limit: **`waiting_or_movement`**. Every single number must travel from main memory into the math circuits before any arithmetic can happen.

We measure the balance between math work and data travel using a ratio called **arithmetic intensity**:
$$\text{Arithmetic Intensity} = \frac{\text{Total Multiply-and-Add Operations}}{\text{Total Bytes Moved From Main Memory}}.$$

Suppose the chip multiplies two number grids of sizes $(M \times K)$ and $(K \times N)$, where each number takes 2 bytes of storage (a 16-bit format called BF16). The chip performs $2MNK$ multiply-and-add operations while moving $2(MK + KN + MN)$ bytes:
$$I = \frac{2MNK}{2(MK + KN + MN)} = \frac{MNK}{MK + KN + MN}.$$

Notice what happens as $M$ (the number of tokens processed together at the same time) changes:
- **During training or reading a long prompt ($M$ is large, such as $512$ or $4{,}096$ tokens):** Each weight loaded from main memory is reused across all $M$ tokens. The ratio $I$ climbs to roughly $394.82$ operations per byte at $M = 512$ and $1{,}213.89$ operations per byte at $M = 4{,}096$. On an NVIDIA H100 chip, the hardware crossover point (the **ridge point** where math speed and memory-wire speed match) is $295.22$ operations per byte. Above $295.22$, the math circuits stay busy.
- **During generating one new token at a time ($M = 1$):** The chip still has to load every active weight from main memory, plus all saved notes from earlier tokens, just to process 1 token. The ratio $I$ drops to about $0.999$ operations per byte—less than 1 math operation per byte moved. Over $99\%$ of the math circuits sit idle, waiting for bytes to arrive over the memory wire.

---

## 2. Verified Local Implementation Details (`torchfeather`)

In `raw-material/torchfeather/torchfeather/model/model_args.py`, `DeepSeekV3ModelArgs` sets the exact size of the reference model:
- Vector width per token (`dim`): `2048`
- Dense feed-forward hidden width (`inter_dim`): `10944`
- Mixture-of-Experts hidden width per expert (`moe_inter_dim`): `1408`
- Total layers (`n_layers`): `27`, where layer `0` (`n_dense_layers = 1`) is a dense layer (`FeedForward(dim, inter_dim)` in `model.py`, lines 325–366) and layers `1`–`26` are sparse expert layers (`MoE(moe_args, dim, moe_inter_dim)`), each wrapped with pre-step scaling (`RMSNorm`) and skip connections.
- Number of attention heads (`n_heads`): `16`
- Vocabulary size (`vocab_size`): `102400`
- Maximum text length (`max_seq_len`): `4096 * 4` (`16,384` tokens)
- Compressed attention dimensions: `kv_lora_rank = 512`, `qk_nope_head_dim = 128`, `qk_rope_head_dim = 64`, `v_head_dim = 128`.

In `DeepSeekV3ModelArgs.get_nparams_and_flops(self, model, seq_len)` (`model_args.py`, lines 39–81):
1. **Counting only active weights:** Weights are grouped into lookup-table embeddings (`nparams_embedding`), dense layer weights (`nparams_dense`), router weights (`nparams_moe_router`), always-on shared expert weights (`nparams_shared_experts`), and routed expert weights (`nparams_experts`). Because each token only uses `top_k` out of `num_experts` routed experts, the active sparse count is:
   `nparams_sparse_active = nparams_moe_router + nparams_shared_experts + nparams_experts * top_k // num_experts`.
2. **Counting math operations per token (`model_args.py`, lines 76–79):**
   ```python
   head_dims = self.qk_nope_head_dim + self.qk_rope_head_dim + self.v_head_dim
   num_flops_per_token = (
       6 * (nparams_dense - nparams_embedding + nparams_sparse_active)
       + 6 * n_layers * n_heads * head_dims * seq_len
   )
   ```
   - The first term (`6 * N_active`) counts 2 operations per active weight during the forward prediction step and 4 operations per active weight during the backward learning step (2 to pass error signals backward and 2 to compute weight updates), excluding simple table lookups (`nparams_embedding`).
   - The second term (`6 * n_layers * n_heads * head_dims * seq_len`) counts the operations needed to compare every token against all `seq_len` tokens in the text. Because every token compares with `seq_len` tokens, total attention operations across the whole text grow with the square of `seq_len`.

---

## 3. Three-Lens Reality Check & Gap Diagnosis

| Lens | Verified Finding |
| :--- | :--- |
| **Academia** | Standard scaling laws estimate training work as $C \approx 6ND$ (6 operations per weight per token), while the hardware **Roofline model** caps real speed at $\min(\text{Peak Math Speed},\; \text{Arithmetic Intensity} \times \text{Memory Wire Speed})$. |
| **Industrial Research Labs** | Sparse Mixture-of-Experts models (such as DeepSeek-V3) separate total stored weights from active weights used per token (`nparams_dense + nparams_sparse_active`). This keeps per-token math tied only to active weights, while attention math still grows linearly per token with `seq_len`. |
| **Industry Production** | Reading a long prompt at once puts large token batches on the chip and sits above the H100 ridge point ($295.22$ operations/byte), so math circuits stay busy. Generating one reply token at a time ($M = 1$) drops intensity to $0.999$ operations/byte, so speed is governed entirely by how fast bytes leave main memory. |
| **Gap Diagnosis** | Counting only total math operations ($6ND$) predicts large-batch training time accurately, but fails badly for single-user reply generation and small-batch expert routing. In those regimes, the chip spends almost all its clock cycles waiting for bytes to cross the memory wire rather than doing math. |

---

## 4. Falsifiable Disproof Test

Keep the total number of math operations per token fixed during single-token generation, and increase the number of parallel user requests $M$ from $1$ to $32$ (or shrink weight bytes per number without changing operations). If output tokens per second increases in direct proportion to $M$ (until reaching the $295.22$ operations/byte crossover) instead of staying flat, that proves the workload was limited by byte movement (`waiting_or_movement`), not by math-circuit speed.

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
