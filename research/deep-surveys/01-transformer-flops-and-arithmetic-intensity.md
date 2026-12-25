# Deep Survey 01: Model Size, Math Operations, and Memory-Waiting Limits

**Why does generating one reply word at a time leave 99% of a fast chip's math units sitting idle—while training on large word batches keeps those exact same math units busy?**

A language model reads and writes text one small word-piece (token) at a time. Inside the computer chip, the model stores millions or billions of adjustable numbers called **weights**. To predict the next word-piece, the chip multiplies grids of input numbers by grids of stored weights.

A modern graphics chip has two very different parts:
1. **A large main memory bank** that holds all the weights and intermediate results, but delivers numbers across a narrow wire.
2. **Fast math circuits** right next to a tiny local workspace. These circuits can multiply and add hundreds of trillions of numbers per second, **but only if the numbers have already arrived in the local workspace**.

Every single weight must travel from main memory into the math circuits before any arithmetic can happen (`waiting_or_movement`). When the chip writes one reply word-piece at a time, it copies an entire weight table from main memory, uses each weight once, and drops it from the tiny local workspace. When the chip groups many word-pieces together into one batch, it reuses each copied weight across the whole batch before dropping it. Counting only total math operations hides this wire wait and leads teams to buy faster math chips that still sit idle waiting on memory wires.

## Measuring Math Reuse per Copied Byte Against the Hardware Balance Point

We measure the balance between math work and data travel using **arithmetic intensity**—the number of multiply-and-add operations (**FLOPs**) divided by the bytes moved from main memory (**HBM**) into the tiny on-chip workspace (**SRAM**):
$$\text{Arithmetic Intensity} = \frac{\text{Total Multiply-and-Add Operations}}{\text{Total Bytes Moved From Main Memory}}.$$

Suppose the chip multiplies two number grids of sizes $(M \times K)$ and $(K \times N)$, where each number takes 2 bytes of storage (16-bit BF16). The chip performs $2MNK$ multiply-and-add operations while moving $2(MK + KN + MN)$ bytes:
$$I = \frac{2MNK}{2(MK + KN + MN)} = \frac{MNK}{MK + KN + MN}.$$

Notice what happens as $M$ (the number of word-pieces processed together) changes:
- **During training or reading a long prompt ($M = 512$ or $4{,}096$):** Each weight loaded from main memory is reused across all $M$ word-pieces. The ratio $I$ climbs to **$394.82$ FLOP/byte** at $M = 512$ and **$1{,}213.89$ FLOP/byte** at $M = 4{,}096$. On an NVIDIA H100 graphics chip (**GPU**), the hardware crossover point (the **ridge point** where math speed and memory-wire speed match) is **$295.22$ FLOP/byte**. Above $295.22$, the math circuits stay busy.
- **During generating one new word-piece at a time ($M = 1$):** The chip still loads every active weight from main memory, plus saved notes from earlier word-pieces, just to process 1 word-piece. The ratio $I$ drops to **$0.999$ FLOP/byte**—less than 1 math operation per byte moved (`31.42 FLOP/byte` at `M = 32`). Over $99\%$ of the math circuits sit idle, waiting for bytes to arrive over the memory wire.

## How `model_args.py` and `model.py` Count Active Weights and Attention Operations

In `raw-material/torchfeather/torchfeather/model/model_args.py`, `DeepSeekV3ModelArgs` sets the exact size of the reference model:
- Vector width per token (`dim`): `2048`
- Dense feed-forward hidden width (`inter_dim`): `10944`
- Sparse specialist hidden width per expert (`moe_inter_dim`): `1408`
- Total layers (`n_layers`): `27`, where layer `0` (`n_dense_layers = 1`) is a dense layer (`FeedForward(dim, inter_dim)` in `model.py`, lines 325–366) and layers `1`–`26` are sparse Mixture-of-Experts (**MoE**) layers (`MoE(moe_args, dim, moe_inter_dim)`), each wrapped with pre-step scaling (`RMSNorm`) and skip connections.
- Number of attention heads (`n_heads`): `16`, vocabulary size (`vocab_size`): `102400`, maximum text length (`max_seq_len`): `4096 * 4` (`16,384` tokens).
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
   - The first term (`6 * N_active`) counts 2 operations per active weight during the forward prediction step and 4 operations per active weight during the backward learning step (`9.0B` linear operations per token), excluding simple table lookups (`nparams_embedding`).
   - The second term (`6 * n_layers * n_heads * head_dims * seq_len`) counts the operations needed to compare every token against all `seq_len` tokens (`3.40B` attention operations at 4K tokens, `12.40B` total per token).

## Where Theory, Labs, and Production Diverge on Operation Counts vs. Data Movement

| Lens | Verified Finding |
| :--- | :--- |
| **Academia** | Standard scaling laws estimate training work as $C \approx 6ND$ (6 operations per weight per token), while the hardware **Roofline model** caps real speed at $\min(\text{Peak Math Speed},\; \text{Arithmetic Intensity} \times \text{Memory Wire Speed})$. |
| **Industrial Research Labs** | Sparse MoE models (such as DeepSeek-V3) separate total stored weights from active weights used per token (`nparams_dense + nparams_sparse_active`). This keeps per-token math tied only to active weights, while attention math still grows linearly per token with `seq_len`. |
| **Industry Production** | Reading a long prompt at once puts large token batches on the chip and sits above the H100 ridge point ($295.22$ FLOP/byte), so math circuits stay busy. Generating one reply token at a time ($M = 1$) drops intensity to $0.999$ FLOP/byte, so speed is governed entirely by how fast bytes leave HBM. |
| **Gap Diagnosis** | Counting only total math operations ($6ND$) predicts large-batch training time accurately, but fails badly for single-user reply generation and small-batch expert routing. In those regimes, the chip spends almost all its clock cycles waiting for bytes to cross the memory wire rather than doing math. |

## Disproof Test: Batching Decode Words Must Scale Speed Linearly Until the Balance Point

Keep the total number of math operations per token fixed during single-token generation, and increase the number of parallel user requests $M$ from $1$ to $32$ (or shrink weight bytes per number without changing operations). If output tokens per second increases in direct proportion to $M$ (until reaching the $295.22$ FLOP/byte crossover) instead of staying flat, that proves the workload was limited by byte movement (`waiting_or_movement`), not by math-circuit speed.

## Verified Local Sources for Model Size and Memory-Waiting Limits
- **Slug:** `01-transformer-flops-and-arithmetic-intensity` | **Fundamental Limit:** `waiting_or_movement`
- `raw-material/torchfeather/torchfeather/model/model_args.py` (SHA-256: `2d1267e4ca2c6a0b71c01cc22934e3447ea30ec8e8597cb029f687c6e6bc4dd2`)
- `raw-material/torchfeather/torchfeather/model/model.py` (lines 325–454: `TransformerBlock`, `DeepSeekV3Model`)
- **Cross-Course Links:** `stanford-cs336-lm-from-scratch-concepts-research` (`gpu-arithmetic-intensity-and-flash-attention`), `berkeley-ee290-scalable-ai-concepts-research` (`roofline-io-and-kernel-tiling`), `mit-65940-efficient-ai-concepts-research` (`roofline-io-aware-gpu-execution`)
