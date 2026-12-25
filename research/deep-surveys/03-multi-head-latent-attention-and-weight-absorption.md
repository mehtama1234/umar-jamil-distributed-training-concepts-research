# Deep Survey 03: Shrinking Saved Attention Notes With Weight Merging

**Why does a trick that cuts saved memory reads 56.89x during text generation blow up peak memory by 20–34% if copied straight into training?**

When a language model writes a reply one word-piece at a time, it saves two short lists for every earlier word-piece—a **label** to match against and **content** to copy—so it does not have to recompute them on every new step. Saving separate labels and content for every attention head takes `32,768` numbers per word-piece in large models. Reading that huge table from main chip memory on every generated word-piece forces math units to wait on memory wires (`waiting_or_movement`).

Compressing each word-piece into one shared `512`-number summary plus a separate `64`-number position slice shrinks saved memory to `576` numbers per word-piece—a **56.89x** reduction. During text generation, regrouping matrix multiplications lets us **merge** the expansion tables directly into the query and output tables ahead of time, so the chip reads only the tiny `576`-number summary. **However**, during training, the backward learning step must save attention inputs in memory. Merging weights widens every head's saved inputs from `128` numbers up to `512` numbers (**4.0x wider**), spiking peak training memory by **20–34%**.

## How Multi-Head Latent Attention (MLA) and Weight Absorption Work

In standard Multi-Head Attention (**MHA**), every attention head stores its own Key ($K$) and Value ($V$) vector in the **KV cache** (`2 * 128 * 128 = 32,768` numbers per token at DeepSeek-V3 scale). **Multi-Head Latent Attention (MLA)** shrinks that table from `32,768` down to **`576` numbers**:
1. Each token is compressed into one shared `512`-number latent vector $c^{KV}$, plus one shared `64`-number position vector (`k_pe`) carrying **RoPE** word-order rotations.
2. Keeping the `64`-number position slice separate is mandatory because position rotations depend on token index $m$; placing rotations inside $c^{KV}$ would block merging expansion weights ahead of time.
3. Because matrix multiplication is associative ($(A \cdot B) \cdot C = A \cdot (B \cdot C)$), during text generation (`forward_absorbed`), the model merges $W_{UK}$ directly into $W_Q$ and $W_{UV}$ directly into $W_O$ (exact to `3.33e-16` error), never expanding $c^{KV}$ in memory.

During **training**, **Laga** (`arXiv:2607.17644v1`) resolves the `4.0x` width trap: GPUs share the compact `512`-number summary across sequence-split GPUs (cutting network traffic by **`1.98x`**) and expand $K, V$ to width `128` locally on each chip, matching explicit training memory within $\le 0.5\%$.

## How `model.py`, `attention.py`, and `block_matrix_multiply.py` Implement Explicit vs. Absorbed Paths

In `raw-material/torchfeather/torchfeather/model/model.py`:
1. **Explicit Training Path (`Attention.forward`, lines 57–125):**
   - `self.wkv_a(x)` projects the `2048`-wide token vector down to `kv_lora_rank + qk_rope_head_dim` (`512 + 64 = 576` numbers), then splits it into `kv` (`512`) and `k_pe` (`64`).
   - `self.wkv_b(self.kv_norm(kv))` normalizes `kv` and expands it to `n_heads * (qk_nope_head_dim + v_head_dim)` (`16 * (128 + 128) = 4096` numbers), then splits into `k_nope` and `v`.
   - RoPE rotations apply only to `q_pe` (`[B, S, n_heads, 64]`) and `k_pe` (`[B, S, 1, 64]`, shared across all heads via `.expand(-1, -1, self.n_heads, -1)`).
2. **Inference Weight Absorption (`absorb_mla_weights` & `forward_absorbed`, lines 149–323):**
   - Splits `wkv_b` into `w_uk` (`[n_heads, 128, 512]`) and `w_uv` (`[n_heads, 128, 512]`).
   - `wq_abs_nope = bmm(w_uk.T, wq_nope)` merges $W_{UK}$ into $W_Q$, and `w_o_abs = bmm(w_o, w_uv)` merges $W_{UV}$ into $W_O$.
   - During `forward_absorbed`, only `shared_cache` of width `512 + 64 = 576` numbers per token is stored and read as `k` (`576`) and `v` (`512`).
   - In `attention.py` (`ScaledDotProductAttentionWrapper`, lines 47–65), `v` (`512`) is zero-padded up to `q_head_dim` (`576`) to satisfy fast attention kernels, and extra zero columns are sliced off afterward (`out[..., :v_head_dim]`).

## Why One Formula Has Opposite Memory Costs in Serving vs. Training

| Lens | Verified Finding |
| :--- | :--- |
| **Academia** | Factoring $K_{\text{nope}} = c^{KV} W_{UK}^T$ and $V = c^{KV} W_{UV}^T$ allows algebraic regrouping ($W_{UK}$ into $W_Q$, $W_{UV}$ into $W_O$) **only** if position rotations $R_\theta^m$ sit in a separate unabsorbed slice (`qk_rope_head_dim`). |
| **Industrial Research Labs** | **DeepSeek-V2/V3** (`arXiv:2405.04434`) shrinks the saved KV cache to $512 + 64 = 576$ numbers per token ($56.89\times$ smaller than $32{,}768$ in standard MHA). **Laga** (`arXiv:2607.17644v1`) proved that absorbed MLA during *training* spikes peak memory by **$20$–$34\%$** ($9.2\text{ GB}$ at DeepSeek-V3 $n_h=128$, $\text{seq}=16384$, $\text{SP}=8$, up to $19.2\text{ GB}$ with fused kernels). |
| **Industry Production** | Production serving engines run `forward_absorbed` during token generation to cut HBM reads. Distributed training systems (Laga) send the compact $512$-number latent across GPUs (`1.98x` less traffic) and expand $K, V$ locally on each chip. |
| **Gap Diagnosis** | One algebraic identity has opposite hardware costs in training vs. serving: absorbing $W_{UK}$ and $W_{UV}$ cuts memory-wire waiting during single-token generation, yet widens saved backward activations by $4.0\times$ ($512$ vs $128$) during training. |

## Disproof Test: Absorbed Mode Must Cut Decode Reads While Raising Training Activation Memory

Measure (1) main-memory bytes read per generated token using `forward` versus `forward_absorbed`, and (2) peak saved activation memory during training using `forward_absorbed` versus explicit `forward` when `kv_lora_rank > head_dim` (`512 > 128`). If absorbed mode fails to cut memory reads during generation or fails to raise peak activation memory during training, the explanation is wrong.

## Verified Local Sources for Compressed Attention and Weight Merging
- **Slug:** `03-multi-head-latent-attention-and-weight-absorption` | **Fundamental Limit:** `waiting_or_movement`
- `raw-material/frontier-sources/mla-weight-absorption-and-laga-sp.md` (SHA-256: `2e267a912e6717c7b87088fd31468c8b0677b80b8244e7115e428b5e5640c360`)
- `raw-material/torchfeather/torchfeather/model/model.py` (lines 14–323: `Attention.forward`, `absorb_mla_weights`, `forward_absorbed`)
- `raw-material/torchfeather/torchfeather/model/attention.py` (`ScaledDotProductAttentionWrapper`, lines 47–65)
- `raw-material/torchfeather/minimal_examples/block_matrix_multiply.py` (block-wise matrix equivalence)
- **Cross-Course Links:** `berkeley-ee290-scalable-ai-concepts-research` (`deepseek-v3-mla-moe-fp8`, `moe-latent-kv-and-sparse-long-context`), `stanford-cs336-lm-from-scratch-concepts-research` (`gpu-arithmetic-intensity-and-flash-attention`, `inference-kv-cache-and-speculative-decoding`), `mit-65940-efficient-ai-concepts-research` (`llm-outlier-quantization-and-kv-paging`)
