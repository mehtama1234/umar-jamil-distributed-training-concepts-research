# Deep Survey 03: Multi-Head Latent Attention (MLA), Decoupled RoPE & Weight Absorption

- **Slug:** `03-multi-head-latent-attention-and-weight-absorption`
- **Primary Local Sources:**
  - `raw-material/frontier-sources/mla-weight-absorption-and-laga-sp.md` (SHA-256: `2e267a912e6717c7b87088fd31468c8b0677b80b8244e7115e428b5e5640c360`)
  - `raw-material/torchfeather/torchfeather/model/model.py` (lines 14–323: `Attention.forward`, `absorb_mla_weights`, `forward_absorbed`)
  - `raw-material/torchfeather/torchfeather/model/attention.py` (`ScaledDotProductAttentionWrapper`, lines 47–65: zero-padding `v` when `v_head_dim < q_head_dim`)
  - `raw-material/torchfeather/minimal_examples/block_matrix_multiply.py` (block-wise matrix equivalence)
- **Fundamental Limit:** `waiting_or_movement`
- **Cross-Course & Lesson Connections:**
  - `berkeley-ee290-scalable-ai-concepts-research`: `deepseek-v3-mla-moe-fp8`, `moe-latent-kv-and-sparse-long-context`
  - `stanford-cs336-lm-from-scratch-concepts-research`: `gpu-arithmetic-intensity-and-flash-attention`, `inference-kv-cache-and-speculative-decoding`
  - `mit-65940-efficient-ai-concepts-research`: `llm-outlier-quantization-and-kv-paging`

---

## 1. Verified Local Implementation Details (`torchfeather` & Frontier Sources)

In `raw-material/torchfeather/torchfeather/model/model.py`:
1. **Explicit Training Path (`Attention.forward`, lines 57–125):**
   - `self.wkv_a(x)` projects `dim` (2048) down to `kv_lora_rank + qk_rope_head_dim` (`512 + 64 = 576`), then splits into compressed latent `kv` (`512`) and decoupled `k_pe` (`64`).
   - `self.wkv_b(self.kv_norm(kv))` up-projects the normalized latent to `n_heads * (qk_nope_head_dim + v_head_dim)` (`16 * (128 + 128) = 4096`), then splits into `k_nope` and `v`.
   - Decoupled RoPE is applied to `q_pe` (`[B, S, n_heads, 64]`) and `k_pe` (`[B, S, 1, 64]`, broadcast across heads via `.expand(-1, -1, self.n_heads, -1)`).
2. **Inference Weight Absorption (`absorb_mla_weights` & `forward_absorbed`, lines 149–323):**
   - Using associativity of matrix multiplication, `wkv_b` is split into `w_uk` (`[n_heads, qk_nope_head_dim, kv_lora_rank]`) and `w_uv` (`[n_heads, v_head_dim, kv_lora_rank]`).
   - `wq_abs_nope = bmm(w_uk.T, wq_nope)` absorbs $W_{UK}$ into $W_Q$, and `w_o_abs = bmm(w_o, w_uv)` absorbs $W_{UV}$ into $W_O$.
   - During `forward_absorbed`, only `shared_cache` of width `kv_lora_rank + qk_rope_head_dim` (`512 + 64 = 576` per token, shared across all heads!) is formed and passed as `k` (`576`) and `v` (`512`).
   - In `attention.py` (lines 47–65), because FlashAttention requires `q_head_dim == v_head_dim`, `ScaledDotProductAttentionWrapper` zero-pads `v` from `v_head_dim` up to `q_head_dim` and slices `out[..., :v_head_dim]` afterwards—mathematically lossless because $\text{softmax}(QK^T/s)[V \mid 0] = [\text{softmax}(QK^T/s)V \mid 0]$.

---

## 2. Three-Lens Triangulation & Gap Diagnosis

| Lens | Core Signal |
| :--- | :--- |
| **Academia** | Low-rank KV factorization $K_{\text{nope}} = c^{KV} W_{UK}^T$ and $V = c^{KV} W_{UV}^T$ is algebraically associative, allowing $W_{UK}$ to merge into $W_Q$ and $W_{UV}$ into $W_O$—provided RoPE is **decoupled** into a separate `qk_rope_head_dim` slice so position-dependent rotations $R_\theta^m$ do not sit between $W_Q$ and $W_{UK}$. |
| **Industrial Research Labs** | **DeepSeek-V2/V3** (`arXiv:2405.04434`) compresses KV cache to $d_{kv} + d_r \approx 512 + 64 = 576$ scalars per token (~32x smaller than equivalent MHA/GQA). **Laga** (`arXiv:2607.17644v1`) reveals that porting absorbed MLA directly to *training* causes a **20–34% peak activation memory spike** (9.2 GB at DeepSeek-V3 $n_h=128$, $\text{seq}=16384$, $\text{SP}=8$, up to 19.2 GB under fused kernels) because attention intermediates expand into $n_h \cdot d_{kv}$ per token. |
| **Industry Production** | Production inference engines use `forward_absorbed` during decode to slash HBM KV-cache reads, while SOTA distributed training (Laga) all-gathers the compact latent $c_t^{KV}$ across sequence-parallel ranks (cutting collective communication **1.98x** vs explicit Ulysses-on-MLA) and reconstructs per-head $K, V$ locally, matching explicit memory within $\le 0.5\%$. |
| **Gap Diagnosis** | **Training vs. Inference Asymmetry:** Absorbed MLA is optimal for HBM-bandwidth-bound *decode* (where $K,V$ are read from cache), but harmful for *training* (where $q_{\text{nope}}$ and attention outputs in $n_h \cdot d_{kv}$ must be retained for backward autograd). |

---

## 3. First-Principles Mechanism & Fundamental Limit

- **Fundamental Limit:** `waiting_or_movement` — autoregressive decoding is bottlenecked by moving the KV cache from HBM to SRAM on every token; distributed sequence-parallel training is bottlenecked by moving KV tensors across interconnects.
- **Disproof Test:** Measure (1) HBM bytes read per decoded token with `forward` vs `forward_absorbed`, and (2) peak training activation memory with `forward_absorbed` vs `forward` (or Laga latent AllGather) at $d_{kv} > d_{\text{head}}$; if absorbed MLA does not reduce decode HBM traffic or does not increase training activation memory when $d_{kv} > d_{\text{head}}$, the mechanism is falsified.
