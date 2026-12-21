# Deep Survey 03: Shrinking Saved Attention Notes With Weight Absorption (MLA)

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

## 1. Plain-Language Problem & First-Principles Cause-and-Effect

When a language model generates a reply one word-piece (token) at a time, it saves two summary vectors for every earlier token—called **Key ($K$)** and **Value ($V$)**—so it does not have to recompute them on every new step. That saved table is called the **KV cache**.

In standard Multi-Head Attention (MHA), every attention head stores its own $K$ and $V$ vector for every token. At DeepSeek-V3 scale ($128$ heads of width $128$ each), storing $K$ and $V$ requires $2 \times 128 \times 128 = 32{,}768$ numbers per token per layer. Reading that huge table from main GPU memory on every generated token hits the **`waiting_or_movement`** limit: the math circuits sit idle waiting for KV-cache bytes to cross the memory wire.

**Multi-Head Latent Attention (MLA)** shrinks what must be saved per token from $32{,}768$ numbers down to **$576$ numbers** (a $56.89\times$ compression in DeepSeek-V3's configuration):
1. Instead of saving separate $K$ and $V$ vectors for every head, the model compresses each token into one shared compact vector of $512$ numbers (the **latent** $c^{KV}$), plus one shared $64$-number position vector (`k_pe`) that carries word-order rotations.
2. Why keep the $64$-number position vector separate? Because position rotations depend on each token's index $m$. If rotations sat inside the compressed $512$-number vector, you could not merge the expansion matrices into the query and output weights ahead of time.
3. Because matrix multiplication is associative—meaning $(A \cdot B) \cdot C = A \cdot (B \cdot C)$—during text generation (`forward_absorbed`), the model never expands the $512$-number compressed vector back up to $16$ or $128$ full heads! Instead, it folds the $K$-expansion matrix $W_{UK}$ directly into the query weights $W_Q$, and folds the $V$-expansion matrix $W_{UV}$ directly into the output weights $W_O$.

**The Training Catch:** Absorbing weights shrinks main-memory reads during single-token generation, **but hurts during training**. During training, the chip must save intermediate attention matrices for the backward learning step. In absorbed mode, every head's query and attention output expands from head width $128$ up to latent width $512$ ($4\times$ wider), causing a **$20$–$34\%$ spike in peak activation memory** ($9.2\text{ GB}$ to $19.2\text{ GB}$ at DeepSeek-V3 scale). Therefore, training uses the **explicit** (unabsorbed) path, while single-token generation uses the **absorbed** path.

---

## 2. Verified Local Implementation Details (`torchfeather` & Frontier Sources)

In `raw-material/torchfeather/torchfeather/model/model.py`:
1. **Explicit Training Path (`Attention.forward`, lines 57–125):**
   - `self.wkv_a(x)` projects the `2048`-wide token vector down to `kv_lora_rank + qk_rope_head_dim` (`512 + 64 = 576` numbers), then splits it into the compressed vector `kv` (`512`) and the position vector `k_pe` (`64`).
   - `self.wkv_b(self.kv_norm(kv))` normalizes `kv` and expands it to `n_heads * (qk_nope_head_dim + v_head_dim)` (`16 * (128 + 128) = 4096` numbers), then splits into `k_nope` and `v`.
   - Position rotations (RoPE) are applied only to `q_pe` (`[B, S, n_heads, 64]`) and `k_pe` (`[B, S, 1, 64]`, shared across all heads via `.expand(-1, -1, self.n_heads, -1)`).
2. **Inference Weight Absorption (`absorb_mla_weights` & `forward_absorbed`, lines 149–323):**
   - Splits `wkv_b` into `w_uk` (`[n_heads, 128, 512]`) and `w_uv` (`[n_heads, 128, 512]`).
   - `wq_abs_nope = bmm(w_uk.T, wq_nope)` merges $W_{UK}$ into $W_Q$, and `w_o_abs = bmm(w_o, w_uv)` merges $W_{UV}$ into $W_O$.
   - During `forward_absorbed`, only `shared_cache` of width `512 + 64 = 576` numbers per token (shared across all heads) is stored and read as `k` (`576`) and `v` (`512`).
   - In `attention.py` (`ScaledDotProductAttentionWrapper`, lines 47–65), because fast attention kernels require $Q$ and $V$ to have the same width, `v` (`512`) is padded with zeros up to `q_head_dim` (`576`), and the extra zero columns are sliced off afterward (`out[..., :v_head_dim]`). This changes zero math values because multiplying attention weights by $0$ outputs $0$.

---

## 3. Three-Lens Reality Check & Gap Diagnosis

| Lens | Verified Finding |
| :--- | :--- |
| **Academia** | Factoring $K_{\text{nope}} = c^{KV} W_{UK}^T$ and $V = c^{KV} W_{UV}^T$ allows algebraic regrouping ($W_{UK}$ into $W_Q$, $W_{UV}$ into $W_O$) **only** if position rotations $R_\theta^m$ are kept in a separate unabsorbed slice (`qk_rope_head_dim`). |
| **Industrial Research Labs** | **DeepSeek-V2/V3** (`arXiv:2405.04434`) shrinks the saved KV table to $512 + 64 = 576$ numbers per token ($56.89\times$ smaller than $32{,}768$ in standard MHA). **Laga** (`arXiv:2607.17644v1`) proved that running absorbed MLA during *training* spikes peak memory by **$20$–$34\%$** ($9.2\text{ GB}$ at DeepSeek-V3 $n_h=128$, $\text{seq}=16384$, $\text{SP}=8$, and up to $19.2\text{ GB}$ with fused kernels) because intermediates expand to $n_h \cdot d_{kv}$. |
| **Industry Production** | Production serving engines use `forward_absorbed` during token generation to cut main-memory reads. Distributed training systems (Laga) instead send the compact $512$-number latent across GPUs (cutting network traffic by **$1.98\times$**) and expand $K, V$ locally on each chip, matching explicit memory within $\le 0.5\%$. |
| **Gap Diagnosis** | One formula has opposite hardware costs in training vs. serving: absorbing $W_{UK}$ and $W_{UV}$ eliminates memory-wire waiting during single-token generation, yet expands saved backward activations by $4\times$ ($512$ vs $128$) during training. |

---

## 4. Falsifiable Disproof Test

Measure (1) main-memory bytes read per generated token using `forward` versus `forward_absorbed`, and (2) peak saved activation memory during training using `forward_absorbed` versus explicit `forward` when `kv_lora_rank > head_dim` (`512 > 128`). If absorbed mode fails to cut memory reads during generation or fails to raise peak activation memory during training, the explanation is wrong.
