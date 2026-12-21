# Deep Survey 02: Extending Text Length Beyond Training Limits (RoPE and YaRN)

- **Slug:** `02-rope-and-yarn-long-context-scaling`
- **Primary Local Sources:**
  - `raw-material/torchfeather/torchfeather/model/rope.py` (SHA-256: `b75bf5846278a2442e4e4f46dcf427ebb927163daf1d102c635160307e84758a`)
  - `raw-material/torchfeather/torchfeather/model/model_args.py` (lines 31–37: `original_seq_len`, `rope_theta`, `rope_factor`, `beta_fast`, `beta_slow`, `mscale`)
  - `raw-material/torchfeather/torchfeather/model/model.py` (lines 51–53: `mscale` softmax temperature scaling)
- **Fundamental Limit:** `boundary_constraint`
- **Cross-Course & Lesson Connections:**
  - `stanford-cs336-lm-from-scratch-concepts-research`: `smol-architecture-rope-nope-and-stability`

---

## 1. Plain-Language Problem & First-Principles Cause-and-Effect

A language model needs to know the order of words in a sentence. To encode position without adding extra lookup tables, the model pairs up the numbers inside each token's vector and rotates each pair by an angle. That method is called **Rotary Position Embedding (RoPE)**.

Each pair $i$ rotates at a different speed $\theta_i$:
- **Fast pairs** spin many full $360^\circ$ ($2\pi$ radian) circles over a short span of text, so they tell the model whether two words are right next to each other.
- **Slow pairs** turn less than one full circle across the entire training text length $L_{\text{orig}}$ (for example, `4096` tokens), so they tell the model which broad section of the document a word belongs to.

This creates a hard **`boundary_constraint`**: during initial training up to length $L_{\text{orig}}$, slow pairs only ever see angles inside the range $[0,\; L_{\text{orig}} \cdot \theta_i]$. If you later feed the model a longer text (such as `16384` tokens), slow pairs rotate into larger angles the model has never seen during training, and its predictions break down.

If you try to fix this by slowing down *all* pairs by the same factor (uniform position scaling), slow pairs stay inside their trained angle range, **but fast pairs slow down too**. Neighboring words suddenly appear closer together in angle than they really are, blurring local grammar and word order.

**YaRN** ("Yet another RoPE extensioN") solves this by splitting the pairs into three frequency bands:
1. **Fast pairs** (which already completed $\ge 32$ full circles inside `original_seq_len`) are left untouched (`scale = 1.0`), preserving sharp local word-order resolution.
2. **Slow pairs** (which completed $< 1$ full circle inside `original_seq_len`) are slowed down by `1 / rope_factor` (`1 / 40 = 0.025`), keeping their maximum angle inside the trained boundary.
3. **Middle pairs** blend smoothly along a linear ramp between untouched and slowed down.

Finally, when texts grow longer, each token compares itself to more tokens, which spreads attention weights too thinly. Multiplying the attention score scale by `mscale * mscale` sharpens the focus back to normal.

---

## 2. Verified Local Implementation Details (`torchfeather`)

In `raw-material/torchfeather/torchfeather/model/rope.py` and `model_args.py` (lines 31–37):

1. **`precompute_freqs_cis(args: DeepSeekV3ModelArgs)` (`rope.py`, lines 8–58):**
   - Computes the base rotation speeds (`line 40`):
     `freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))`
     with `dim = args.qk_rope_head_dim` (`64`, meaning 32 angle pairs) and `base = args.rope_theta` (`10000.0`).
   - **Three-band frequency split (`lines 43–48`):** When `seqlen > args.original_seq_len` (for example, `16384 > 4096`), `find_correction_range(beta_fast=32, beta_slow=1, dim, base, original_seq_len)` computes the pair indices `(low, high)` using:
     $$\text{find\_correction\_dim}(r) = \frac{d \cdot \ln(L_{\text{orig}} / (2\pi r))}{2 \ln(\text{base})}.$$
     With `dim = 64`, `base = 10000.0`, and `original_seq_len = 4096`, this yields `low = 10` and `high = 23`.
     A ramp `smooth = 1 - linear_ramp_factor(low, high, dim // 2)` blends unscaled fast speeds (`freqs * smooth`) with scaled slow speeds (`(freqs / factor) * (1 - smooth)`), where `factor = args.rope_factor` (`40`).
   - Builds unit-length 2D rotation vectors (`lines 51–58`): `freqs = torch.outer(t, freqs)`, `freqs_cis = torch.polar(torch.ones_like(freqs), freqs)`.
2. **`apply_rotary_emb(x, freqs_cis)` (`rope.py`, lines 61–66):**
   - Converts `x` to 32-bit floating point (`float32`), groups adjacent numbers into 2D pairs (`torch.view_as_complex`), multiplies by `freqs_cis` to rotate each pair, and converts back to `x.dtype` (`torch.view_as_real(...).flatten(3)`).
3. **Attention Score Sharpening (`model.py`, lines 51–53):**
   - When `max_seq_len > original_seq_len`, computes `mscale = 0.1 * model_args.mscale * math.log(model_args.rope_factor) + 1.0` (with `mscale = 1.0` and `rope_factor = 40`, this gives `1.3689`), and multiplies `self.softmax_scale` by `mscale * mscale` to prevent attention scores from flattening out over long texts.

---

## 3. Three-Lens Reality Check & Gap Diagnosis

| Lens | Verified Finding |
| :--- | :--- |
| **Academia** | Rotating query and key vectors by $R_\theta^m$ and $R_\theta^n$ makes their dot product depend only on the relative distance $m - n$ ($R_\theta^{m-n}$). Pushing $m - n$ past $L_{\text{orig}}$ forces slow pairs into unseen angles, while compressing all pairs equally blurs small $m - n$ differences. |
| **Industrial Research Labs** | YaRN partitions the 32 angle pairs using `beta_fast = 32` and `beta_slow = 1`: fast pairs stay at `1.0x` speed, slow pairs scale by `1 / 40 = 0.025x`, middle pairs ramp smoothly, and `mscale` restores score sharpness. |
| **Industry Production** | Teams pretrain at shorter lengths (such as `4096`) to avoid paying quadratic attention costs early, then apply YaRN post-training extension to reach `16384`–`128K+` tokens while keeping the rotated slice small (`qk_rope_head_dim = 64`). |
| **Gap Diagnosis** | Uniformly dividing all positions by $4$ keeps slow angles inside the trained range, but destroys the model's ability to tell adjacent tokens apart; unscaled RoPE keeps local precision, but fails past `original_seq_len` because slow angles cross their trained boundary. |

---

## 4. Falsifiable Disproof Test

Measure prediction error and exact-phrase retrieval at $4 \times L_{\text{orig}}$ (`16,384` tokens) after short fine-tuning under three setups: (a) unscaled RoPE, (b) uniform scaling on all pairs, and (c) YaRN (`beta_fast=32, beta_slow=1` plus `mscale`). If uniform scaling matches YaRN on local word-copying tasks, or if unscaled RoPE does not lose accuracy past `4096` tokens, then the frequency-band boundary explanation is wrong.
