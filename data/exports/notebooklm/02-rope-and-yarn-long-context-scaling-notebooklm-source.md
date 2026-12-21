# umar-jamil-distributed-training-concepts-research — RoPE & YaRN Long-Context Extension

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

---

# RoPE & YaRN Long-Context Extension

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** clock, spin, stretch, edge, nearby

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** How can a model read a book four times longer than it trained on without losing track of nearby words or getting lost on distant ones?

Position tracking works like a set of clock hands that spin at different speeds for each word step. Fast hands track nearby words, while slow hands track where you are in the whole book. If you pass the page edge the model trained on, slow hands enter angles they never saw. You must stretch only the slow hands to stay inside the trained edge while leaving fast hands alone. That changes if you stretch every hand equally, which blurs nearby word order.

## 5-Rung Why-Ladder (Fundamental Limit: `boundary_constraint`)
1. **What changed:** Added NTK-by-parts frequency-band partitioning (find_correction_range + linear_ramp_factor) and softmax temperature scaling (mscale) in precompute_freqs_cis and Attention.__init__.
2. **Why it helps:** Dividing slow frequencies by rope_factor keeps their total phase rotation inside the pretrained range, while leaving fast frequencies unscaled preserves fine-grained local token spacing.
3. **Why that matters:** A model pretrained up to original_seq_len has never seen phase angles beyond that boundary on low-frequency dimensions, causing attention scores to collapse past the limit.
4. **Simple picture:** Position tracking uses fast-turning pairs for nearby word order and slow-turning pairs for whole-document distance; stretching only the slow pairs keeps 16K-word turns inside the 4K-word range without blurring adjacent words.
5. **What would disprove it:** Compare needle-in-a-haystack retrieval and local copy accuracy at 4x original_seq_len between uniform linear scaling and YaRN; if uniform scaling matches YaRN on local syntax without extra training, selective band stretching is unnecessary.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** When a model trained on 4,096-word texts is given 16,384 words, slowing only the long-range position angles by 4x keeps them inside the trained turn range while leaving short-range word-spacing angles untouched.
- **Where the analogy breaks:** This simplified view omits the smooth ramp across 32 frequency pairs and the attention temperature multiplier (mscale) needed to keep dot-product sharpness steady.
- **Boundary / counterexample:** Extending context without any brief fine-tuning or exceeding extreme rope_factor values still degrades retrieval because intermediate frequency bands and attention entropy shift slightly.
- **Transfer puzzle:** A surveyor has a fine-toothed ruler for millimeters and a long tape for kilometers, and must map a 4x larger city without printing new tools. *If the surveyor shrinks both tools by 4x instead of only re-labeling the kilometer tape, what breaks first and why?*
  - *Strong answer:* Predicts fine millimeter measurements blur because the fine-toothed ruler was needlessly compressed, whereas re-labeling only the kilometer tape keeps local precision intact while staying within the long-range boundary.
  - *Common misconception:* Believes all position signals behave identically and can be scaled by the same constant without losing local resolution.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **Rotary Position Embedding (RoPE)** (complex-plane 2D clock rotations whose angle difference encodes relative token distance), **YaRN (NTK-by-parts)** (splitting fast and slow clock hands with a smooth ramp so only slow hands stretch), **mscale** (attention softmax temperature multiplier that restores score sharpness at longer lengths)
- **Source:** `raw-material/torchfeather/torchfeather/model/rope.py` (SHA-256: `b75bf5846278a244…`)
- **What proof does not establish:** rope.py implements the exact YaRN frequency ramp and complex exponential precomputation, but does not itself run perplexity benchmarks across extended sequence lengths.
