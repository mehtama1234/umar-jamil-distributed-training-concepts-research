# Deep Survey 02: RoPE & YaRN Long-Context Extension

- **Slug:** `02-rope-and-yarn-long-context-scaling`
- **Primary Local Sources:**
  - `raw-material/torchfeather/torchfeather/model/rope.py` (SHA-256: `b75bf5846278a2442e4e4f46dcf427ebb927163daf1d102c635160307e84758a`)
  - `raw-material/torchfeather/torchfeather/model/model_args.py` (lines 31–37: `original_seq_len`, `rope_theta`, `rope_factor`, `beta_fast`, `beta_slow`, `mscale`)
  - `raw-material/torchfeather/torchfeather/model/model.py` (lines 51–53: `mscale` softmax temperature scaling)
- **Fundamental Limit:** `boundary_constraint`
- **Cross-Course & Lesson Connections:**
  - `stanford-cs336-lm-from-scratch-concepts-research`: `smol-architecture-rope-nope-and-stability`

---

## 1. Verified Local Implementation Details (`torchfeather`)

In `raw-material/torchfeather/torchfeather/model/rope.py`, Rotary Position Embeddings (RoPE) and YaRN context extension are implemented in two functions:

1. **`precompute_freqs_cis(args: DeepSeekV3ModelArgs)` (`rope.py` lines 8–58):**
   - Base inverse frequencies (`line 40`):
     `freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))` where `dim = args.qk_rope_head_dim` (64) and `base = args.rope_theta` (`10000.0`).
   - **YaRN NTK-by-parts Frequency Partitioning (`lines 43–48`):** When `seqlen > args.original_seq_len` (e.g., `16384 > 4096`), `find_correction_range(beta_fast=32, beta_slow=1, dim, base, original_seq_len)` computes the wavelength boundary indices `(low, high)` where:
     $$\text{find\_correction\_dim}(r) = \frac{d \cdot \ln(L_{\text{orig}} / (2\pi r))}{2 \ln(\text{base})}.$$
     A linear ramp `smooth = 1 - linear_ramp_factor(low, high, dim // 2)` blends unscaled high-frequency bands (`freqs * smooth`) with linearly interpolated low-frequency bands (`(freqs / factor) * (1 - smooth)`), where `factor = args.rope_factor` (`40`).
   - Complex exponentials (`lines 51–58`): `freqs = torch.outer(t, freqs)`, `freqs_cis = torch.polar(torch.ones_like(freqs), freqs)`.
2. **`apply_rotary_emb(x, freqs_cis)` (`rope.py` lines 61–66):**
   - Casts `x` to `float32`, pairs adjacent channels into complex numbers via `torch.view_as_complex`, multiplies elementwise by `freqs_cis`, and converts back to `x.dtype` via `torch.view_as_real(...).flatten(3)`.
3. **Attention Temperature Scaling (`model.py` lines 51–53):**
   - When `max_seq_len > original_seq_len`, `mscale = 0.1 * model_args.mscale * math.log(model_args.rope_factor) + 1.0`, and `self.softmax_scale = self.softmax_scale * mscale * mscale`, counteracting attention entropy growth at extended lengths.

---

## 2. Three-Lens Triangulation & Gap Diagnosis

| Lens | Core Signal |
| :--- | :--- |
| **Academia** | RoPE encodes relative offset $m - n$ as a 2D rotation $R_\theta^{m-n}$ in the dot product $\langle R_\theta^m q, R_\theta^n k \rangle$. Extrapolating $m - n$ beyond the pretrained boundary $L_{\text{orig}}$ pushes low-frequency phases into unseen angles and blurs high-frequency local resolution if all frequencies are stretched uniformly. |
| **Industrial Research Labs** | YaRN ("Yet another RoPE extensioN") splits the spectrum into three zones using `beta_fast = 32` and `beta_slow = 1`: high-frequency dimensions (many rotations inside $L_{\text{orig}}$) stay unscaled to preserve local token precision, low-frequency dimensions (fewer than 1 full rotation inside $L_{\text{orig}}$) are scaled by `1 / rope_factor`, and middle dimensions ramp smoothly, paired with `mscale` temperature adjustment. |
| **Industry Production** | Long-context serving (16K–128K+ tokens) relies on post-training YaRN extension to avoid quadratic pretraining costs at full context, while keeping `qk_rope_head_dim` small (64 in `DeepSeekV3ModelArgs`) and decoupled from compressed KV latents. |
| **Gap Diagnosis** | Naive linear position interpolation ($t \to t / s$) compresses *every* frequency equally, destroying fine-grained local token ordering; conversely, unscaled RoPE fails catastrophically past $L_{\text{orig}}$ because unseen phase angles violate the pretrained boundary constraint. |

---

## 3. First-Principles Mechanism & Fundamental Limit

- **Fundamental Limit:** `boundary_constraint` — a model pretrained up to `original_seq_len` has only observed phase angles $\theta_i \cdot \Delta$ inside $[0, L_{\text{orig}} \cdot \theta_i]$ for slow frequencies ($\theta_i < 2\pi / L_{\text{orig}}$). Crossing $L_{\text{orig}}$ breaches that angular boundary.
- **Why YaRN Works:** High-frequency pairs already complete $\ge 32$ full $2\pi$ cycles within `original_seq_len`, so their angles are already densely sampled; leaving them unscaled preserves local syntax. Low-frequency pairs complete $< 1$ cycle, so scaling them by `1 / rope_factor` keeps their total phase sweep inside the pretrained boundary.
- **Disproof Test:** Evaluate perplexity and needle-in-a-haystack retrieval at $4\times L_{\text{orig}}$ after brief fine-tuning comparing (a) unscaled RoPE, (b) uniform linear interpolation, and (c) YaRN (`beta_fast=32, beta_slow=1` + `mscale`); if uniform scaling matches YaRN on local copy/syntax tasks or unscaled RoPE does not degrade past $L_{\text{orig}}$, the frequency-partitioned boundary explanation fails.
