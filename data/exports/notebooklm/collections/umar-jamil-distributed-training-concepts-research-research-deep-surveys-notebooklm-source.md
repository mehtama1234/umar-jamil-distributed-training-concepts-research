# umar-jamil-distributed-training-concepts-research — Collection: research-deep-surveys

> Auto-compiled by Signal-Desk Backfill Engine (`2026-12-21`) | Files: 12

## Source: `research/deep-surveys/01-transformer-flops-and-arithmetic-intensity.md`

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
1. **Counting only active weights:** Weights are grouped into lookup-table embeddings (`nparams_embedding`), dense layer weights (`nparams_dense`), route

## Source: `research/deep-surveys/02-rope-and-yarn-long-context-scaling.md`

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
   - Converts `x` to 32-bit floating point (`float32`), groups adjacent numbers into 2D pairs (`torch.view

## Source: `research/deep-surveys/03-multi-head-latent-attention-and-weight-absorption.md`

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
   - Position rotations (RoPE) are applied only to `q_pe` (`[B, S, n_heads, 64]`) and `k_pe` (`[B, S, 1, 64]`, shared across all heads via `.expand(-1, -1, self.n_hea

## Source: `research/deep-surveys/04-distributed-autograd-and-collectives.md`

# Deep Survey 04: Sharing Gradients and Global Checks Across Multiple GPUs

- **Slug:** `04-distributed-autograd-and-collectives`
- **Primary Local Sources:**
  - `raw-material/torchfeather/torchfeather/distributed/utils.py` (SHA-256: `2452f3afdec161e1d5b2520c5c94ba774a407033f357e64e693cfb2b1164ab65`)
  - `raw-material/torchfeather/torchfeather/distributed/parallel_dims.py` (lines 11–269: `ParallelDims`, `build_mesh`, `unflatten_mesh`)
- **Fundamental Limit:** `information`
- **Cross-Course & Lesson Connections:**
  - `cmu-10714-deep-learning-systems-concepts-research`: `reverse-mode-autodiff-cost`
  - `stanford-cs149-parallel-computing-concepts-research`: `communication-to-computation-surface-volume`

---

## 1. Plain-Language Problem & First-Principles Cause-and-Effect

When a model is too big or too slow for one GPU, we split the work across $P$ GPUs. Each GPU now holds only a piece of the information: either a slice of the training text, a slice of the model's layers, or a slice of each weight table.

This hits the **`information`** limit: no single GPU sees the whole picture on its own. For the cluster of $P$ GPUs to compute the exact same weight updates as one giant imaginary GPU, the chips must exchange missing numbers at exact moments:
1. **Summing local learning signals (`AllReduce`):** If two GPUs hold the same weight $W$ and process different batches of text, each GPU computes its own partial weight-update gradient $\nabla_W L$. Neither GPU has the true average gradient until they sum their partial gradients together.
2. **Splitting the sum into two cheaper steps (`ReduceScatter` + `AllGather`):** Instead of sending $M$ bytes from every GPU to a single boss GPU, a ring exchange splits the $M$-byte gradient into $P$ pieces. First, every GPU receives the summed result for only its assigned $1/P$ piece (**`ReduceScatter`**, moving $\frac{P-1}{P} M$ bytes per GPU). Second, if all GPUs need the full summed table, each GPU broadcasts its $1/P$ piece to the others (**`AllGather`**, also moving $\frac{P-1}{P} M$ bytes per GPU). Total traffic is $2\frac{P-1}{P} M$ bytes per GPU (for example, $150\text{ MB}$ per GPU for a $100\text{ MB}$ table across $P = 4$ GPUs).
3. **Global safety checks across different model slices:** Before updating weights, training measures the total size (norm) of all gradients across the entire model and scales them down if they exceed a limit (gradient clipping). If the model's layers are split across a pipeline of GPUs, Stage 0 only knows the gradient size of early layers, and Stage 1 only knows the gradient size of late layers. Without summing the squared sizes across the pipeline GPU group, Stage 0 and Stage 1 scale their weights by different amounts—corrupting the math.

---

## 2. Verified Local Implementation Details (`torchfeather`)

In `raw-material/torchfeather/torchfeather/distributed/parallel_dims.py` (lines 11–269) and `utils.py` (lines 26–375):

1. **Building Coordinated GPU Grids (`parallel_dims.py`, lines 58–148):**
   - `ParallelDims.build_mesh()` starts with a single flat list of all GPUs (`"world"`) and reshapes it into three synchronized multi-dimensional coordinate views:
     - `dataloading_mesh`: `("pp", "batch", "cp", "tp")` — tells GPUs which slice of training text to load.
     - `dense_mesh`: `("pp", "dp_replicate", "fsdp", "tp")` where `fsdp = dp_shard * cp` — tells dense layers how to split weights and data.
     - `sparse_mesh`: `("pp", "dp_replicate", "efsdp", "ep", "etp")` where `dp_shard * cp * tp = efsdp * ep * etp` — lets expert layers borrow GPUs from context and tensor groups.
   - Any axis of size `1` uses a no-op `"fake"` group (`_mesh_exist`, lines 58–80), except `fsdp` (kept real so mixed-precision rules still run) and `efsdp` (kept real whenever `ep > 1`).
2. **Global Metrics, Random Seeds, Timeouts, and Gradient Clipping (`utils.py`):**
   - `_dist_reduce` (`lines 26–49`): Uses PyTorch functional collectives (`funcol.all_reduce`) to compute `MAX`, `SUM`, or `AVG` of a scalar across a GPU group after converting sharded tensors to full values via `.full_tensor()`.
   - `set_determinism` (`lines 82–146`): Sends GPU 0's random seed to all GPUs and adds an offset along `distinct_seed_mesh_dims` (default `["pp"]`) so GPUs running the same layer share identical random dropout patterns while different pipeline stages stay independent.
   - `set_pg_timeouts` (`lines 211–232`): Runs `torch.distributed.barrier(...)` and `device_module.synchronize()` *before*

## Source: `research/deep-surveys/05-data-parallelism-fsdp-and-hsdp-sharding.md`

# Deep Survey 05: Splitting Model Memory Across GPUs (Data Parallelism, FSDP, and HSDP)

- **Slug:** `05-data-parallelism-fsdp-and-hsdp-sharding`
- **Fundamental Limit:** `waiting_or_movement`
- **Primary Local Sources:**
  - `raw-material/torchfeather/torchfeather/distributed/model_parallel.py`
  - `raw-material/torchfeather/torchfeather/distributed/activation_checkpoint.py`
- **Cross-Course & Lesson Connections:**
  - `mit-65940-efficient-ai-concepts-research`: `distributed-training-and-zero-fsdp`
  - `stanford-cs336-lm-from-scratch-concepts-research`: `sharded-parallelism-and-distributed-scaling`
  - `cmu-10714-deep-learning-systems-concepts-research`: `activation-checkpointing-tradeoff`

---

## 1. Plain-Language Problem & First-Principles Cause-and-Effect

To train a model faster, we can give each GPU a different slice of training text. In basic **Distributed Data Parallelism (DDP)**, every single GPU keeps a complete copy of:
1. All model weights ($\Psi$ numbers, 2 bytes each in 16-bit BF16),
2. All weight-update gradients (2 bytes each),
3. A 32-bit master copy of the weights (4 bytes each), plus two running averages kept by the AdamW optimizer—momentum (4 bytes) and variance (4 bytes).

Adding those together gives $2 + 2 + 4 + 4 + 4 = 16\Psi$ bytes of fixed memory per GPU. For a 7-billion-weight model ($\Psi = 7 \times 10^9$), that is **$112\text{ GB}$ per GPU**, which does not fit inside an $80\text{ GB}$ GPU at all—even before loading a single word of training text. Training fails to start because of **`waiting_or_movement`** and finite local memory capacity.

**Fully Sharded Data Parallelism (FSDP)** removes this duplication: instead of storing all $16\Psi$ bytes on every GPU, it slices the weights, gradients, and optimizer states across $N$ GPUs so each GPU stores only $16\Psi / N$ bytes ($1.75\text{ GB}$ per GPU on $64$ GPUs). Whenever a layer is about to run:
1. **Gather before math (`AllGather`):** Every GPU fetches the missing pieces of just that one layer's weights over the network.
2. **Compute and discard:** Each GPU multiplies its local text slice by the full layer weights, then frees the borrowed weight pieces right away.
3. **Send back updates (`ReduceScatter`):** After the backward step computes weight updates, GPUs sum them and keep only their assigned $1/N$ slice.

**Why Hybrid Sharding (HSDP) beats pure FSDP across multiple servers:**
GPUs inside one 8-GPU server talk over fast internal wires (NVLink, around $900\text{ GB/s}$). Servers talk to other servers over slower network cables (InfiniBand, around $50\text{ GB/s}$). If you run pure FSDP across $64$ GPUs ($8$ servers), every single layer must pull weights across the slower network cables ($840\text{ ms}$ of network waiting per step in our lab model). **Hybrid Sharded Data Parallelism (HSDP)** keeps FSDP sharding *inside* each 8-GPU server (`dp_shard = 8`, $14.0\text{ GB}$ static state per GPU) and only replicates across servers (`dp_replicate = 8`), cutting communication time from $840\text{ ms}$ down to $116.67\text{ ms}$ (a $7.2\times$ speedup).

---

## 2. Verified Local Implementation Details (`torchfeather`)

In `raw-material/torchfeather/torchfeather/distributed/model_parallel.py` and `activation_checkpoint.py`:

1. **DDP (`apply_ddp`, `model_parallel.py`, lines 13–29):**
   - Calls PyTorch's `replicate(model, device_mesh=dp_mesh, bucket_cap_mb=100)` and sets `torch._dynamo.config.optimize_ddp` to `"python_reducer_without_compiled_forward"` when `enable_compiled_autograd` is true, else `"ddp_optimizer"`.
2. **FSDP2 (`apply_fsdp`, `model_parallel.py`, lines 32–169):**
   - Applies `torch.distributed.fsdp.fully_shard` with `MixedPrecisionPolicy(param_dtype=param_dtype, reduce_dtype=reduce_dtype, cast_forward_inputs=False)`.
   - **Resharding policy (`lines 49–60`):** `reshard_after_forward_policy` accepts `"always"`, `"never"`, or `"default"`. Under `"default"`, `reshard_after_forward = not pp_enabled`. When Pipeline Parallelism is active, multiple micro-batches pass through the same layer before the backward step; freeing weights after every micro-batch forces $4\times$ more `AllGather` traffic ($56.0\text{ GB}$ vs $14.0\text{ GB}$ in a 4-microbatch pipeline). Keeping weights assembled (`reshard_after_forward=False`) trades weight memory for zero extra network waiting.
   - **Output layer rule (`lines 111–117`):** For `[norm, output]`, `reshard_after_forward` is only enabled when `reshard_after_forward_policy == "always"`, because 

## Source: `research/deep-surveys/06-pipeline-parallelism-gpipe-1f1b-zero-bubble.md`

# Deep Survey 06: Splitting Layers Across GPUs Without Idle Gaps (Pipeline Parallelism)

- **Slug:** `06-pipeline-parallelism-gpipe-1f1b-zero-bubble`
- **Fundamental Limit:** `feedback_or_delay`
- **Primary Local Sources:**
  - `raw-material/frontier-sources/zero-bubble-and-controllable-memory-pp.md`
  - `raw-material/torchfeather/minimal_examples/pp_gpipe.py`
  - `raw-material/torchfeather/torchfeather/distributed/pipeline_parallel.py`
- **Cross-Course & Lesson Connections:**
  - `berkeley-ee290-scalable-ai-concepts-research`: `multi-dimensional-parallelism-and-communication`
  - `stanford-cs336-lm-from-scratch-concepts-research`: `sharded-parallelism-and-distributed-scaling`
  - `stanford-cs149-parallel-computing-concepts-research`: `amdahls-law-serial-bottleneck`, `latency-hiding-hardware-multithreading`

---

## 1. Plain-Language Problem & First-Principles Cause-and-Effect

When a model's layers are split sequentially across $P$ GPUs (called **pipeline stages**), GPU $s+1$ cannot start its forward calculation on a piece of data until GPU $s$ finishes its layers and sends the output numbers across the wire. Likewise, during learning, GPU $s$ cannot run its backward step until GPU $s+1$ finishes and sends back the error signal.

This sequential wait is the **`feedback_or_delay`** limit. While the first batch travels down the line and back, upstream and downstream GPUs sit idle. Those empty idle slots are called the **pipeline bubble**.

To shrink idle time, we slice the training batch into $M$ smaller **micro-batches** so different GPUs can work on different micro-batches at the same time. Three schedules handle this differently:
1. **GPipe (all forwards, then all backwards):** Each GPU runs forward on all $M$ micro-batches before starting any backward step. With $P = 4$ stages and $M = 8$ micro-batches, total time slots are $33$, the bubble fraction is $(P - 1) / (M + P - 1) = 3 / 11 \approx 27.27\%$, and each GPU must store saved intermediate numbers for all $8$ micro-batches at once (`O(M)` peak memory).
2. **1F1B (One Forward, One Backward):** After filling the pipeline, each GPU alternates 1 forward micro-batch and 1 backward micro-batch. The bubble fraction stays the same ($27.27\%$), **but peak saved memory drops from $M = 8$ down to $P = 4$** (`O(P)`), because finished backward steps free their saved memory immediately.
3. **Zero Bubble (`ZB-V` / V-schedule):** Standard 1F1B treats each backward step as one indivisible block. In reality, backward math has two independent parts:
   - **$B$ (input-error gradient):** Computes the error signal needed by the previous stage—this is on the critical waiting path.
   - **$W$ (weight-update gradient):** Computes how much to adjust this stage's own weights—other GPUs do **not** need this result at all! It only has to finish before the final optimizer update.
   By splitting backward into $B$ and $W$ and sliding $W$ tasks into the empty idle gaps, **Zero Bubble** cuts the bubble fraction on $P=4, M=8$ from $27.27\%$ down to **$4.0\%$** ($25$ total slots instead of $33$) while keeping peak memory at $4$ units.

---

## 2. Verified Local Implementation Details (`torchfeather` & Frontier Sources)

In `raw-material/torchfeather/minimal_examples/pp_gpipe.py` and `raw-material/torchfeather/torchfeather/distributed/pipeline_parallel.py`:

1. **Explicit GPipe Schedule (`pp_gpipe.py`):**
   - Models a 2-stage pipeline (`PP_SIZE = 2`, `DP_REPLICATE_SIZE = 4`, `LOCAL_BATCH_SIZE = 8`, `MICRO_BATCH_SIZE = 2`, giving $M = 4$ micro-batches) using explicit timestamp schedules (`build_stage_zero_schedule`, lines 86–115; `build_stage_one_schedule`, lines 118–144).
   - Stage 0 sends activations to Stage 1 via non-blocking `dist.isend` / `dist.irecv` and `wait()`, finishes all $4$ forwards, waits for Stage 1's backward error signals, runs all $4$ backwards, and finishes with `ALL_REDUCE_GRADS` across the data-parallel group.
2. **Single-Stage vs. Multi-Stage Schedules (`pipeline_parallel.py`, lines 30–118, 282–332):**
   - `pipeline_llm` chooses between `PipelineScheduleSingle` (1 stage per GPU: GPipe, 1F1B) and `PipelineScheduleMulti` ($\ge 2$ virtual stages per GPU: Interleaved 1F1B, `ScheduleZBVZeroBubble`).
   - `pipeline_module_split` (lines 282–332) places virtual stages onto physical GPUs in two ways:
     - **`loop` style:** GPU $i$ holds stages $i, i + P, i + 2P, \dots$ (for $P=4$ GPUs and $8$ stages: GPU 0 holds `(0, 4)`, GPU 1 holds `(1, 5)`).
     - **`v` style (`ScheduleZBVZ

## Source: `research/deep-surveys/07-tensor-parallelism-and-block-matmul.md`

# Deep Survey 07: Splitting Individual Matrix Multiplies Across GPUs (Tensor Parallelism)

- **Slug:** `07-tensor-parallelism-and-block-matmul`
- **Fundamental Limit:** `waiting_or_movement`
- **Primary Local Sources:**
  - `raw-material/torchfeather/minimal_examples/tp_attention.py`
  - `raw-material/torchfeather/minimal_examples/tp_swiglu.py`
  - `raw-material/torchfeather/minimal_examples/block_matrix_multiply.py`
- **Cross-Course & Lesson Connections:**
  - `cmu-10714-deep-learning-systems-concepts-research`: `cache-tiled-matrix-multiplication`
  - `stanford-cs149-parallel-computing-concepts-research`: `communication-to-computation-surface-volume`

---

## 1. Plain-Language Problem & First-Principles Cause-and-Effect

Even if you split layers across GPUs (Pipeline Parallelism) and split data across GPUs (Data/FSDP Parallelism), a single layer can still be too wide or too slow for one GPU. **Tensor Parallelism (TP)** splits each individual matrix multiplication across $P$ GPUs.

The physical constraint is **`waiting_or_movement`**: how many times must GPUs pause and send numbers to each other inside a single layer?

Block matrix multiplication (`block_matrix_multiply.py`, lines 6–45) shows the exact rule using $Q \in \mathbb{R}^{4\times 4}$ and $K \in \mathbb{R}^{4\times 8}$ split into $2\times 2$ tiles: $c_{ij} = q_{i0} k_{0j} + q_{i1} k_{1j}$.
- **Splitting output columns (Column-Parallel):** GPU 0 computes the left columns ($j = 0, 1$) and GPU 1 computes the right columns ($j = 2, 3$). Their results never overlap, so they need **zero communication** between GPUs.
- **Splitting the inner summed dimension (Row-Parallel):** GPU 0 computes $q_{i0} k_{0j}$ and GPU 1 computes $q_{i1} k_{1j}$. Neither GPU has the true answer until they add their partial results together across the wire (`AllReduce` or `ReduceScatter`).

**The key design trick:** Pair a **Column-Parallel** first multiply with a **Row-Parallel** second multiply!
1. The first multiply splits its output columns across GPUs with **zero communication**.
2. The elementwise nonlinear step (such as `SiLU` or attention softmax) runs locally on each GPU's own columns, also with **zero communication**.
3. The second multiply takes those already-split columns as its inner input dimension, multiplies by its row-sliced weights, and performs **only one** sum-and-scatter (`ReduceScatter`) at the very end.

Adding **Sequence Parallelism** on the normalization and skip-connection steps (`Shard(1)` along sequence length) ensures those activations are not duplicated on every GPU, without adding any extra network bytes (because `AllGather` + `ReduceScatter` moves the exact same byte volume as `AllReduce`).

---

## 2. Verified Local Implementation Details (`torchfeather`)

In `raw-material/torchfeather/minimal_examples/tp_swiglu.py`, `tp_attention.py`, and `block_matrix_multiply.py`:

1. **SwiGLU Feed-Forward Block (`tp_swiglu.py`, lines 144–198):**
   - Input `x` (`[BATCH_SIZE=2, SEQUENCE_LENGTH=4, HIDDEN_SIZE=8]`) starts split along the sequence dimension across `EXPECTED_WORLD_SIZE=2` GPUs, while `norm_weight` is copied on both GPUs. Each GPU normalizes its own sequence slice independently.
   - `normalized.redistribute(mesh, [Replicate()])` gathers the full sequence (`AllGather`) before the linear layers.
   - `gate_weight` and `up_weight` (`[INTERMEDIATE_SIZE=16, HIDDEN_SIZE=8]`) are split along output rows (`Shard(0)`, Column-Parallel). Each GPU computes half of the `16` intermediate channels, so `F.silu(gate) * up` runs locally with zero network traffic.
   - `down_weight` (`[8, 16]`) is split along input columns (`Shard(1)`, Row-Parallel). Multiplying produces partial sums (`Partial()`), and `redistribute(mesh, [Shard(1)])` sums and splits them (`ReduceScatter`) back into sequence-sliced `down_sequence` before adding the residual `x + down_sequence`.
2. **Multi-Head Attention Block (`tp_attention.py`, lines 186–257):**
   - `q_weight`, `k_weight`, and `v_weight` are split along output rows (`Shard(0)`). After splitting into heads, `NUM_HEADS=4` becomes `2` heads per GPU.
   - Each GPU runs causal attention (`F.scaled_dot_product_attention(..., is_causal=True)`) independently on its `2` local heads.
   - `output_weight` is split along input columns (`Shard(1)`), producing partial sums that `ReduceScatter` back to sequence-sliced tensors before the residual add.

---

## 3. Three-Lens Reality Check & Gap Diagnosis

| Lens | Verified Finding |
| :--- | :--- |
| **Acad

## Source: `research/deep-surveys/08-context-parallelism-ring-attention-and-liquidcp.md`

# Deep Survey 08: Splitting Long Texts Across GPUs (Context Parallelism, Ring Attention, and LiquidCP)

- **Slug:** `08-context-parallelism-ring-attention-and-liquidcp`
- **Fundamental Limit:** `boundary_constraint`
- **Primary Local Sources:**
  - `raw-material/frontier-sources/context-parallelism-ring-ulysses-liquidcp.md`
  - `raw-material/torchfeather/minimal_examples/ring_attention.py`
- **Cross-Course & Lesson Connections:**
  - `stanford-cs336-lm-from-scratch-concepts-research`: `gpu-arithmetic-intensity-and-flash-attention`
  - `mit-65940-efficient-ai-concepts-research`: `long-context-attention-sinks-and-lserve`
  - `stanford-cs149-parallel-computing-concepts-research`: `communication-to-computation-surface-volume`

---

## 1. Plain-Language Problem & First-Principles Cause-and-Effect

When a model reads or trains on very long texts (such as $128{,}000$ to $1{,}000{,}000$ tokens), the saved intermediate values and Key/Value tables for a single document exceed one GPU's memory. That hits a hard **`boundary_constraint`**: the sequence does not fit on one chip.

**Context Parallelism (CP)** splits the text along its length across $P$ GPUs, so each GPU holds only $S/P$ tokens of Query ($Q$), Key ($K$), and Value ($V$).

To compute attention, every token in $Q$ must compare itself against all earlier tokens in $K$ and $V$—even the tokens sitting on other GPUs! **Ring Attention** solves this without ever building the full $S \times S$ score table on one GPU:
1. Each GPU keeps its own $Q$ slice stationary and passes its $(K, V)$ slice around a logical ring of $P$ GPUs in $P$ steps.
2. **Online Softmax Rescaling:** Because each GPU sees only one $(K, V)$ block at a time, it tracks three running numbers per query: the largest score seen so far (`running_max`), the sum of exponentials (`running_sum`), and the weighted value sum (`running_values`). Whenever a new block has a higher maximum score, the GPU multiplies its older sums by $\exp(\text{old\_max} - \text{new\_max})$ so the final division matches exact single-GPU attention.

**Two Hidden Boundary Traps:**
1. **Causal Masking Skew:** Language models only allow a token to look at *earlier* tokens, never future tokens. If you split the text into contiguous chunks (`Rank 0` gets tokens `0..1`, `Rank 3` gets tokens `6..7`), `Rank 0` skips $3$ out of $4$ blocks (it only checks its own block) while `Rank 3` computes all $4$ blocks! In our 4-GPU lab check, that creates a **$4.0\times$ work imbalance** and drops cluster utilization to **$62.5\%$** because fast GPUs sit idle waiting at ring barriers.
2. **Ulysses Head-Count Ceiling:** An alternative method (**DeepSpeed Ulysses**) uses `AllToAll` to swap from "split by sequence" to "split by attention head" so each GPU runs local attention in one shot. However, Ulysses hits a hard **`boundary_constraint`**: you cannot split $n_{kv}$ Key/Value heads across more than $n_{kv}$ GPUs ($P \le n_{kv}$). With Grouped-Query Attention where $n_{kv} = 8$, Ulysses cannot scale to $16$ GPUs without duplicating KV heads.

**LiquidCP** (`arXiv:2611.04401v1`) fixes both traps by breaking attention into fine-grained region tasks (`MegaRing` for training/prefill, `MegaDCP` for generation) and balancing causal work across GPUs (`1.0\times` imbalance, `100%` utilization even on packed variable-length documents).

---

## 2. Verified Local Implementation Details (`torchfeather` & Frontier Sources)

In `raw-material/torchfeather/minimal_examples/ring_attention.py`:
- Splits a sequence of length `SEQUENCE_LENGTH = 8` (`BATCH_SIZE = 1`, `NUM_HEADS = 2`, `HEAD_DIM = 4`) across `EXPECTED_WORLD_SIZE = 4` GPUs (`local_sequence_length = 2` tokens per GPU).
- **Ring rotation (`rotate_tensors`, lines 38–53):** Uses `dist.batch_isend_irecv` to send `(k, v)` to `(rank + 1) % world_size` and receive from `(rank - 1) % world_size`.
- **Online Softmax (`ring_attention`, lines 67–121):**
  - `new_max = torch.maximum(running_max, block_max)`
  - `previous_scale = torch.exp(running_max - new_max)`
  - `running_sum = previous_scale * running_sum + probabilities.sum(dim=-1)`
  - `running_values = previous_scale.unsqueeze(-1) * running_values + torch.matmul(probabilities, current_v)`
  - Final output: `running_values / running_sum.unsqueeze(-1)`.
- **Causal Skip (`lines 89–112`):** At ring step `step`, the incoming $(K, V)$ block belongs to `owner = (rank - step) % world_size`. If `owner > rank`, the rank runs `causal_skip`; if `owner == rank`, it applies `apply_loc
