# umar-jamil-distributed-training-concepts-research — Data Parallelism, FSDP & HSDP Sharding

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
   - **Output layer rule (`lines 111–117`):** For `[norm, output]`, `reshard_after_forward` is only enabled when `reshard_after_forward_policy == "always"`, because the backward step starts immediately at the output layer.
   - **Manual loss scaling (`disable_fsdp_gradient_division`, lines 171–178):** Sets `module.set_gradient_divide_factor(1.0)` on every `FSDPModule` so gradients can be divided once by the true global valid-token count.
   - **MoE + Expert Parallelism + Prefetching (`lines 78–169`):** Shards `moe.experts` across `dp_replicate_efsdp_mesh`. If `efsdp_degree * ep_degree > moe.experts.num_experts`, slicing along dimension `0` (experts) would leave some GPUs with zero experts, so it switches to dimension `1` (`Shard(1)`). Because expert routing syncs with the CPU can disrupt automatic prefetching, lines 126–169 wire explicit `set_modules_to_forward_prefetch` and `set_modules_to_backward_prefetch` chains.
3. **Activation Checkpointing (`apply_ac`, `activation_checkpoint.py`, lines 143–166):**
   - **Full AC (`_apply_full_ac`):** Wraps each transformer block with `ptd_checkpoint_wrapper(..., preserve_rng_state=False)`—discarding intermediate values during forward and recomputing them during backward to save memory.
   - **Selective AC (`_apply_layer_sac` / `_apply_op_sac`):** Saves every `N`-th layer, or uses `create_selective_checkpoint_contexts` (`"op"` mode) to keep expensive attention results in `op_sac_save_list` while recomputing every second matrix multiply (`aten.mm.default` / `aten.linear.default`). It also disables Dynamo's LRU cache (`torch._C._dynamo.eval_frame._set_lru_cache(False)`) so pipeline micro-batches do not trigger cache assertion errors.

---

## 3. Three-Lens Reality Check & Gap Diagnosis

| Lens | Verified Finding |
| :--- | :--- |
| **Academia** | ZeRO/FSDP maps the exact tradeoff between memory and network bytes: sharding weights, gradients, and optimizer states reduces static memory from $16\Psi$ to $16\Psi / N$ bytes per GPU, while raising communication volume by $1.5\times$ ($3\Psi$ bytes vs $2\Psi$ bytes in DDP). |
| **Industrial Research Labs** | PyTorch FSDP2 (`fully_shard`), 2D HSDP, and Selective Operator Activation Checkpointing (`_apply_op_sac`) overlap weight fetching with math and avoid recomputing expensive attention operations. |
| **Industry Production** | Clusters keep FSDP sharding inside fast 8-GPU NVLink servers (`dp_shard`) and replicate across servers (`dp_replicate`), while setting `reshard_after_forward=False` whenever pipeline micro-batches are active. |
| **Gap Diagnosis** | Textbooks often assume FSDP network transfers hide completely behind math. Under small batches, pipeline micro-batches, or MoE CPU-GPU syncs, network waiting stalls the math circuits unless HSDP, explicit prefetching, and resharding policies are configured to match the hardware wires. |

---

## 4. Falsifiable Disproof Test

Compare a 64-GPU pure FSDP run against an $8 \times 8$ HSDP run (8-GPU NVLink inner shard, 8-way outer replicate) on a 7B-weight model. Measure static memory per GPU and per-step communication wait time. If pure FSDP does not spend roughly $7\times$ more time waiting on inter-node `AllGather`/`ReduceScatter` traffic than HSDP, or if `reshard_after_forward=True` does not increase `AllGather` bytes proportionally to micro-batch count during pipelining, the `waiting_or_movement` explanation is falsified.

---

# Data Parallelism, FSDP & HSDP Sharding

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** split, share, box, fetch, fast, link

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** How can a cluster of GPUs train a model that is too big for any single chip's memory, without spending all their time passing weights over slow cables?

Each GPU keeps only a small split of the model in its own memory and borrows missing pieces right before each layer runs. Once that step ends, it drops the borrowed pieces and shares only its updates. When the link between boxes is slow, you split weights only inside each fast box and keep full copies across boxes.

## 5-Rung Why-Ladder (Fundamental Limit: `waiting_or_movement`)
1. **What changed:** Instead of every GPU storing a full copy of parameters, gradients, and optimizer states, FSDP shards them across ranks, gathers weights right before each layer runs, and scatters summed gradients right after backward; HSDP restricts this sharding to fast intra-node links and replicates across nodes.
2. **Why it helps:** Sharding cuts static memory per GPU by the shard group size, while keeping sharded gathers inside fast NVLink islands avoids waiting on slow inter-node network links during every layer.
3. **Why that matters:** Removes the single-GPU memory wall while bounding the network waiting time caused by moving full layer weights across slow inter-node fabrics.
4. **Simple picture:** Eight GPUs in one box each store one-eighth of the model weights, pull a neighbor's piece across fast local wires just before each layer runs, and drop it right after so memory stays 8x smaller without crossing slow box cables.
5. **What would disprove it:** If you run full FSDP across slow inter-node Ethernet on a model that already fits in one node's memory, step time will worsen compared to HSDP or DDP because inter-node AllGather waiting exceeds compute time.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** Eight GPUs inside one server box split a 112 GB model into 14 GB per chip and swap layers over fast 900 GB/s intra-box wires, while separate boxes keep independent copies and sync updates once per step over slower 50 GB/s cables.
- **Where the analogy breaks:** In real training, each GPU does not merely read weights; it must also run backward math, reduce-scatter gradients, and update its owned optimizer state, and pipeline microbatching may hold gathered weights across microbatches.
- **Boundary / counterexample:** If the model is small enough that 16*Psi fits in single-GPU HBM, or if batch size is too small to overlap AllGather with compute, DDP is faster than FSDP because it communicates only once per step instead of before every layer.
- **Transfer puzzle:** A team scales training from 1 node (8 GPUs on NVLink) to 8 nodes (64 GPUs on InfiniBand) using pure 64-way FSDP, and sees GPU utilization drop from 52% to 18%. *Why did utilization collapse, and what mesh change fixes it without running out of memory?*
  - *Strong answer:* Identifies that 64-way FSDP sends per-layer AllGather/ReduceScatter traffic over slow inter-node InfiniBand, causing waiting_or_movement stalls; switches to HSDP (8-way FSDP intra-node on NVLink, 8-way DP replicate inter-node).
  - *Common misconception:* Assumes adding more GPUs with pure FSDP always speeds up training or that increasing batch size alone eliminates inter-node AllGather latency.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **DDP (Distributed Data Parallel)** (every worker keeps a full copy on their desk and averages updates once per step), **FSDP (Fully Sharded Data Parallel / ZeRO-3)** (workers split weights, gradients, and optimizer states, fetching pieces just in time), **HSDP (Hybrid Sharded Data Parallel)** (split inside a fast room (intra-node NVLink) and copy across rooms (inter-node DP)), **AllGather / ReduceScatter** (collectives that borrow missing splits before a step and return summed updates after), **Selective Activation Checkpointing (SAC)** (discarding cheap intermediate results and recomputing them during backward to save desk space)
- **Source:** `raw-material/torchfeather/torchfeather/distributed/model_parallel.py` (SHA-256: `9c9d69635aaa7b61…`)
- **What proof does not establish:** model_parallel.py defines the FSDP2, DDP, MoE-EFSDP, and prefetching configuration in torchfeather; it does not contain hardware benchmark numbers on multi-node InfiniBand clusters.
