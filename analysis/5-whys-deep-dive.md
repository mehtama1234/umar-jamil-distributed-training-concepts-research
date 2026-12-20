# 5-Whys Deep Dive: Building a Distributed Training Framework from First Principles

This guide explains all 12 parts of **Umar Jamil's 20-hour distributed training codebase** (`hkproj/torchfeather`). It uses **everyday words first** and traces each design choice to one **Fundamental Limit**: `waiting_or_movement`, `boundary_constraint`, `information`, `feedback_or_delay`, or `incentive_or_proxy_gap`.

All numbers below come from the verification scripts in `data/exports/lab-verification-results.json`.

---

## Wave 1: Transformer Foundations, MLA & Distributed Autograd

### 1. Model Size, Math Steps & Data Movement
**Slug:** `01-transformer-flops-and-arithmetic-intensity` | **Fundamental Limit:** `waiting_or_movement`

1. **Why It Works (Plain Causal Mechanism)**
   A chip can multiply and add numbers only after it copies weight tables from slow chip memory (`HBM`) into fast on-chip scratchpad memory (`SRAM`). When you group many words into one batch, the chip uses each copied weight across hundreds or thousands of math steps before dropping it. More math steps per copied byte keeps the math units busy instead of waiting on wires.

2. **Why It Is a Problem (What Breaks Without It)**
   When a model writes one word at a time (`M = 1` decode), the chip copies the entire weight table just to use each number once. The ratio of math steps to bytes moved drops to **0.999 FLOP/byte**. That is far below the H100 chip's balance point of **295.22 FLOP/byte**, where math speed equals memory wire speed. As a result, the math units sit idle waiting for numbers to arrive. Counting only total math steps hides this delay and leads teams to buy faster math chips that still wait on memory wires.

3. **Why It Is Challenging (Physical / Communication / Memory Trade-Off)**
   You cannot grow batch size `M` forever to reuse weights. Every extra word in a batch needs saved middle results and saved past keys and values in chip memory (`HBM`). Growing `M` from `1` (**0.999 FLOP/byte**) to `32` (**31.42 FLOP/byte**), then `512` (**394.82 FLOP/byte**), and `4096` (**1213.89 FLOP/byte**) trades memory space for math reuse. In Mixture-of-Experts models, each word only reads and multiplies its chosen **active weights** (`N_active`). Total weight count therefore misleads both memory-traffic and math-step estimates.

4. **Deep 5-Whys Chain**
   - **Why 1:** Why does one-word-at-a-time text generation run much slower per word than reading a prompt or training? Because each step does only **0.999** math steps per byte moved instead of **394.82–1213.89** math steps per byte.
   - **Why 2:** Why is the math-per-byte ratio so low at `M = 1`? Because multiplying a list by a table uses each weight number for just one word before removing it from fast on-chip memory (`SRAM`).
   - **Why 3:** Why can't the chip keep all weights inside fast on-chip memory (`SRAM`)? Because a large model (`9.0B` linear math steps + `3.40B` attention math steps at 4K words = `12.40B` math steps per word) needs gigabytes of storage, while on-chip `SRAM` holds only megabytes.
   - **Why 4:** Why does storing weights in off-chip `HBM` slow the chip down? Because `HBM` wires deliver bytes hundreds of times slower than the chip's math units can multiply them (balance point: **295.22 FLOP/byte** on H100).
   - **Why 5 (Fundamental Limit — `waiting_or_movement`):** Every step is bounded by **moving bytes across wires** from slow storage to fast math units. Until reuse per copied byte passes **295.22**, the math units must **wait on movement**.

5. **Industry Practice & Cross-Course Links**
   - **Primary Source:** `raw-material/torchfeather/torchfeather/model/model.py`, `model_args.py`
   - **How Clusters Use This:** Serving systems split prompt reading (`M >= 512`, math-bound) from word-by-word writing (`M = 1..32`, wire-bound) onto separate GPU pools. They also route each word to a small subset of experts (`N_active << N_total`) and shrink saved past keys and values to move fewer bytes per word.
   - **Cross-Course Links:** `stanford-cs336` (`gpu-arithmetic-intensity-and-flash-attention`), `berkeley-ee290` (`roofline-io-and-kernel-tiling`), `mit-65940` (`roofline-io-aware-gpu-execution`).

---

### 2. RoPE & YaRN Long-Context Extension
**Slug:** `02-rope-and-yarn-long-context-scaling` | **Fundamental Limit:** `boundary_constraint`

1. **Why It Works (Plain Causal Mechanism)**
   **RoPE** (Rotary Position Embedding) marks each word's place in a sentence by turning pairs of numbers by an angle. Fast-turning pairs change angle quickly between nearby words, while slow-turning pairs change angle slowly across thousands of words. When stretching a model 4x past its trained length (`4K -> 16K` words), **YaRN** (selective angle scaling) keeps fast pairs unscaled (**1.0x**) so nearby word order stays sharp. At the same time, it slows down slow pairs (**0.025x**) so their total turn at 16K (**0.0546 rad**) stays inside the angle range seen during 4K training (**0.5462 rad**). A score multiplier (`mscale = 1.3689`) keeps attention weights sharp over the longer window.

2. **Why It Is a Problem (What Breaks Without It)**
   Without scaling, a slow-turning pair at 16K words turns to **2.1848 rad**, four times past its trained **0.5462 rad** limit. Those unseen angles produce broken attention scores and ruin long-range lookup. On the other hand, dividing *every* pair's angle speed by 4 shrinks 1-word steps on fast pairs to **0.25** steps, blurring nearby word order.

3. **Why It Is Challenging (Physical / Communication / Memory Trade-Off)**
   You must split the 64-wide head's number pairs cleanly using wavelength cutoffs (`correction_low_idx = 10`, `correction_high_idx = 23`) with a smooth straight-line blend. Relative-position math must stay exact (verified to **2.26e-13** error). Stretching too far without brief follow-up training still shifts middle-speed pairs and flattens attention focus.

4. **Deep 5-Whys Chain**
   - **Why 1:** Why does attention accuracy drop when inputs exceed the training word limit? Because query-key comparisons see relative rotation angles the weights never saw during training.
   - **Why 2:** Why do only slow-turning pairs go out of range while fast pairs still work? Because fast pairs finish many full `2*pi` turns inside 4K words, so their angles repeat, while slow pairs finish less than one turn.
   - **Why 3:** Why can't we divide all rotation speeds by 4 to keep angles small? Because slowing down fast pairs shrinks 1-word angle differences, erasing fine-grained nearby word order.
   - **Why 4:** Why does YaRN (`1.0x` fast, `0.025x` slow, plus `mscale = 1.3689`) fix both? Because it compresses only the slow pairs that would cross the angle limit, leaves fast pairs untouched, and restores score sharpness.
   - **Why 5 (Fundamental Limit — `boundary_constraint`):** Trained weights work only inside the **rotation-angle boundary** seen in training. Longer inputs require remapping speeds so every pair stays inside its learned **boundary constraint**.

5. **Industry Practice & Cross-Course Links**
   - **Primary Source:** `raw-material/torchfeather/torchfeather/model/rope.py`
   - **How Clusters Use This:** Teams apply YaRN band splitting during mid-training length extensions (such as 4K to 128K) and keep RoPE in its own separate slice inside MLA so position turns do not block weight merging.
   - **Cross-Course Links:** `stanford-cs336` (`smol-architecture-rope-nope-and-stability`).

---

### 3. Multi-Head Latent Attention (MLA), Weight Merging & Laga
**Slug:** `03-multi-head-latent-attention-and-weight-absorption` | **Fundamental Limit:** `waiting_or_movement`

1. **Why It Works (Plain Causal Mechanism)**
   Standard attention saves full per-head keys and values for every past word (**32,768** numbers per word at DeepSeek-V3 size). **MLA** (Multi-Head Latent Attention) shrinks each word into one shared compressed summary (**512** numbers) plus one small position slice (**64** numbers), totaling **576** numbers per word—a **56.89x** reduction in saved memory. During text generation, matrix multiplication order lets us **merge** the key up-projection (`W_UK`) into the query matrix (`W_Q`) and the value up-projection (`W_UV`) into the output matrix (`W_O`), exact to **3.33e-16** error. The chip then reads only the tiny 576-wide summary from memory instead of expanding full keys and values.

2. **Why It Is a Problem (What Breaks Without It)**
   Saving **32,768** numbers per word fills chip memory (`HBM`) fast and forces math units to wait on memory reads during generation. Yet copying **merged MLA** straight into **training** triggers a hidden memory jump. Training must save attention inputs for the backward step in the wider compressed size (**512** numbers per head) instead of the normal head size (**128** numbers). That makes saved training intermediates **4.0x** wider per head, raising peak memory by **20–34%** (**9.2 GB** at DeepSeek-V3 size).

3. **Why It Is Challenging (Physical / Communication / Memory Trade-Off)**
   Position rotation (`RoPE`) must sit in its own separate 64-number slice because it sits between queries and keys and would block merging `W_UK` into `W_Q`. Also, **unmerged** MLA keeps training memory narrow (**128** per head), while **merged** MLA cuts generation memory reads (**56.89x**). When splitting long sequences across GPUs, **Laga** (`arXiv:2607.17644v1`) solves both at once: GPUs share the small **512**-wide summary over network cables (**1.98x** less data sent) and expand to **128** locally on each chip.

4. **Deep 5-Whys Chain**
   - **Why 1:** Why does MLA speed up text generation and allow larger batches? Because it shrinks saved past numbers per word from **32,768** down to **576** (**56.89x** smaller).
   - **Why 2:** Why can weight merging skip expanding keys and values during generation? Because `(Q * W_UK) * c_KV^T` equals `Q * (W_UK * c_KV)^T` (exact to **3.33e-16** error) once RoPE sits in a separate slice.
   - **Why 3:** Why does merged MLA blow up memory if used in training? Because the backward pass must save attention inputs, and merging widens every head from **128** to **512** (**4.0x**).
   - **Why 4:** Why does Laga share the compressed summary over cables and expand locally? Because sending one **512**-wide summary across GPUs moves **1.98x** fewer bytes than sending all heads' keys and values, while local expansion keeps saved backward inputs at width **128**.
   - **Why 5 (Fundamental Limit — `waiting_or_movement`):** Both generation memory reads and cross-GPU sequence transfers are bounded by **bytes moved per step**. MLA plus Laga cut data movement without widening saved training memory.

5. **Industry Practice & Cross-Course Links**
   - **Primary Source:** `raw-material/frontier-sources/mla-weight-absorption-and-laga-sp.md`, `raw-material/torchfeather/minimal_examples/block_matrix_multiply.py`, `torchfeather/model/attention.py`
   - **How Clusters Use This:** Serving engines run merged MLA for word-by-word generation, while training clusters run unmerged MLA (or Laga across sequence-split GPUs) to avoid the **20–34%** training memory spike.
   - **Cross-Course Links:** `berkeley-ee290` (`deepseek-v3-mla-moe-fp8`, `moe-latent-kv-and-sparse-long-context`), `stanford-cs336` (`inference-kv-cache-and-speculative-decoding`).

---

### 4. Distributed Backward Pass, GPU Groups & Sum Exchanges
**Slug:** `04-distributed-autograd-and-collectives` | **Fundamental Limit:** `information`

1. **Why It Works (Plain Causal Mechanism)**
   When data or layers are split across many GPUs, each GPU sees only part of the loss and computes only partial weight updates (gradients). By saving forward inputs locally and trading partial updates over cables—such as splitting a global sum (`AllReduce`) into a split-and-sum step (`ReduceScatter`) plus a share-out step (`AllGather`), moving **150.0 MB/GPU** across 4 GPUs—every GPU gets the exact single-GPU update (**8.88e-16** max error). Separate `DeviceMesh` GPU groups also make sure global checks like gradient clipping (`clip_grad_norm_`) sum across pipeline stages (`pp_mesh`) and expert weights (`ep_params`) before scaling.

2. **Why It Is a Problem (What Breaks Without It)**
   If any GPU group is left out of a global sum, GPUs act on missing numbers. In our test, skipping the pipeline group (`pp_mesh`) sum inside `clip_grad_norm_` leaves Stage 0 scaling its updates by **0.8333** and Stage 1 by **0.625** instead of the true global scale of **0.500** (from `global_pp_grad_norm = 5.0`). That **0.3333** mismatch causes different stages to update at different speeds and silently ruins training.

3. **Why It Is Challenging (Physical / Communication / Memory Trade-Off)**
   Every group exchange requires all GPUs in that group to enter in the exact same order, or the cluster hangs. Changing timeout limits (`set_pg_timeouts`) also needs a sync barrier so fast GPUs do not crash slow GPUs during startup. Meanwhile, the backward pass forces every GPU to keep forward inputs in memory until its backward turn arrives.

4. **Deep 5-Whys Chain**
   - **Why 1:** Why can't each GPU clip and apply its own local weight updates alone? Because clipping divides by total update length; Stage 0's local length gives scale **0.8333** instead of the true global **0.500**.
   - **Why 2:** Why doesn't one GPU already know the global update length? Because it holds only a subset of the model's layers or batch items.
   - **Why 3:** Why split a global sum (`AllReduce`) into `ReduceScatter + AllGather`? Because it spreads both addition and cable traffic evenly across `P` GPUs (**150.0 MB/GPU** in our 4-GPU check) and lets sharded optimizers skip the `AllGather` step.
   - **Why 4:** Why must `ParallelDims` isolate GPU groups and sync timeouts with barriers? Because mismatched group lists or early timeout changes cause hangs or silent math errors.
   - **Why 5 (Fundamental Limit — `information`):** No GPU can compute a globally valid update without **receiving missing state** from every other GPU that contributed to the loss. Distributed training is fundamentally an **information** sharing problem.

5. **Industry Practice & Cross-Course Links**
   - **Primary Source:** `raw-material/torchfeather/torchfeather/distributed/utils.py`, `parallel_dims.py`
   - **How Clusters Use This:** Frameworks like `torchfeather` and `torchtitan` build explicit `DeviceMesh` grids with separate axes for pipeline, data, context, tensor, and expert splits, plus synchronized startup timeouts.
   - **Cross-Course Links:** `cmu-10714` (`reverse-mode-autodiff-cost`), `stanford-cs149` (`communication-to-computation-surface-volume`).

---

## Wave 2: 4D Parallelism (Data, Pipeline, Tensor, Context)

### 5. Data Splitting, FSDP & HSDP Sharding
**Slug:** `05-data-parallelism-fsdp-and-hsdp-sharding` | **Fundamental Limit:** `waiting_or_movement`

1. **Why It Works (Plain Causal Mechanism)**
   **FSDP** (Fully Sharded Data Parallel) splits model weights, gradients, and optimizer states evenly across `N` GPUs. In our 7B-class test, **112.0 GB** of per-GPU state shrinks to **1.75 GB/GPU** at 64-way FSDP. Each GPU borrows missing weights (`AllGather`) right before a layer runs and sends back summed gradient slices (`ReduceScatter`) right after backward. **HSDP** (Hybrid Sharded Data Parallel) keeps that per-layer weight swapping strictly inside fast 8-GPU node links (`NVLink`, **14.0 GB/GPU** static state, easily fitting in **80 GB** memory) and trades gradients only once per step across slower inter-node cables (`InfiniBand`).

2. **Why It Is a Problem (What Breaks Without It)**
   Plain **DDP** (replicated data parallelism) stores full `16*Psi` bytes of weights, gradients, and optimizer states on every GPU—**112.0 GB** in our 7B test—immediately crashing **80 GB** GPUs. Yet pure **64-way FSDP** across 8 nodes sends per-layer weight swaps over slow inter-node cables, costing **840.0 ms** of waiting per step. Switching to **8x8 HSDP** cuts waiting time to **116.67 ms**—a **7.20x speedup**—while still fitting inside **80 GB** memory.

3. **Why It Is Challenging (Physical / Communication / Memory Trade-Off)**
   FSDP trades memory space for per-layer cable transfers and must fetch the next layer's weights early so math overlaps with wire time. Also, when Pipeline Parallelism is active with multiple microbatches, freeing weights after every forward pass (`reshard_after_forward=True`) forces extra weight fetches (**56.0 GB** vs **14.0 GB** when kept until backward). So `torchfeather` disables post-forward resharding whenever pipeline stages are active.

4. **Deep 5-Whys Chain**
   - **Why 1:** Why does plain DDP crash on a 7B model? Because storing **112.0 GB** of weights, gradients, and optimizer states on every GPU exceeds **80 GB** chip memory.
   - **Why 2:** Why does 64-way FSDP run slowly across 8 nodes even though it uses only **1.75 GB/GPU**? Because it spends **840.0 ms** per step waiting for inter-node weight gathers and gradient scatters on every layer.
   - **Why 3:** Why is inter-node FSDP so much slower than intra-node FSDP? Because inter-node `InfiniBand` cables carry roughly 10x fewer bytes per second than intra-node `NVLink` connections.
   - **Why 4:** Why does 8x8 HSDP cut waiting time **7.20x** (**116.67 ms** vs **840.0 ms**)? Because it keeps heavy per-layer weight swapping inside fast 8-GPU nodes (**14.0 GB/GPU**) and syncs gradients across nodes only once per step.
   - **Why 5 (Fundamental Limit — `waiting_or_movement`):** Splitting weights solves memory size by **moving weights on demand**. When movement crosses slow inter-node cables on every layer, GPUs **wait on data movement** unless splitting matches fast local links.

5. **Industry Practice & Cross-Course Links**
   - **Primary Source:** `raw-material/torchfeather/torchfeather/distributed/model_parallel.py`, `activation_checkpoint.py`
   - **How Clusters Use This:** FSDP2 (`fully_shard`) + HSDP + Selective Activation Checkpointing is the standard setup for 7B–70B+ training, automatically setting `reshard_after_forward = not pp_enabled`.
   - **Cross-Course Links:** `mit-65940` (`distributed-training-and-zero-fsdp`), `stanford-cs336` (`sharded-parallelism-and-distributed-scaling`), `cmu-10714` (`activation-checkpointing-tradeoff`).

---

### 6. Pipeline Parallelism: GPipe, 1F1B & Zero Bubble
**Slug:** `06-pipeline-parallelism-gpipe-1f1b-zero-bubble` | **Fundamental Limit:** `feedback_or_delay`

1. **Why It Works (Plain Causal Mechanism)**
   Splitting model layers across `P` pipeline stages lets models exceed one node's memory using small point-to-point handoffs. **1F1B** (one-forward, one-backward) alternates forward and backward microbatches in steady state, cutting peak saved inputs from **8** (`O(M)` in **GPipe**) down to **4** (`O(P)` for `P=4, M=8`). Both still leave **27.27%** of cluster time idle (**33** total time slots). **Zero Bubble** (`arXiv:2401.10241`) splits each backward pass into two parts: **B** (input gradients needed right away by earlier stages) and **W** (weight gradients local to that stage). Packing **W** into the idle startup and finish gaps drops idle time from **27.27%** down to **4.0%** (**25** total slots). Folding two symmetric stages per GPU in a **V-schedule** (`ZB-V`, `arXiv:2405.15362`) keeps peak saved inputs capped at **4**.

2. **Why It Is a Problem (What Breaks Without It)**
   Without pipeline stages, a model larger than one node forces FSDP over slow inter-node cables. With **GPipe**, running all `M` forward passes before backward saves **8** microbatches of inputs, forcing tiny microbatches that underuse math units. With **1F1B**, saved inputs drop to **4**, but over a quarter of cluster time (**27.27%** at `P=4, M=8`) is still spent waiting for downstream backward signals.

3. **Why It Is Challenging (Physical / Communication / Memory Trade-Off)**
   You cannot simply raise `M` to 1,000 to hide the idle gap because global batch size is fixed and tiny microbatches become memory-wire bound. Zero Bubble also requires splitting `B` and `W` math without breaking optimizer sync, and uneven layers (such as heavy word tables) bring back waiting gaps.

4. **Deep 5-Whys Chain**
   - **Why 1:** Why do pipeline stages sit idle at the start and end of a step? Because Stage 0 cannot run backward for microbatch 0 until microbatch 0 travels through all `P` stages and returns.
   - **Why 2:** Why doesn't 1F1B shrink the **27.27%** idle gap even though it halves saved inputs (`8 -> 4`)? Because 1F1B only starts backward earlier; the total round-trip wait across `P-1` handoffs stays the same.
   - **Why 3:** Why can Zero Bubble fill those idle slots without stale weights? Because weight updates (`W`) depend only on local saved inputs and incoming `dY`; earlier stages do not wait on `W` to run their own `B`.
   - **Why 4:** Why add V-schedules (`ZB-V`) on top of Zero Bubble? Because delaying `W` keeps inputs alive longer unless folding two stages per GPU caps peak saved inputs at **4**.
   - **Why 5 (Fundamental Limit — `feedback_or_delay`):** Sequential stage links create an unavoidable **round-trip feedback delay**. Only local `W` work off the return path can fill that delay gap.

5. **Industry Practice & Cross-Course Links**
   - **Primary Source:** `raw-material/frontier-sources/zero-bubble-and-controllable-memory-pp.md`, `raw-material/torchfeather/minimal_examples/pp_gpipe.py`, `torchfeather/distributed/pipeline_parallel.py`
   - **How Clusters Use This:** DeepSeek-V3's DualPipe and Zero-Bubble V-schedules (`ScheduleZBVZeroBubble`) replace classic 1F1B to push pipeline idle time under 5% without blowing memory budgets.
   - **Cross-Course Links:** `berkeley-ee290` (`multi-dimensional-parallelism-and-communication`), `stanford-cs149` (`amdahls-law-serial-bottleneck`, `latency-hiding-hardware-multithreading`).

---

### 7. Tensor Parallelism & Block Matrix Multiplication
**Slug:** `07-tensor-parallelism-and-block-matmul` | **Fundamental Limit:** `waiting_or_movement`

1. **Why It Works (Plain Causal Mechanism)**
   **Tensor Parallelism (TP)** splits a single layer's matrix math across GPUs by pairing a **column-split** first table (`Shard(0)`) with a **row-split** second table (`Shard(1)`). Because the column-split output slices already match the row-split input slices, element-wise steps (like `SiLU`) run locally on each GPU with zero cable traffic, matching single-GPU math to **0.0** error (**2.22e-16** across the full TP MLP). Only one `ReduceScatter + AllGather` (one global sum) is needed per Transformer block. **Sequence Parallelism** (`Shard(1)` on `RMSNorm` and residual adds) cuts norm memory by `TP` count using the exact same byte traffic.

2. **Why It Is a Problem (What Breaks Without It)**
   Without pairing column-split and row-split layers, every matrix multiply inside a block would need a network sync, doubling waiting time. Worse, stretching TP across slow inter-node `InfiniBand` cables (`TP = 16`) instead of intra-node `NVLink` (`TP = 8`) jumps per-layer waiting from **0.0652 ms** to **1.2583 ms**—a **19.29x slowdown** on every single layer.

3. **Why It Is Challenging (Physical / Communication / Memory Trade-Off)**
   TP syncs sit **directly on every layer's critical path** and cannot be hidden behind long compute windows when batches are small. TP also enforces exact integer division (`n_heads % tp == 0` and `intermediate_size % tp == 0`), locking TP size inside a single 8-GPU `NVLink` node.

4. **Deep 5-Whys Chain**
   - **Why 1:** Why does column-split followed by row-split need only one sum per block? Because `X [A1, A2] * [B1; B2] = (X A1) B1 + (X A2) B2`, so the activation function runs inside each independent slice before the final sum.
   - **Why 2:** Why doesn't Sequence Parallelism add extra cable traffic? Because a ring `AllReduce` is already one `ReduceScatter` plus one `AllGather`; Sequence Parallelism just runs `RMSNorm` and residual adds between those two steps.
   - **Why 3:** Why does TP slow down **19.29x** (**0.0652 ms -> 1.2583 ms**) when stretched from 8 GPUs (`NVLink`) to 16 GPUs (`InfiniBand`)? Because inter-node `InfiniBand` has far lower bandwidth and higher latency than intra-node `NVLink`.
   - **Why 4:** Why can't we overlap that **1.2583 ms** wait the way we overlap Data Parallel gradient sums? Because the next layer cannot start its `RMSNorm` or attention until the current block's sum finishes.
   - **Why 5 (Fundamental Limit — `waiting_or_movement`):** Blocking transfers inside every layer force math units to **wait on data movement**. TP is therefore strictly bounded by the fastest local wires (`NVLink`).

5. **Industry Practice & Cross-Course Links**
   - **Primary Source:** `raw-material/torchfeather/minimal_examples/tp_attention.py`, `tp_swiglu.py`, `block_matrix_multiply.py`
   - **How Clusters Use This:** Clusters cap `TP <= 8` inside one `NVLink` node and use `DTensor` (`Shard`, `Replicate`, `Partial`) with Sequence Parallelism.
   - **Cross-Course Links:** `cmu-10714` (`cache-tiled-matrix-multiplication`), `stanford-cs149` (`communication-to-computation-surface-volume`).

---

### 8. Context Parallelism, Ring Attention & LiquidCP
**Slug:** `08-context-parallelism-ring-attention-and-liquidcp` | **Fundamental Limit:** `boundary_constraint`

1. **Why It Works (Plain Causal Mechanism)**
   To train on documents too long for one GPU's memory, **Ring Attention** splits `Q, K, V` along the word sequence across `P` GPUs and passes `K, V` blocks around a ring. **Online softmax rescaling** (`running_max`, `running_sum`, `running_values`) merges each arriving block into exact full-sequence attention (**3.33e-16** error) without ever building the giant `S x S` attention table. **LiquidCP** (`arXiv:2611.04401v1`) splits attention regions into small tasks independent of rigid ring steps, balancing causal triangles and uneven document lengths.

2. **Why It Is a Problem (What Breaks Without It)**
   Alternative **DeepSpeed Ulysses** uses `AllToAll` to switch from sequence-split to head-split, but hits a hard head-count wall: at `P = 16` GPUs with `n_kv = 8` key-value heads, Ulysses is **invalid** (`ulysses_valid_at_p16_nkv8 = false`) without duplicating heads. Meanwhile, naive contiguous **Ring Attention** suffers heavy causal skew: GPU 0 computes only **1** causal block while GPU 3 computes **4** blocks—a **4.0x** imbalance leaving the ring at **62.5%** active use.

3. **Why It Is Challenging (Physical / Communication / Memory Trade-Off)**
   Ring Attention must overlap non-blocking `K, V` transfers with local attention math, which breaks if word chunks per GPU are too small. Zig-zag placement balances fixed-length causal triangles, but packed documents of different lengths still skew rigid ring steps unless **LiquidCP** task scheduling restores **1.0x** balance (**100%** active use).

4. **Deep 5-Whys Chain**
   - **Why 1:** Why can't one GPU train on 1M-word sequences? Because saved attention tables and KV blocks exceed single-GPU memory.
   - **Why 2:** Why can't DeepSpeed Ulysses scale past 8 GPUs on an 8-KV-head model? Because Ulysses splits across heads, hitting a hard **head-count boundary** (`P <= n_kv`).
   - **Why 3:** Why does Ring Attention scale past `n_kv` heads with no math error? Because online softmax rescaling (`exp(running_max - new_max)`) computes exact attention (**3.33e-16** error) while rotating `K, V` blocks in `O(S/P)` memory.
   - **Why 4:** Why does contiguous Ring Attention waste **37.5%** of compute (**62.5%** active) under causal masking? Because early words cannot look at future words, giving GPU 0 (**1** block) **4.0x** less work than GPU 3 (**4** blocks).
   - **Why 5 (Fundamental Limit — `boundary_constraint`):** Both Ulysses's `P <= n_kv` ceiling and Ring Attention's causal triangle are **structural boundary constraints**. LiquidCP decouples region tasks to satisfy both memory and load-balance boundaries (**1.0x** balance, **100%** active use).

5. **Industry Practice & Cross-Course Links**
   - **Primary Source:** `raw-material/frontier-sources/context-parallelism-ring-ulysses-liquidcp.md`, `raw-material/torchfeather/minimal_examples/ring_attention.py`
   - **How Clusters Use This:** Long-context training pairs Ring/Zig-Zag attention or LiquidCP (for packed variable-length documents) with GQA/MLA models where `P > n_kv`.
   - **Cross-Course Links:** `stanford-cs336` (`gpu-arithmetic-intensity-and-flash-attention`), `mit-65940` (`long-context-attention-sinks-and-lserve`).

---

## Wave 3: 5D Mesh Composition, MoE, EP & Training Infrastructure

### 9. Device Meshes & 5D Parallelism Composition
**Slug:** `09-device-meshes-and-5d-parallelism-composition` | **Fundamental Limit:** `boundary_constraint`

1. **Why It Works (Plain Causal Mechanism)**
   `ParallelDims` takes one flat GPU count (`64` GPUs in our test) and shapes it into synchronized grid views: **dataloading**, **loss**, **dense** `(pp, dp_replicate, fsdp, tp)`, and **sparse** `(pp, dp_replicate, efsdp, ep, etp)`. Placing `TP` and `CP` on the innermost axes puts their per-layer transfers onto fast intra-node `NVLink`, while `PP` and `DP_replicate` sit on outer inter-node cables. Sparse MoE layers borrow GPU counts from `dp_shard`, `cp`, and `tp` while keeping `dp_shard * cp * tp == efsdp * ep * etp` exact.

2. **Why It Is a Problem (What Breaks Without It)**
   Without a unified `DeviceMesh` with strict divisibility checks, uneven sequence lengths crash `TP+CP` kernels, mismatched GPU groups cause silent weight drift, and sparse MoE layers cannot share GPUs cleanly with dense `FSDP`/`TP`/`CP` grids. In our **64**-GPU test (`tp=4, cp=2, dp_shard=2, dp_replicate=2, pp=2`), `seq_len` must divide evenly by **16** (`tp * 2 * cp`), and uneven sequences are rejected (`ragged_seq_rejected = true`).

3. **Why It Is Challenging (Physical / Communication / Memory Trade-Off)**
   Every parallelism axis enforces integer divisibility (`world_size = pp * dp_replicate * dp_shard * cp * tp`, `n_heads % tp == 0`, `seq_len % (tp * 2 * cp) == 0`). Also, changing `etp=1` to `etp=4` shifts `efsdp_degree` from **2** to **1** to keep the sparse product equal, and if `efsdp_degree` exceeds local experts, FSDP sharding must switch from `dim 0` to `dim 1`.

4. **Deep 5-Whys Chain**
   - **Why 1:** Why can't we use one flat GPU list and pick split counts independently? Because overlapping axes would put heavy per-layer traffic onto slow cables and break group math.
   - **Why 2:** Why must `TP` and `CP` sit on the innermost grid axes? Because they sync every layer and need fast `NVLink`, while `PP` and `DP_replicate` tolerate slower inter-node cables.
   - **Why 3:** Why must `seq_len` divide evenly by `tp * 2 * cp` (**16** in our test)? Because Sequence Parallelism divides words by `tp` and balanced Context Parallelism splits each GPU's share into **2** halves across `cp` GPUs.
   - **Why 4:** Why does `ParallelDims` build separate dense and sparse grid views? Because MoE layers trade `cp` and `tp` degrees for `ep` and `etp` while keeping `dp_shard * cp * tp == efsdp * ep * etp` exact.
   - **Why 5 (Fundamental Limit — `boundary_constraint`):** Distributed kernels and hardware links obey hard **integer divisibility and hardware-domain boundaries**. Breaking any boundary crashes kernels or pushes heavy traffic onto slow cables.

5. **Industry Practice & Cross-Course Links**
   - **Primary Source:** `raw-material/torchfeather/torchfeather/distributed/parallel_dims.py`, `torchfeather/model/parallelize.py`
   - **How Clusters Use This:** `DeviceMesh` + `ParallelDims` powers `torchtitan` and `torchfeather`, applying splits in strict order: non-MoE TP/SP -> MoE EP/ETP -> activation checkpointing -> FSDP/HSDP.
   - **Cross-Course Links:** `berkeley-ee290` (`multi-dimensional-parallelism-and-communication`), `stanford-cs336` (`sharded-parallelism-and-distributed-scaling`).

---

### 10. Mixture of Experts & Auxiliary-Loss-Free Load Balancing
**Slug:** `10-mixture-of-experts-and-aux-free-load-balancing` | **Fundamental Limit:** `incentive_or_proxy_gap`

1. **Why It Works (Plain Causal Mechanism)**
   **DeepSeek-V3 auxiliary-loss-free balancing** adds an `expert_bias` nudge *only* inside `torch.topk` expert selection (`scores + expert_bias`), while taking final blending weights (`top_scores`) strictly from the **unshifted** router scores (`unshifted_gate_weight_preserved = true`). Before each optimizer step, an update outside the gradient graph adjusts `expert_bias` by `sign(mean_tokens - tokens_per_expert)`. Busy experts get nudged down and idle experts get nudged up, cutting max-to-mean load skew from **4.0x** (**0.0** min words—unused experts) down to **1.688x** (**19.0** min words) with zero interference in word-prediction gradients.

2. **Why It Is a Problem (What Breaks Without It)**
   Without load balancing, routers send 4x more words to popular experts (**4.0x** skew) while starving others (**0.0** words), leaving GPUs waiting on busy experts. Traditional **auxiliary balance losses** fix skew by adding a penalty to the training loss, but that penalty fights word-prediction gradients whenever the best specialist is busy, hurting model accuracy.

3. **Why It Is Challenging (Physical / Communication / Memory Trade-Off)**
   `tokens_per_expert` must be summed across the loss mesh so every GPU sees global counts, and activation checkpointing double-counts words unless divided by 2. Also, the step size (`load_balance_coeff`) must be tuned: too small leaves stragglers, while too large makes `expert_bias` swing back and forth.

4. **Deep 5-Whys Chain**
   - **Why 1:** Why do MoE routers collapse onto a few popular experts? Because early random leads give those experts more training updates, making them score higher and attract even more words.
   - **Why 2:** Why does adding an auxiliary load-balance loss hurt next-word accuracy? Because its gradients push router weights away from the best specialist whenever that specialist is busy.
   - **Why 3:** Why does `expert_bias` balance loads without hurting accuracy? Because `expert_bias` sits outside the gradient graph—only `topk` index choice sees the nudge, while `top_scores` come from unshifted scores.
   - **Why 4:** Why nudge `expert_bias` by `sign(mean - count)` instead of dropping overflow words? Because dropping words throws away information on rare topics, while bias nudges steer future routing smoothly.
   - **Why 5 (Fundamental Limit — `incentive_or_proxy_gap`):** Adding a balance penalty to the loss creates an **incentive/proxy gap** where chasing even load corrupts next-word accuracy. Moving the nudge outside the gradient graph closes that gap.

5. **Industry Practice & Cross-Course Links**
   - **Primary Source:** `raw-material/frontier-sources/moe-deepseek-v3-aux-free-and-ep.md`, `raw-material/torchfeather/torchfeather/model/moe/moe.py`
   - **How Clusters Use This:** DeepSeek-V3 (`arXiv:2412.19437`) made aux-free balancing + always-on `shared_experts` + `torch._grouped_mm` the standard MoE setup.
   - **Cross-Course Links:** `stanford-cs336` (`attention-alternatives-and-moe-routing`), `berkeley-ee290` (`deepseek-v3-mla-moe-fp8`, `sonicmoe-io-tile-roofline`).

---

### 11. Expert Parallelism, All-to-All Dispatch & Expert Tensor Parallelism
**Slug:** `11-expert-parallelism-all-to-all-and-etp` | **Fundamental Limit:** `waiting_or_movement`

1. **Why It Works (Plain Causal Mechanism)**
   When experts live on different `EP` GPUs, each GPU runs a tiny count exchange (`all_to_all_single`) to learn how many words it will send and receive, then ships each word directly to the GPU owning its chosen expert via variable-split `all_to_all_single_autograd` (dropping zero words). A Triton `_permute` kernel packs arriving words into expert blocks padded to multiples of **8** (`TOKEN_GROUP_ALIGN_SIZE_M = 8`) for fast `GroupedExperts` matrix math, then `_unpermute` and a reverse `AllToAll` return answers to their senders. When single experts are too big for one GPU, **ETP** splits each expert across a 2D `(ep, etp)` grid.

2. **Why It Is a Problem (What Breaks Without It)**
   Copying all 256 experts onto every GPU overflows chip memory, while fixed-size `AllToAll` buffers either waste math on empty slots or drop words during spikes. Even with variable-split `AllToAll` and **32** words sent per GPU (`[8, 8, 10, 6]` from GPU 0), routing skew leaves GPUs receiving `[31, 29, 35, 33]` words—forcing all GPUs to wait on GPU 2's **35** words (**9.38%** extra wait above the **32.0** mean). Meanwhile, padding GPU 0's **31** words to multiples of 8 expands its matrix rows to **48** (**54.84%** extra padded rows).

3. **Why It Is Challenging (Physical / Communication / Memory Trade-Off)**
   Variable-split `AllToAll` needs a GPU-to-CPU sync on `output_splits` so the receiver knows buffer sizes, and `AllToAll` slows down across inter-node cables unless overlapped with shared-expert math or two-microbatch pipelining. Also, multiple-of-8 padding trades wasted math steps for fast tensor-core alignment.

4. **Deep 5-Whys Chain**
   - **Why 1:** Why does Expert Parallelism use `AllToAll` instead of `AllReduce`? Because each word only uses 1–8 chosen experts, so shipping words directly to expert owners avoids copying all expert weights.
   - **Why 2:** Why run a count `AllToAll` before the word `AllToAll`? Because variable routing means GPUs do not know in advance how many words will arrive without risking dropped words.
   - **Why 3:** Why does GPU 2 receiving **35** words slow down GPUs that received **29** or **31** words? Because the return `AllToAll` is a sync barrier—every GPU waits for the slowest GPU (**9.38%** extra wait).
   - **Why 4:** Why does GPU 0 pad **31** words up to **48** matrix rows (**54.84%** extra rows)? Because `torch._grouped_mm` kernels require each local expert's row count to be a multiple of **8**.
   - **Why 5 (Fundamental Limit — `waiting_or_movement`):** Distributed MoE speed is governed by **cross-GPU word movement and straggler waiting**. Load skew, `AllToAll` wire speed, and alignment padding set step time directly.

5. **Industry Practice & Cross-Course Links**
   - **Primary Source:** `raw-material/torchfeather/torchfeather/distributed/expert_parallel.py`, `torchfeather/model/moe/kernels.py`
   - **How Clusters Use This:** MoE stacks pair `ReordererSequenceParallel` (skipping duplicate `AllToAll` calls when `etp=1`) with `NVLink`-bounded EP/ETP and async dispatch/combine overlap.
   - **Cross-Course Links:** `mit-65840` (`sharding-and-hot-key-skew`), `stanford-cs149` (`dynamic-work-stealing-load-balance`).

---

### 12. Training Loop, Learning-Rate Schedules & Async Checkpointing
**Slug:** `12-distributed-training-loop-schedules-and-checkpointing` | **Fundamental Limit:** `feedback_or_delay`

1. **Why It Works (Plain Causal Mechanism)**
   Four parts keep multi-week cluster runs exact and crash-safe: (1) **Global Valid Token Normalization** sums non-ignored words across `loss_mesh` (dividing before backward without PP, and after the step with PP, giving **0.0** gradient difference); (2) **Mesh-Grouped AdamW** separates regular FSDP weights from EP expert weights; (3) **Warmup-Stable-Decay (WSD)** ramps learning rate (**0.5** at step 49), holds steady at **1.0** (step 500) so run length stays flexible, and decays smoothly to **0.1** (step 999); and (4) **Async DCP** (`dcp_async_save`) copies sharded checkpoints to a background CPU `gloo` thread while keeping `keep_latest_k >= 2` snapshots, cutting checkpoint stall time from **7.5%** down to **0.13%**.

2. **Why It Is a Problem (What Breaks Without It)**
   Synchronous checkpointing freezes all GPUs while terabytes of weights and optimizer states write to disk (**7.5%** of cluster time lost in our test). Uncoordinated Python garbage collection (`GC`) also causes random GPU pauses that stall group sums. Keeping `keep_latest_k = 1` risks total loss if a node crashes mid-write, and saving only weights without AdamW momentum/variance and dataloader positions causes a loss spike on resume.

3. **Why It Is Challenging (Physical / Communication / Memory Trade-Off)**
   Async DCP must copy sharded state to pinned CPU memory and run a separate CPU `gloo` group so GPUs do not block on disk writes. Meanwhile, WSD requires saving checkpoints before the decay phase so teams can branch multiple decay runs from one stable plateau without restarting training.

4. **Deep 5-Whys Chain**
   - **Why 1:** Why do large training runs lose so much time to saving and garbage collection? Because synchronous disk writes (**7.5%** overhead) and uncoordinated Python pauses halt the entire GPU grid.
   - **Why 2:** Why can't we save less often or save only model weights? Because rare saves lose hours of work on crash, and dropping AdamW state causes loss spikes on resume.
   - **Why 3:** Why does `dcp_async_save` cut stall time from **7.5%** to **0.13%**? Because it copies shards to CPU and flushes to disk on a background `gloo` thread while GPUs start the next step right away.
   - **Why 4:** Why must `keep_latest_k` stay above `1` and token division match across PP/non-PP (**0.0** diff)? Because overwriting the only snapshot during an async write breaks crash recovery, and mismatched loss scaling drifts updates across grid setups.
   - **Why 5 (Fundamental Limit — `feedback_or_delay`):** Disk writes, GC pauses, and crash recovery add **operational delay** between compute steps and durable storage. Background saving and synchronized GC remove the stall while keeping recovery safe.

5. **Industry Practice & Cross-Course Links**
   - **Primary Source:** `raw-material/torchfeather/torchfeather/train.py`, `components/checkpoint.py`, `components/optimizer.py`, `components/lr_scheduler.py`
   - **How Clusters Use This:** Cluster training loops use WSD schedules (for continual training and multi-branch decay), synchronized GC, and async DCP over CPU `gloo` groups.
   - **Cross-Course Links:** `mit-65840` (`mapreduce-fault-tolerant-batch-reexecution`), `berkeley-ee290` (`pretraining-data-scaling-and-matrix-optimizers`).
