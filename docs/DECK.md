---

<!-- Slide 1 -->

Core Thesis · Slide 01

# Single GPUs Overflow Memory and Stall on Wires—*64-Chip Splitting Fixes Both*

A language model is giant tables of learned numbers that turn input words into next-word guesses. Training means making a guess, measuring the error, and nudging every number slightly to shrink that error—across 12 core mechanisms in Umar Jamil's `torchfeather`.

### Why 1 Chip Runs Out of Memory & Time
- **Memory Limit:** Training stores weights, nudges, and nudge history (~16 bytes per weight). Even a 7-billion-weight model needs **112.0 GB**—more than an 80 GB chip holds (Lab 05).
- **Wire-Speed Limit:** Writing one word at a time does **0.999 math steps per byte** moved from chip memory vs. H100's **295.22** balance point, so math units wait on wires (Lab 01).
- **Slow Cross-Box Cables:** Crossing cables between server boxes slows layer-width syncs by **19.29x** vs. inside-box wires (Lab 07).
- 1Single-chip limits: 112.0 GB state overflows 80 GB memory, and 1-word generation sits 295x below the math balance point.
- 25-axis splitting keeps frequent syncs inside fast 8-chip boxes and light syncs on cross-box cables.

---

<!-- Slide 2 -->

Hardware Realities & Limits · Slide 02

## Five Hardware Realities and Six Limits Govern Every Cluster Split

Five plain-word building blocks plus the six physical, information, or incentive limits every lab solves.

### Five Physical Constraints That Force Every Split
- **1. A Chip (GPU):** A graphics chip with thousands of small math units that multiply and add number tables together.
- **2. Fast vs. Big Slow Memory:** Tiny fast on-chip workspace (`SRAM`, tens of MB) vs. large slower main chip memory (`HBM`, `80 GB` at `3.35 TB/s`).
- **3. Inside-Box vs. Cross-Box Cables:** 8 chips per box share fast intra-box wires (`NVLink`, `900 GB/s`); cross-box cables (`InfiniBand`, `50 GB/s`) are `18x` slower.
- **4. Splitting Work:** When 80 GB or single-chip speed runs out, we split rows, weight tables, layer stages, or documents across 64 chips (8×8).
- **5. Trading Messages:** Chips swap numbers over wires—summing all chips, keeping one summed slice each, sharing slices, or direct-swapping words.

**Labs 01, 03, 05, 07, 11:** Math units wait for bytes from chip memory (0.999 steps/B), slow cross-box cables (19.29x), or straggler chips.

**Labs 02, 08, 09:** Hard limits: 4K turn-angle boundary, earlier-words-only skew (4.0x), and 5-axis chip grid divisibility rules.

**Labs 06, 12:** Staged layer groups wait for backward error signals (27.27% idle) or chips wait for disk saves (7.5%).

**Lab 04:** Chips hold partial weight nudges; skipping cross-stage sums shifts Stage 0 nudge cap from 0.500 to 0.8333.

**Lab 10:** Balance penalties in training error fight next-word accuracy; out-of-graph bias nudges balance loads cleanly.

**Scope:** Training data coverage belongs to data prep; this codebase runs a given batch across chips.

---

<!-- Slide 3 -->

Mechanism 01 · Memory Wires · Slide 03

## One-Word Decode Stalls on Memory Wires (0.999 Steps/Byte) While Batching Hits 1213.89

Why a fast chip sits mostly idle writing one word at a time (0.999 math steps per byte, or `FLOP/B`), yet stays busy during batched training.

### Exact Cause
- Each layer must copy weights from large, slower chip memory (`HBM`) into fast on-chip workspace (`SRAM`) before multiplying. Total math steps per word (4K input) = **12.40B** (9.0B table multiplies + 3.40B attention).
- At **M=1**, each copied weight is used once (0.999 math steps per byte), so `HBM` wire speed (3.35 TB/s) sets the pace.
- At **M=4096**, weight reuse hits 1213.89 math steps per byte (`FLOP/B`)—4.1x past the balance point—so math speed sets the limit.

### Disproof Test

Double batch size `M` during one-word decode with fixed weights: if step time stays flat instead of barely rising, the step was math-bound rather than wire-bound.
- 1 **Left of Balance (0.999 steps/B):** M=1 decode leaves math units idle waiting on main chip memory (`HBM`) reads.
- 2 **Balance Point (295.22 steps/B):** Reuse mark where H100 switches from wire-bound to math-bound.
- 3 **Right of Balance (1213.89 steps/B):** M=4096 training keeps math units busy; compressed lists (`MLA`) cut decode memory traffic 56.89x.

---

<!-- Slide 4 -->

Mechanism 02 · Position Angles · Slide 04

## Selective Angle Slowing Stretches 4K Inputs to 16K Without Blurring Nearby Words

Turning number pairs by an angle (in radians, rad) marks word order (RoPE). Selective slowing (YaRN) stretches 4K inputs to 16K+ without blurring nearby words.

### Why Uniform Scaling Breaks
- **Angle Limit Failure:** Unscaled 16K slow pairs reach **2.1848 rad** — 4x past the 4K trained limit (**0.5462 rad**), breaking word-matching scores.
- **Selective Blend (YaRN):** Between pair indices `10` and `23`, YaRN blends fast pairs (1.0x) to slow pairs (0.025x), keeping 16K slow angle at **0.0546 rad**.
- **Exact Math:** Relative-position turn error stays at **2.26e-13**, and score-focus multiplier **1.3689** keeps attention focus sharp.
- 1Fast pairs (idx < 10) stay at **1.0x** to keep 1-word local spacing sharp.
- 2Straight-line blend (idx 10–23) shifts speeds smoothly with no angle jumps.
- 3Slow pairs slow to **0.025x**, pulling 16K angle (0.0546 rad) inside the 4K limit (0.5462 rad).

---

<!-- Slide 5 -->

Mechanism 03 · Compressed Memory · Slide 05

## Compressed Past Lists Cut Decode 56.89x—and Break Training Without Summary Sharing

Compressing saved past-word notes (the **KV cache**) cuts decode memory 56.89x — yet widens training memory 4.0x per head if merged directly.

### Decode Mode: Weight Merging Wins

Standard attention saves full Key (label) and Value (answer) lists (the `KV cache`): **32,768** numbers per word (128 heads × 128 width × 2). Compressing those lists—called **Multi-Head Latent Attention (MLA)**—shrinks each word into a 512-wide summary + 64-wide position slice = **576 numbers/word** (**56.89x** smaller).
- Multiplication order lets us merge the key-expansion table into query weights and the value-expansion table into output weights.
- Math error vs. unmerged run: **3.33e-16**.

### Training Mode: The 4.0x Width Trap & Laga Fix

Training must save intermediate attention inputs for the backward error-nudging pass. Merged MLA forces each head to save width `512` instead of `128` — a **4.0x** jump (+20–34% / 9.2 GB peak memory).
- **Laga (arXiv:2607.17644v1):** Share the small 512-number summary across chips (**1.98x** less cable traffic), then expand `K, V` locally in `128` width.

### Decode vs. Training Difference

**Why They Differ:** Weight merging only helps decode (where reading saved keys from memory is the slow step). Training clusters must run unmerged projections or Laga to keep saved backward inputs narrow (`128` width).

---

<!-- Slide 6 -->

Mechanism 04 · Backward Sums · Slide 06

## Skipping Stage Sums Skews Nudge Scaling (0.8333 vs. 0.500); Split-and-Sum Matches 1-Chip Math

How many chips rebuild exact single-chip weight nudges — and how one missed sum breaks nudge-size scaling.

### Exact Math Match
- The backward pass saves forward inputs to compute each weight nudge (input multiplied by output-error).
- Splitting a full group sum (**sum-and-share**, called `AllReduce`) into **sum-and-split** (`ReduceScatter`) followed by **gather-pieces** (`AllGather`) moves **150.0 MB/chip** across 4 chips and matches single-chip nudges to **8.88e-16** max error, while letting weight-sharded optimizers skip the gather step.

### The Silent Stage Clipping Bug
- Global total nudge size (gradient norm) = **5.0** → true global clip scale = **0.500** (capping oversized nudges).
- Skipping the staged-layer chip group sum leaves Stage 0 at **0.8333** and Stage 1 at **0.625** (**0.3333** mismatch), causing stages to drift apart.
- 1Cross-stage chip group sum gives the exact **0.500** clip scale across all chips.
- 2Without it, Stage 0 scales nudges by **0.3333** too much relative to the global size.

---

<!-- Slide 7 -->

Mechanism 05 · Box-First Splitting · Slide 07

## Box-First Weight Splitting (HSDP) Cuts Cable Wait 7.20x Over 64-Way Splitting

Why splitting weights across all 64 chips (FSDP) waits on slow cross-box cables, and how 8×8 box-first splitting (HSDP) cuts wait time 7.2x.

### Mechanism & Staged-Layer Rule
- **Box-First Wire Match (HSDP):** Splits weights, nudges, and optimizer history across 8 fast inside-box `NVLink` chips (14.0 GB/chip < 80 GB), and syncs nudges once per step across 8 boxes (`DDP` would take 112.0 GB; 64-way `FSDP` waits on `InfiniBand`).
- **Staged Reshard Rule:** Keeping weights assembled until the backward pass when staged layers are active cuts per-step gather volume from **56.0 GB** to **14.0 GB**.
- 1Pure 64-way split-and-borrow (FSDP) sends per-layer weight swaps over slow cross-box InfiniBand cables (**840.0 ms**).
- 28×8 box-first splitting (HSDP) keeps swaps inside 8-chip boxes, cutting wait time to **116.67 ms** (**7.2x** faster).

---

<!-- Slide 8 -->

Mechanism 06 · Staged Layers · Slide 08

## Splitting Backward Error Signals from Weight Nudges Drops Idle Time to 4.0%

Splitting backward into urgent input error signals (B) and local weight nudges (W) cuts idle time from 27.27% to 4.0%.

### Why Split-Backward Works (P=4, M=8)
- **Wait-First (GPipe) & Alternating (1F1B):** `GPipe` runs all 8 forward slices first (8 saved). `1F1B` alternates 1 forward + 1 backward slice to free saved inputs early (8 → **4**), but still waits on neighbor error signals (27.27% idle).
- **Split-Backward (Zero Bubble):** Local weight nudges (`W`) have no dependency on other stages, so `W` fills startup/finish gaps (**25 slots, 4.0% idle**).
- **V-Schedule (ZBV):** Folds 2 stages per chip in a symmetric V, capping saved inputs at **4**.
- 1 **Wait-First / Alternating Gaps:** Stages sit idle (27.27%) waiting for backward signals to return.
- 2 **B/W Split + ZBV:** Urgent `B` unblocks neighbors right away while local `W` fills gaps (4.0% idle, 4 saved).

---

<!-- Slide 9 -->

Mechanism 07 · Layer-Width Splitting · Slide 09

## Layer-Width Splitting Stalls 19.29x Across Boxes—Keep It Inside Fast 8-Chip Boxes

Column-split + row-split pairing (Tensor Parallelism, `TP`) halves syncs per block, but per-layer syncs make crossing cross-box cables 19.29x slower.

### Mechanism
- **Column → Row Pairing:** Split first table by columns (activation curve runs locally) and second table by rows, tracked by a split-table wrapper (`DTensor`), needing just **one sum-and-split + one gather-pieces** per block.
- **What Breaks Across Boxes (19.29x):** Every layer blocks on this sync. Moving from 8-chip inside-box `NVLink` (900 GB/s) to 16-chip cross-box `InfiniBand` (50 GB/s) multiplies wait time by **19.29x**.
- 1Inside-box TP=8 finishes per-layer sync in **0.0652 ms** over NVLink.
- 2Crossing cross-box InfiniBand (TP=16) jumps wait to **1.2583 ms/layer** (**19.29x** slower).

---

<!-- Slide 10 -->

Mechanism 08 · Long-Document Splitting · Slide 10

## Dynamic Task Splitting Removes 4.0x Causal Skew on Long Documents

Earlier words cannot look at future words (causal masking), creating a 4.0x work skew across chips; task scheduling restores 100% active use.

### Mechanism & Tradeoff
- **Ring Attention:** Passes `K, V` word chunks around a ring using step-by-step scoring (online softmax rescaling, `err < 1e-12`).
- **Causal Skew:** Contiguous splitting gives chips `[1, 2, 3, 4]` causal blocks — chip 0 finishes 4x early and sits idle (**62.5%** active use).
- **LiquidCP (arXiv:2611.04401v1):** Schedules small attention tasks to reach **1.0x** balance while scaling past DeepSpeed-Ulysses (which uses a direct-swap `AllToAll` to split by head, so 16 chips cannot split 8 heads).
- 1Contiguous causal blocks `[1, 2, 3, 4]` leave chips 0–2 waiting on chip 3 (62.5% active).
- 2LiquidCP splits work evenly (**1.0x** skew, **100%** active) with no head-count limit.

---

<!-- Slide 11 -->

Mechanism 09 · 5-Axis GPU Grid · Slide 11

## 5-Axis GPU Grids Enforce Product Alignment and Word-Count Divisibility

Shaping 64 chips into dense and sparse coordinate grid views while enforcing strict integer divisibility rules.

### Exact Grid Rules
- **Product Rule:** **data-shard × document-split × width-split = expert-shard × expert-split × expert-width** keeps dense and sparse specialist layers aligned on the same 64 chips.
- **Divisibility Rule:** Uneven word counts crash split kernels, so inputs must divide by `tp × 2 × cp` (16 here) and attention heads by `tp`.
- **Wire Rule:** Frequent syncs (`TP`, `CP`, `FSDP`) stay inside 8-chip box `NVLink`; rare syncs (`PP`, `DP_replicate`) cross cross-box `InfiniBand`.
- 1 **Inside-Box NVLink:** Frequent `TP`, `CP`, and `FSDP/EP` syncs stay on 900 GB/s inside-box wires.
- 2 **Cross-Box InfiniBand:** Infrequent staged handoffs and `DP_replicate` syncs cross inter-box cables without stalling layers.

---

<!-- Slide 12 -->

Mechanism 10 · Specialist Routing · Slide 12

## Out-of-Graph Bias Nudges Cut Specialist Skew 4.0x → 1.688x Without Penalty Loss

Picking top specialist tables per word (Mixture of Experts, `MoE`). Moving load nudges outside error-nudging math cuts skew from 4.0x to 1.688x.

### Fixing the Proxy-Goal Gap
- **The Proxy Problem:** Adding a balance penalty to the training error forces router nudges to trade off next-word accuracy for even load.
- **DeepSeek-V3 Fix:** Add a per-specialist offset only when picking top-k specialist choices, take blending weights from **unshifted** router scores, and nudge that offset outside the error-nudging math based on whether each specialist is above or below average load.
- 1Without bias nudges, popular specialist tables hit **4.0x** mean load while idle tables get **0 words**.
- 2Out-of-graph bias nudges drop skew to **1.688x** (min 19 words) with zero error-nudge interference.

---

<!-- Slide 13 -->

Mechanism 11 · Specialist Shipping · Slide 13

## Specialist Shipping Pays +9.38% Straggler Wait and +54.84% Multiple-of-8 Padding

Why balanced 32-word sends still cause 9.38% straggler waits and 54.84% extra padded matrix rows.

### Two Hidden Shipping Costs
- **Straggler Wait:** Chip 0 sends `[8, 8, 10, 6]` words via direct-swap (`AllToAll`) to chips 0–3; chips receive `[31, 29, 35, 33]`. All chips wait for chip 2 (35 words) before the return exchange.
- **Align-8 Padding:** Fast matrix hardware requires multiples of 8 rows per expert, padding chip 0's 31 real words to **48 rows (+54.84%)**.
- 1 **Direct-Swap (AllToAll):** Words travel directly to specialist owners; chip 2 becomes the **35-word (+9.38%)** straggler.
- 2 **Align-8 Matrix Padding:** Hardware alignment pads 31 real words into **48 rows (+54.84%)**.

---

<!-- Slide 14 -->

Mechanism 12 · Training Loop & Saves · Slide 14

## Background Disk Saves Cut Checkpoint Stall 7.5% → 0.13% While Matching 1-Stage Math

Keeping 64+ chips busy over multi-week runs with flexible step-size schedules, exact error scaling, and background disk saves.

### Cluster Loop Details
- **Warmup-Stable-Decay (WSD):** Avoids locking total steps upfront; holds `1.0` step size so runs can branch into decay (`0.1`) at any point.
- **Exact Stage Scaling:** Post-step division by global real words (excluding blank padding) matches 1-stage pre-backward division (**0.0** difference).
- **Background Distributed Checkpointing (Async DCP):** Sync saves stall chips for 7.5% of run time; copying shards to CPU memory and writing on a background thread cuts stall **57.7x** (to **0.13%**), with `keep_latest_k ≥ 2` for crash safety.
- 1Synchronous disk saves freeze all 64+ chips for **7.5%** of cluster time.
- 2Async DCP runs disk writes in the background, cutting stall time to **0.13%**.

---

<!-- Slide 15 -->

Measured Proof Across Cluster Mechanisms · Slide 15

## Twelve Verified Fixes Across Memory, Wires, Staged Layers, and Specialists

Each bottleneck paired with its architectural fix and measured system impact.

| # | Topic / Limit | Before (Limit) | After (Fix & Lab Metric) |
| --- | --- | --- | --- |
| 01 | Math vs Wires (`waiting`) | M=1 decode 0.999 steps/B (< 295.22 balance) | M=4096 batching hits 1213.89 steps/B (math-bound) |
| 02 | Word Dials (RoPE / YaRN) | Unscaled 16K slow angle 2.1848 rad | YaRN 0.025x slow pair → 0.0546 rad (err 2.26e-13) |
| 03 | Past Lists (MLA + Laga) | 32,768 KV/word; merged train 4.0x width | 576 KV/word (56.89x); Laga cuts traffic 1.98x |
| 04 | Backward Sums (`info`) | Missing stage sum → Stage 0 clip 0.8333 | Sum-and-split + gather (8.88e-16); exact 0.500 clip |
| 05 | Data Split (FSDP / HSDP) | Full-copy 112 GB crash; 64-split 840.0 ms wait | 8×8 box-first 14.0 GB & 116.67 ms (7.2x faster) |
| 06 | Staged Layers (`feedback`) | Wait-first / alternating 27.27% idle | Split-backward V: 4 saved & 4.0% idle (25 slots) |
| 07 | Width Split (TP) | TP=16 cross-box: 1.2583 ms/layer (19.29x) | TP=8 inside-box: 0.0652 ms/layer, 0.0 matmul err |
| 08 | Doc Split (CP) | Contiguous causal [1,2,3,4]: 4.0x skew | LiquidCP: 1.0x balance, 100% active (err 3.33e-16) |
| 09 | 5-Axis Grid (DeviceMesh) | Uneven seq / mismatched sparse-dense | Exact dense-to-sparse chip product match; seq_len % 16 == 0 |
| 10 | Specialists (Aux-Free MoE) | No-bias 4.0x skew & 0-word unused experts | Out-of-graph bias → 1.688x skew, min 19 words |
| 11 | Shipping (EP AllToAll) | 35-word straggler (+9.38%), 54.84% pad rows | EP+ETP grid bounds skew & multiple-of-8 padding |
| 12 | Loop & Async Saves (DCP) | Sync disk saves stall cluster 7.5% | WSD + Async DCP cuts stall to 0.13% (0.0 grad diff) |

---

<!-- Slide 16 -->

Cross-Course Foundations · Slide 16

## Six University Courses That Ground These Cluster Mechanisms

How Umar Jamil's distributed training codebase connects to six university courses.

### `stanford-cs336` (LM from Scratch)

Math-per-byte ratios, word-order angle stability, sharded training, saved-note decode, and specialist routing.

### `cmu-10714` (DL Systems)

Backward-pass saved memory, selective recomputation tradeoffs, and cache-tiled matrix math.

### `stanford-cs149` (Parallel Computing)

Cable-to-compute ratios, serial stage delays, latency hiding, and dynamic work balance.

### `berkeley-ee290`

DeepSeek-V3 compressed attention/experts, 5-axis chip splits, and matrix optimizers.

### `mit-65940`

Wire-aware chip execution, weight splitting, and long-input attention sinks.

### `mit-65840` (Distributed Systems)

Hot-key sharding skew (like specialist stragglers) and crash-safe batch replay.

### Explore the Full Interactive Suite

Every slide links back to local source files, step-by-step causal chains, and reproducible benchmarks.

---

<!-- Slide 17 -->

2027–2030 Outlook · Slide 17

## Memory-Wire Limits, Box-Bound Cables, and Split Serving Shape 2027–2030

What breaks next as models and chip clusters scale, written without chip-architecture jargon.

### 1. Reply Writing Hits Memory-Wire Walls (0.999 Steps/Byte)

Batch training reuses each weight table to reach **1,213.89 math steps/byte**. Writing replies one word at a time (**decode**) uses each copied weight once (**0.999 steps/byte**). As chip math speeds outpace memory-wire speeds and long chats grow saved past-word notes, chips spend most of their time waiting on memory wires—driving **56.89x** note compression and fewer-bit weights.

### 2. Slow Cross-Box Cables Force Dense Syncs Inside Boxes

Wires inside an 8-chip server box move **900 GB/s** per chip, while cables between boxes move **50 GB/s** (**18x** slower, causing a **19.29x** layer-width slowdown). Across tens of thousands of chips, slow cross-box cables cap tight coordination—forcing dense syncs to stay inside each box while cross-box links handle larger, overlapped transfers.

### 3. Split Prompt/Reply Pools and Background Saves Cut Stalls

Prompt reading is math-bound (**394.82 steps/byte**), while reply writing is wire-bound (**0.999**). Serving splits these jobs onto separate chip pools and ships compressed notes between them. Training moves disk saves (**7.5% → 0.13%** stall) and error sums off the main compute path.

### 4. Routers and Hardware Co-Design Against Straggler Skew

Specialist models cut math per word, but uneven word routing creates straggler chips (**+9.38%** wait) and multiple-of-8 hardware padding adds **+54.84%** extra rows. Future routers balance chip load outside the error graph (**4.0x → 1.688x** skew) while chips add smaller tiles and direct word shipping.

---

<!-- Slide 18 -->

Market Map · Proxy Traps & Moat Erosion · Slide 18

## Five Commercial Product Wedges—and Where Proxy Traps Erode Thin Wrappers

Five product wedges built on physical limits, paired with where proxy traps and moat erosion sit.

### 1. Inference-Cost Compression (56.89x Smaller Notes)

**Opportunity:** Serving engines shrinking saved past-word notes (**56.89x**), merging decode tables, and packing weights into fewer bits.

**Trap & Moat:** Short-prompt speed hides long-document errors; open-source engines erode thin wrappers.

### 2. Disaggregated Schedulers (Box-Bound Syncs)

**Opportunity:** Schedulers separating prompt-reading and reply-writing pools and keeping tight splits inside fast server boxes.

**Trap & Moat:** Chasing 100% math busy time can hurt user reply latency; clouds bundle basic placement tools.

### 3. Compiler & Kernel Automation (Adaptive Tiles)

**Opportunity:** Automated code generators fusing memory reads into fast on-chip workspace (`SRAM`) for variable shapes.

**Trap & Moat:** Fixed-shape kernels break on sparse routing; chip vendors ship free standard kernel libraries.

### 4. Fault-Tolerance & Async Saves (0.13% Stall)

**Opportunity:** Background CPU snapshots (**7.5% → 0.13%** stall), bad-chip isolation, and exact replay (**0.0** diff) after resets.

**Trap & Moat:** Snapshot write speed alone misses silent math errors and slow multi-terabyte cluster reloads.

### 5. Sparse Routing & Balance Tooling (1.688x Skew)

**Opportunity:** Out-of-graph load balancers and padding-aware dispatchers cutting straggler waits (**+9.38%**) and multiple-of-8 padding waste (**+54.84%**) without distorting training error.

**Trap & Moat:** Forcing flat `1.0x` counts via training penalties hurts accuracy; native routing hardware absorbs simple dispatchers.
