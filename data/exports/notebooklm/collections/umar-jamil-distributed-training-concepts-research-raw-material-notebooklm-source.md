# umar-jamil-distributed-training-concepts-research — Collection: raw-material

> Auto-compiled by Signal-Desk Backfill Engine (`2026-12-21`) | Files: 7

## Source: `raw-material/auto-ingested/https-www-youtube-com-watch-v-xogvcbrnwls.txt`

SOURCE_URL: https://www.youtube.com/watch?v=XoGvCBRnwLs

- YouTube Terms Privacy More About Press Copyright Contact us Creators Advertise Developers Policy &amp; Safety How YouTube works Test new features NFL Sunday Ticket

## Source: `raw-material/frontier-sources/context-parallelism-ring-ulysses-liquidcp.md`

# Context Parallelism: Ring Attention, DeepSpeed Ulysses & LiquidCP

- **Primary Sources:**
  - LiquidCP (`arXiv:2611.04401v1`) — https://arxiv.org/html/2611.04401v1
  - Long-Context Attention Benchmark (`arXiv:2510.17896v1`) — https://arxiv.org/html/2510.17896v1
- **Local Source Code Anchors:**
  - `raw-material/torchfeather/minimal_examples/ring_attention.py`
  - `raw-material/torchfeather/minimal_examples/ring_attention_intro.ipynb`
- **Cross-Course Connections:**
  - `stanford-cs336-lm-from-scratch-concepts-research`: `gpu-arithmetic-intensity-and-flash-attention`
  - `mit-65940-efficient-ai-concepts-research`: `long-context-attention-sinks-and-lserve`
  - `stanford-cs149-parallel-computing-concepts-research`: `communication-to-computation-surface-volume`

## Verified Technical Findings
1. **Ring Attention (KV Exchange):** Shards the sequence across $P$ GPUs along the token dimension; each GPU keeps its local $Q$ shard and rotates $K,V$ blocks around a ring, overlapping FlashAttention block compute with point-to-point send/recv and combining partial softmax stats via online log-sum-exp rescaling.
2. **Ulysses vs. Ring Tradeoff:** DeepSpeed Ulysses all-to-alls $Q,K,V$ from sequence-sharded to head-sharded (requiring $P \le n_{kv}$ heads), whereas Ring Attention scales past $n_{kv}$ heads at the cost of $P-1$ ring hops.
3. **LiquidCP SOTA (`arXiv:2611.04401v1`):** Decouples fine-grained attention region tasks from ring/DCP collectives (`MegaRing` for prefill/training, `MegaDCP` with critical-wave KV splitting for decode), avoiding load imbalance from causal masking and variable-length batches.

## Source: `raw-material/frontier-sources/mla-weight-absorption-and-laga-sp.md`

# Multi-Head Latent Attention (MLA), Weight Absorption & Training Memory Trap (Laga)

- **Primary Sources:**
  - DeepSeek-V2 (`arXiv:2405.04434`) — https://arxiv.org/html/2405.04434v5
  - Hardware-Centric Analysis of MLA (`arXiv:2506.02523`) — https://arxiv.org/html/2506.02523v1
  - Laga: Latent All-Gather Attention (`arXiv:2607.17644v1`) — https://arxiv.org/html/2607.17644v1
- **Local Source Code Anchors:**
  - `raw-material/torchfeather/minimal_examples/block_matrix_multiply.py`
  - `raw-material/torchfeather/torchfeather/model/`
- **Cross-Course Connections:**
  - `berkeley-ee290-scalable-ai-concepts-research`: `deepseek-v3-mla-moe-fp8`, `moe-latent-kv-and-sparse-long-context`
  - `stanford-cs336-lm-from-scratch-concepts-research`: `gpu-arithmetic-intensity-and-flash-attention`, `inference-kv-cache-and-speculative-decoding`
  - `mit-65940-efficient-ai-concepts-research`: `llm-outlier-quantization-and-kv-paging`

## Verified Technical Findings
1. **Low-Rank KV Joint Compression (MLA):** Compresses keys and values into a shared low-rank latent vector $c_t^{KV}$ ($d_{kv} \approx 512$ vs $n_h \cdot d_{\text{head}} \approx 16384$ for equivalent GQA), paired with **Decoupled RoPE** so rotary position embeddings do not block algebraic weight absorption.
2. **Inference Weight Absorption (~32x KV Cache Win):** During autoregressive decode, $W_{UK}$ is absorbed into $W_Q$ and $W_{UV}$ into $W_O$, so only the compact latent $c_t^{KV}$ (and decoupled $k_t^R$) is cached.
3. **Training Memory Trap (`arXiv:2607.17644v1`):** Porting absorbed MLA directly to *training* inflates peak activation memory by **20–34%** (9.2 GB at DeepSeek-V3 $n_h=128$, $\text{seq}=16384$, $\text{SP}=8$, up to 19.2 GB under fused kernels) because intermediates live in $n_h \cdot d_{kv}$ per token.
4. **Laga SOTA Training Path:** All-gathers the compact latent $c_t^{KV}$ (cutting collective communication **1.98x** vs explicit Ulysses-on-MLA) and reconstructs per-head K/V locally, matching explicit memory within $\le 0.5\%$.

## Source: `raw-material/frontier-sources/moe-deepseek-v3-aux-free-and-ep.md`

# Mixture of Experts (MoE), Auxiliary-Loss-Free Balancing & Expert Parallelism

- **Primary Sources:**
  - DeepSeek-V3 Technical Report (`arXiv:2412.19437`) — referenced in https://www.alphaxiv.org/abs/2606.10493
  - DeepSeek-V2 (`arXiv:2405.04434`) — https://arxiv.org/html/2405.04434v5
- **Local Source Code Anchors:**
  - `raw-material/torchfeather/torchfeather/model/`
  - `raw-material/torchfeather/torchfeather/distributed/`
- **Cross-Course Connections:**
  - `berkeley-ee290-scalable-ai-concepts-research`: `deepseek-v3-mla-moe-fp8`, `sonicmoe-io-tile-roofline`
  - `stanford-cs336-lm-from-scratch-concepts-research`: `attention-alternatives-and-moe-routing`
  - `mit-65840-distributed-systems-concepts-research`: `sharding-and-hot-key-skew`

## Verified Technical Findings
1. **Fine-Grained + Shared Experts (DeepSeekMoE):** Splitting FFN into many small routed experts plus always-active shared experts improves specialization while keeping active FLOPs per token constant.
2. **Auxiliary-Loss-Free Load Balancing (DeepSeek-V3):** Traditional auxiliary balance losses distort routing gradients away from language-modeling loss. DeepSeek-V3 adds a dynamic per-expert bias term $b_i$ used *only* in top-$K$ routing selection (not in gating weights), updated based on expert load without polluting gradient descent.
3. **Expert Parallelism (EP) & Expert Tensor Parallelism (ETP):** Shards experts across GPUs; requires an **All-to-All** token dispatch before expert FFN and an **All-to-All** combine afterward. Hot experts create straggler tail latency unless balanced across ranks.

## Source: `raw-material/frontier-sources/zero-bubble-and-controllable-memory-pp.md`

# Pipeline Parallelism: GPipe, 1F1B & Zero Bubble (B/W Split)

- **Primary Sources:**
  - Zero Bubble Pipeline Parallelism (`arXiv:2401.10241`) — https://arxiv.org/pdf/2401.10241
  - Pipeline Parallelism with Controllable Memory (`arXiv:2405.15362`) — https://arxiv.org/html/2405.15362v4
- **Local Source Code Anchors:**
  - `raw-material/torchfeather/minimal_examples/pp_gpipe.py`
  - `raw-material/torchfeather/torchfeather/distributed/`
- **Cross-Course Connections:**
  - `berkeley-ee290-scalable-ai-concepts-research`: `multi-dimensional-parallelism-and-communication`
  - `stanford-cs336-lm-from-scratch-concepts-research`: `sharded-parallelism-and-distributed-scaling`
  - `stanford-cs149-parallel-computing-concepts-research`: `amdahls-law-serial-bottleneck`, `latency-hiding-hardware-multithreading`

## Verified Technical Findings
1. **GPipe vs. 1F1B:** GPipe runs all $M$ forward microbatches before backward, storing $O(M)$ activations. 1F1B interleaves 1 forward and 1 backward per steady-state step, capping activation memory at $O(P)$ (pipeline depth) while keeping the same bubble ratio $(P-1)/(M+P-1)$.
2. **Zero Bubble (ZB-1P / ZB-2P / ZB-V):** Splits each backward pass into **B** (activation gradient $\nabla_x L$, needed immediately by the previous stage) and **W** (weight gradient $\nabla_W L$, only needed before the optimizer step). Scheduling **W** inside idle pipeline gaps drives synchronous pipeline bubbles near zero.
3. **Controllable Memory (`arXiv:2405.15362`):** V-schedule (`V-Half`, `V-Min`, `V-ZB`) assigns two stages per device in a symmetric V-shape to cut peak activation memory below 1F1B while maintaining near-zero bubbles.

## Source: `raw-material/torchfeather/README.md`

# TorchFeather

TorchFeather is a distributed training framework derived from [TorchTitan](https://github.com/pytorch/torchtitan).

## Setup

Install the dependencies:

```bash
uv sync --all-extras
```

Download the tokenizer from [DeepSeek-MoE 16B Base](https://huggingface.co/deepseek-ai/deepseek-moe-16b-base):

```bash
uv run python scripts/download_hf_assets.py \
  --repo_id deepseek-ai/deepseek-moe-16b-base \
  --assets tokenizer
```

This stores it at `assets/hf/deepseek-moe-16b-base`, the path used by the default configurations.

## Run

Set the cluster-specific paths and partition in `trainer.slurm`, then launch a training job:

```bash
./launch.sh multinode fsdp
```

## Source: `raw-material/torchfeather/minimal_examples/README.md`

# Running the examples

Run `torchrun --standalone --nproc-per-node=2 ./minimal_examples/tp_swiglu.py`

## Ring attention

Run `uv run torchrun --standalone --nproc-per-node=4 ./minimal_examples/ring_attention.py`.

## GPipe pipeline parallelism

Run `uv run torchrun --standalone --nproc-per-node=8 ./minimal_examples/pp_gpipe.py`.

## Block matrix multiplication

Run `uv run python ./minimal_examples/block_matrix_multiply.py`.

If you encounter some IPV6 error due to c10d, use this:

```bash
torchrun \
    --nnodes=1 \
    --nproc-per-node=2 \
    --rdzv-backend=static \
    --master-addr=127.0.0.1 \
    --master-port=29500 \
    ./minimal_examples/tp_swiglu.py
```
