# Unified Themes, SOTA Frontier Scan & Cross-Course Survey: Building a Distributed Training Framework from First Principles

Synthesizes **Umar Jamil's 20-hour first-principles distributed training framework** (`https://youtu.be/XoGvCBRnwLs`, `hkproj/torchfeather`) across 12 thematic pillars, triangulated across **Academia**, **Industrial Research Labs**, and **Industry Production**, and explicitly connected to companion courses and lessons in the Signal-Desk constellation.

---

## Wave 1 (Themes 1–4): Transformer Foundations, MLA & Distributed Autograd

### 1. Model Architecture, Parameters & Arithmetic Intensity (`01-transformer-flops-and-arithmetic-intensity`)
- **Primary Source:** `raw-material/torchfeather/torchfeather/model/model.py`, `model_args.py`
- **Cross-Course Connections:** `stanford-cs336`: `gpu-arithmetic-intensity-and-flash-attention`; `berkeley-ee290`: `roofline-io-and-kernel-tiling`; `mit-65940`: `roofline-io-aware-gpu-execution`
- **Academia / Lab / Industry:** Chinchilla FLOP scaling ($6ND$) vs hardware roofline ridge point; prefill is compute-bound while autoregressive KV-cache decode is HBM-bandwidth-bound.
- **Fundamental Limit:** `waiting_or_movement`

### 2. RoPE & YaRN Long-Context Extension (`02-rope-and-yarn-long-context-scaling`)
- **Primary Source:** `raw-material/torchfeather/torchfeather/model/rope.py`
- **Cross-Course Connections:** `stanford-cs336`: `smol-architecture-rope-nope-and-stability`
- **Academia / Lab / Industry:** Complex-plane 2D rotations encode relative distance; YaRN partitions frequency bands (NTK-by-parts) + temperature attention scaling to extrapolate context windows without full pretraining.
- **Fundamental Limit:** `boundary_constraint`

### 3. Multi-Head Latent Attention (MLA), Decoupled RoPE & Weight Absorption (`03-multi-head-latent-attention-and-weight-absorption`)
- **Primary Source:** `raw-material/frontier-sources/mla-weight-absorption-and-laga-sp.md`, `raw-material/torchfeather/minimal_examples/block_matrix_multiply.py`, `torchfeather/model/attention.py`
- **Cross-Course Connections:** `berkeley-ee290`: `deepseek-v3-mla-moe-fp8`, `moe-latent-kv-and-sparse-long-context`; `stanford-cs336`: `inference-kv-cache-and-speculative-decoding`
- **SOTA Gap Diagnosis:** Weight absorption cuts inference KV cache ~32x, *but* porting absorbed MLA to **training** inflates peak activation memory by **20–34%** (9.2 GB at DeepSeek-V3 scale); SOTA **Laga** (`arXiv:2607.17644v1`) all-gathers the latent and projects locally to cut communication 1.98x without the memory trap.
- **Fundamental Limit:** `waiting_or_movement`

### 4. Distributed Autograd, Process Groups & Collectives (`04-distributed-autograd-and-collectives`)
- **Primary Source:** `raw-material/torchfeather/torchfeather/distributed/utils.py`, `raw-material/torchfeather/torchfeather/distributed/parallel_dims.py`
- **Cross-Course Connections:** `cmu-10714`: `reverse-mode-autodiff-cost`; `stanford-cs149`: `communication-to-computation-surface-volume`
- **Academia / Lab / Industry:** Reverse-mode autodiff saves forward activations for backward $\nabla_W L = X^T \nabla_Y L$ and $\nabla_X L = \nabla_Y L W^T$; distributed collectives (`AllReduce = ReduceScatter + AllGather`, `AllToAll`) map collective traffic to NVLink vs InfiniBand topologies.
- **Fundamental Limit:** `information`

---

## Wave 2 (Themes 5–8): 4D Parallelism (DP/FSDP, PP, TP, CP)

### 5. Data Parallelism, FSDP & HSDP Sharding (`05-data-parallelism-fsdp-and-hsdp-sharding`)
- **Primary Source:** `raw-material/torchfeather/torchfeather/distributed/model_parallel.py`, `activation_checkpoint.py`
- **Cross-Course Connections:** `mit-65940`: `distributed-training-and-zero-fsdp`; `stanford-cs336`: `sharded-parallelism-and-distributed-scaling`; `cmu-10714`: `activation-checkpointing-tradeoff`
- **Academia / Lab / Industry:** DDP replicates parameters/optimizer states ($16\Psi$ bytes in mixed precision); FSDP (ZeRO-3) shards weights, grads, and optimizer states across ranks via `AllGather` before forward/backward and `ReduceScatter` after; HSDP restricts FSDP within fast intra-node NVLink and replicates via DP across nodes.
- **Fundamental Limit:** `waiting_or_movement`

### 6. Pipeline Parallelism: GPipe, 1F1B & Zero Bubble (`06-pipeline-parallelism-gpipe-1f1b-zero-bubble`)
- **Primary Source:** `raw-material/frontier-sources/zero-bubble-and-controllable-memory-pp.md`, `raw-material/torchfeather/minimal_examples/pp_gpipe.py`, `torchfeather/distributed/pipeline_parallel.py`
- **Cross-Course Connections:** `berkeley-ee290`: `multi-dimensional-parallelism-and-communication`; `stanford-cs149`: `amdahls-law-serial-bottleneck`, `latency-hiding-hardware-multithreading`
- **SOTA Gap Diagnosis:** GPipe buffers $O(M)$ activations; 1F1B caps memory at $O(P)$ with identical bubble $(P-1)/(M+P-1)$; Zero Bubble (`arXiv:2401.10241`) splits backward into **B** ($\nabla_x L$) and **W** ($\nabla_W L$) to fill idle pipeline bubbles, while V-schedules (`arXiv:2405.15362`) make memory configurable.
- **Fundamental Limit:** `feedback_or_delay`

### 7. Tensor Parallelism & Block Matrix Multiplication (`07-tensor-parallelism-and-block-matmul`)
- **Primary Source:** `raw-material/torchfeather/minimal_examples/tp_attention.py`, `tp_swiglu.py`, `block_matrix_multiply.py`
- **Cross-Course Connections:** `cmu-10714`: `cache-tiled-matrix-multiplication`; `stanford-cs149`: `communication-to-computation-surface-volume`
- **Academia / Lab / Industry:** Column-parallel first linear + Row-parallel second linear in MLP/Attention requires only one `AllReduce` per block (plus sequence parallelism on LayerNorm/Dropout), bounded by intra-node NVLink bandwidth.
- **Fundamental Limit:** `waiting_or_movement`

### 8. Context Parallelism, Ring Attention & LiquidCP (`08-context-parallelism-ring-attention-and-liquidcp`)
- **Primary Source:** `raw-material/frontier-sources/context-parallelism-ring-ulysses-liquidcp.md`, `raw-material/torchfeather/minimal_examples/ring_attention.py`
- **Cross-Course Connections:** `stanford-cs336`: `gpu-arithmetic-intensity-and-flash-attention`; `mit-65940`: `long-context-attention-sinks-and-lserve`
- **SOTA Gap Diagnosis:** Ring Attention rotates $K,V$ blocks around a ring using online softmax rescaling; causal masking causes triangular load imbalance across ranks unless using zig-zag/striped placement or SOTA **LiquidCP** (`arXiv:2611.04401v1`) task decoupling.
- **Fundamental Limit:** `boundary_constraint`

---

## Wave 3 (Themes 9–12): 5D Mesh Composition, MoE, EP & Training Infrastructure

### 9. Device Meshes & Multi-Dimensional Parallelism Composition (`09-device-meshes-and-5d-parallelism-composition`)
- **Primary Source:** `raw-material/torchfeather/torchfeather/distributed/parallel_dims.py`, `torchfeather/model/parallelize.py`
- **Cross-Course Connections:** `berkeley-ee290`: `multi-dimensional-parallelism-and-communication`; `stanford-cs336`: `sharded-parallelism-and-distributed-scaling`
- **Academia / Lab / Industry:** Orthogonal `DeviceMesh` axes `(PP, DP_replicate, DP_shard/CP, TP)` map high-bandwidth collectives (`TP`, `CP`, `FSDP`) onto fast NVLink domains and low-frequency collectives (`PP` P2P, `DP` gradient sync) onto inter-node InfiniBand/RoCE.
- **Fundamental Limit:** `boundary_constraint`

### 10. Mixture of Experts & Auxiliary-Loss-Free Load Balancing (`10-mixture-of-experts-and-aux-free-load-balancing`)
- **Primary Source:** `raw-material/frontier-sources/moe-deepseek-v3-aux-free-and-ep.md`, `raw-material/torchfeather/torchfeather/model/moe/moe.py`
- **Cross-Course Connections:** `stanford-cs336`: `attention-alternatives-and-moe-routing`; `berkeley-ee290`: `deepseek-v3-mla-moe-fp8`, `sonicmoe-io-tile-roofline`
- **SOTA Gap Diagnosis:** Auxiliary balance losses fight language-modeling gradients; DeepSeek-V3 auxiliary-loss-free balancing shifts routing bias $b_i$ outside the gradient graph so tokens balance without degrading perplexity.
- **Fundamental Limit:** `incentive_or_proxy_gap`

### 11. Expert Parallelism, All-to-All Dispatch & Expert Tensor Parallelism (`11-expert-parallelism-all-to-all-and-etp`)
- **Primary Source:** `raw-material/torchfeather/torchfeather/distributed/expert_parallel.py`, `torchfeather/model/moe/kernels.py`
- **Cross-Course Connections:** `mit-65840`: `sharding-and-hot-key-skew`; `stanford-cs149`: `dynamic-work-stealing-load-balance`
- **Academia / Lab / Industry:** Expert Parallelism shards experts across ranks and uses `AllToAll` token dispatch/combine; combining with Expert Tensor Parallelism (ETP) over sparse/dense sub-meshes avoids capacity drops and hot-expert stragglers.
- **Fundamental Limit:** `waiting_or_movement`

### 12. Distributed Training Loop, Optimizers, LR Schedules & Checkpointing (`12-distributed-training-loop-schedules-and-checkpointing`)
- **Primary Source:** `raw-material/torchfeather/torchfeather/train.py`, `components/checkpoint.py`, `components/optimizer.py`, `components/lr_scheduler.py`
- **Cross-Course Connections:** `mit-65840`: `mapreduce-fault-tolerant-batch-reexecution`; `berkeley-ee290`: `pretraining-data-scaling-and-matrix-optimizers`
- **Academia / Lab / Industry:** Distributed AdamW + WSD (warmup-stable-decay) schedules, deterministic dataloader resumption, and async sharded `dcp` checkpointing prevent losing cluster-hours on node failures.
- **Fundamental Limit:** `feedback_or_delay`
