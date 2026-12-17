# Building a Distributed Training Framework from First Principles (Umar Jamil / TorchFeather)

First-principles **Signal-Desk OS** research repository covering Umar Jamil's 20-hour course ([YouTube `XoGvCBRnwLs`](https://www.youtube.com/watch?v=XoGvCBRnwLs)) and companion PyTorch codebase ([`hkproj/torchfeather`](https://github.com/hkproj/torchfeather)), enriched with SOTA papers (**DeepSeek-V2/V3**, **Laga**, **Zero Bubble PP**, **LiquidCP**) and cross-linked to companion courses across the Signal-Desk constellation.

- **GitHub Repository:** https://github.com/mehtama1234/umar-jamil-distributed-training-concepts-research
- **NotebookLM Google Drive Folder:** https://drive.google.com/drive/folders/1fzFZSJhFz-h1J4_0EHeHaxXmof0kxmMW
- **Primary Sources Ingested:** Full `hkproj/torchfeather` codebase (`raw-material/torchfeather/`) + 4 SOTA frontier briefs (`raw-material/frontier-sources/index.json`)
- **Active Learning Workbench:** `site/learn.html`
- **NotebookLM Kit:** 36 files in `data/exports/notebooklm/` (12 clean writeups, 12 NotebookLM sources, 12 podcast prompts)

---

## 12 Thematic Pillars, Cross-Course Links & Verification Status

| # | Theme | Fundamental Limit | Connected Courses & Lessons | MML Gate | Zero-GPU Lab |
|---|---|---|---|---|---|
| 01 | Transformer FLOPs & Arithmetic Intensity | `waiting_or_movement` | `stanford-cs336` (`gpu-arithmetic-intensity-and-flash-attention`), `berkeley-ee290` (`roofline-io-and-kernel-tiling`), `mit-65940` (`roofline-io-aware-gpu-execution`) | Validated | `labs/lab01_transformer_flops_and_arithmetic_intensity.py` (PASS) |
| 02 | RoPE & YaRN Long-Context Scaling | `boundary_constraint` | `stanford-cs336` (`smol-architecture-rope-nope-and-stability`) | Validated | `labs/lab02_rope_and_yarn_long_context_scaling.py` (PASS) |
| 03 | Multi-Head Latent Attention (MLA) & Weight Absorption | `waiting_or_movement` | `berkeley-ee290` (`deepseek-v3-mla-moe-fp8`, `moe-latent-kv-and-sparse-long-context`), `stanford-cs336` (`inference-kv-cache-and-speculative-decoding`), `mit-65940` (`llm-outlier-quantization-and-kv-paging`) | Validated | `labs/lab03_multi_head_latent_attention_and_weight_absorption.py` (PASS) |
| 04 | Distributed Autograd & Collectives | `information` | `cmu-10714` (`reverse-mode-autodiff-cost`), `stanford-cs149` (`communication-to-computation-surface-volume`) | Validated | `labs/lab04_distributed_autograd_and_collectives.py` (PASS) |
| 05 | Data Parallelism, FSDP & HSDP Sharding | `waiting_or_movement` | `mit-65940` (`distributed-training-and-zero-fsdp`), `stanford-cs336` (`sharded-parallelism-and-distributed-scaling`), `cmu-10714` (`activation-checkpointing-tradeoff`) | Validated | `labs/lab05_data_parallelism_fsdp_and_hsdp_sharding.py` (PASS) |
| 06 | Pipeline Parallelism: GPipe, 1F1B & Zero Bubble | `feedback_or_delay` | `berkeley-ee290` (`multi-dimensional-parallelism-and-communication`), `stanford-cs336` (`sharded-parallelism-and-distributed-scaling`), `stanford-cs149` (`amdahls-law-serial-bottleneck`, `latency-hiding-hardware-multithreading`) | Validated | `labs/lab06_pipeline_parallelism_gpipe_1f1b_zero_bubble.py` (PASS) |
| 07 | Tensor Parallelism & Block MatMul | `waiting_or_movement` | `cmu-10714` (`cache-tiled-matrix-multiplication`), `stanford-cs149` (`communication-to-computation-surface-volume`) | Validated | `labs/lab07_tensor_parallelism_and_block_matmul.py` (PASS) |
| 08 | Context Parallelism, Ring Attention & LiquidCP | `boundary_constraint` | `stanford-cs336` (`gpu-arithmetic-intensity-and-flash-attention`), `mit-65940` (`long-context-attention-sinks-and-lserve`) | Validated | `labs/lab08_context_parallelism_ring_attention_and_liquidcp.py` (PASS) |
| 09 | Device Meshes & 5D Parallelism Composition | `boundary_constraint` | `berkeley-ee290` (`multi-dimensional-parallelism-and-communication`), `stanford-cs336` (`sharded-parallelism-and-distributed-scaling`) | Validated | `labs/lab09_device_meshes_and_5d_parallelism_composition.py` (PASS) |
| 10 | Mixture of Experts & Aux-Free Load Balancing | `incentive_or_proxy_gap` | `stanford-cs336` (`attention-alternatives-and-moe-routing`), `berkeley-ee290` (`deepseek-v3-mla-moe-fp8`, `sonicmoe-io-tile-roofline`) | Validated | `labs/lab10_mixture_of_experts_and_aux_free_load_balancing.py` (PASS) |
| 11 | Expert Parallelism, All-to-All & ETP | `waiting_or_movement` | `mit-65840` (`sharding-and-hot-key-skew`), `stanford-cs149` (`dynamic-work-stealing-load-balance`) | Validated | `labs/lab11_expert_parallelism_all_to_all_and_etp.py` (PASS) |
| 12 | Training Loop, WSD Schedules & Async DCP | `feedback_or_delay` | `mit-65840` (`mapreduce-fault-tolerant-batch-reexecution`), `berkeley-ee290` (`pretraining-data-scaling-and-matrix-optimizers`) | Validated | `labs/lab12_distributed_training_loop_schedules_and_checkpointing.py` (PASS) |

## Local Verification
```bash
for f in mml/*.json; do python3 ../frontier-signal-atlas/engine/why_ladder.py validate "$f"; done
python3 labs/run_all_labs.py
```
