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
