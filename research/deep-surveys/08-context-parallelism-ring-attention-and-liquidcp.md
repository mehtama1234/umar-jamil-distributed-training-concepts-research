# Deep Survey 08: Splitting Long Texts Across Chips

**Why does splitting a long document in order across four chips leave the first chip doing 4x less work than the last chip—and why do head-splitting swaps hit a hard ceiling at 8 chips?**

When a model reads or trains on very long texts (`128,000` to `1,000,000` word-pieces), saved intermediate results and past-word notes for a single document exceed one chip's memory (`boundary_constraint`). Splitting the document along its word length across $P$ chips keeps each chip's memory small, yet every word must still compare itself against all earlier words—even words sitting on other chips.

Passing earlier-word blocks around a logical ring of chips while rescaling running attention totals lets each chip compute exact attention without ever building the giant full-sequence table (`3.33e-16` error). However, two structural walls appear immediately:
1. **Causal masking skew:** Language models forbid any word from looking at *future* words. Under a straight contiguous split across 4 chips, Chip 0 (early words) computes only **1** active block while Chip 3 (late words) computes all **4** blocks—a **`4.0x` work imbalance** that leaves the cluster at **`62.5%`** active utilization while fast chips wait at ring barriers.
2. **Head-count ceiling:** Swapping from word-split to head-split in one exchange cannot split `8` key-value heads across `16` chips without duplicating heads (`P <= n_kv`).

Breaking attention into fine-grained region tasks restores **`1.0x`** balance (**`100%`** active utilization) even on packed documents of uneven lengths.

## How Context Parallelism (CP), Ring Attention, DeepSpeed Ulysses, and LiquidCP Work

In `raw-material/torchfeather/minimal_examples/ring_attention.py` and `raw-material/frontier-sources/context-parallelism-ring-ulysses-liquidcp.md`:
1. **Ring Rotation and Online Softmax (`ring_attention.py`, lines 38–121):**
   - Splits `SEQUENCE_LENGTH = 8` (`BATCH_SIZE = 1`, `NUM_HEADS = 2`, `HEAD_DIM = 4`) across `EXPECTED_WORLD_SIZE = 4` graphics chips (**GPUs**, `2` tokens per GPU).
   - `rotate_tensors` (`lines 38–53`) uses `dist.batch_isend_irecv` to pass `(k, v)` around the ring.
   - `ring_attention` (`lines 67–121`) tracks `running_max`, `running_sum`, and `running_values`, rescaling old sums by `exp(running_max - new_max)` whenever a new block has a higher maximum score, and skips future blocks (`owner > rank`, `lines 89–112`).
2. **Head-Split Ceiling vs. Task-Scheduled Attention (`context-parallelism-ring-ulysses-liquidcp.md`):**
   - **DeepSpeed Ulysses** uses `AllToAll` to switch from sequence-split to head-split, but hits a hard `P <= n_kv` boundary (invalid at `P = 16, n_kv = 8` without duplicating heads).
   - **LiquidCP** (`arXiv:2611.04401v1`) decouples attention into fine-grained region tasks (`MegaRing` for prefill/training, `MegaDCP` for critical-wave decode), achieving `1.0x` balance (`100%` utilization) even on variable-length packed documents (benchmark `arXiv:2510.17896v1`).

## Why Contiguous Ring Shards Stall Early Ranks While LiquidCP Balances Packed Sequences

| Lens | Verified Finding |
| :--- | :--- |
| **Academia** | Online softmax rescaling makes chunked attention mathematically identical to full-matrix attention ($3.33 \times 10^{-16}$ error in our lab), while causal masking turns a contiguous $P$-GPU split into a $1 : 2 : \dots : P$ triangular workload skew. |
| **Industrial Research Labs** | Striped / zig-zag token placement balances causal triangles for fixed-length batches, while **LiquidCP** (`arXiv:2611.04401v1`) decouples region tasks (`MegaRing` / `MegaDCP`) to balance variable-length packed documents. |
| **Industry Production** | Grouped-Query Attention limits Ulysses to $P \le n_{kv}$ (often $\le 8$), forcing $>128\text{K}$ training runs to combine Ulysses inside a server with Ring or LiquidCP across servers. |
| **Gap Diagnosis** | Textbook Ring Attention assumes every ring hop overlaps equal compute with equal transfer. Under contiguous causal shards, Rank 0 finishes in $1$ unit of work while Rank $P-1$ does $P$ units, stalling early ranks at barriers. |

## Disproof Test: Contiguous Causal Ring Must Underuse 37.5% of Slots and Ulysses Must Fail at P=16, n_kv=8

Run 4-GPU causal Ring Attention on contiguous shards (`[1, 2, 3, 4]` active blocks per rank) versus balanced task placement (`LiquidCP` / zig-zag), and test Ulysses at $P = 16$ with $n_{kv} = 8$. If contiguous Ring Attention achieves $> 62.5\%$ active block utilization, or if Ulysses runs at $P = 16 > n_{kv} = 8$ without duplicating KV heads, the boundary explanation is falsified.

## Verified Local Sources for Long-Text Splitting
- **Slug:** `08-context-parallelism-ring-attention-and-liquidcp` | **Fundamental Limit:** `boundary_constraint`
- `raw-material/frontier-sources/context-parallelism-ring-ulysses-liquidcp.md`
- `raw-material/torchfeather/minimal_examples/ring_attention.py`
- **Cross-Course Links:** `stanford-cs336-lm-from-scratch-concepts-research` (`gpu-arithmetic-intensity-and-flash-attention`), `mit-65940-efficient-ai-concepts-research` (`long-context-attention-sinks-and-lserve`), `stanford-cs149-parallel-computing-concepts-research` (`communication-to-computation-surface-volume`)
