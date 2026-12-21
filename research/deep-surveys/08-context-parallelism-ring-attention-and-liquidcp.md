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
- **Causal Skip (`lines 89–112`):** At ring step `step`, the incoming $(K, V)$ block belongs to `owner = (rank - step) % world_size`. If `owner > rank`, the rank runs `causal_skip`; if `owner == rank`, it applies `apply_local_causal_mask`.

From `raw-material/frontier-sources/context-parallelism-ring-ulysses-liquidcp.md`:
- Documents the $P \le n_{kv}$ ceiling of DeepSpeed Ulysses, the `MegaRing` (prefill/training) and `MegaDCP` (critical-wave decode) task decoupling in **LiquidCP** (`arXiv:2611.04401v1`), and the Long-Context Attention Benchmark (`arXiv:2510.17896v1`).

---

## 3. Three-Lens Reality Check & Gap Diagnosis

| Lens | Verified Finding |
| :--- | :--- |
| **Academia** | Online softmax rescaling makes chunked attention mathematically identical to full-matrix attention ($3.33 \times 10^{-16}$ error in our lab), while causal masking turns a contiguous $P$-GPU split into a $1 : 2 : \dots : P$ triangular workload skew. |
| **Industrial Research Labs** | Striped / zig-zag token placement balances causal triangles for fixed-length batches, while **LiquidCP** (`arXiv:2611.04401v1`) decouples region tasks (`MegaRing` / `MegaDCP`) to balance variable-length packed documents. |
| **Industry Production** | Grouped-Query Attention limits Ulysses to $P \le n_{kv}$ (often $\le 8$), forcing $>128\text{K}$ training runs to combine Ulysses inside a server with Ring or LiquidCP across servers. |
| **Gap Diagnosis** | Textbook Ring Attention assumes every ring hop overlaps equal compute with equal transfer. Under contiguous causal shards, Rank 0 finishes in $1$ unit of work while Rank $P-1$ does $P$ units, stalling early ranks at barriers. |

---

## 4. Falsifiable Disproof Test

Run 4-GPU causal Ring Attention on contiguous shards (`[1, 2, 3, 4]` active blocks per rank) versus balanced task placement (`LiquidCP` / zig-zag), and test Ulysses at $P = 16$ with $n_{kv} = 8$. If contiguous Ring Attention achieves $> 62.5\%$ active block utilization, or if Ulysses runs at $P = 16 > n_{kv} = 8$ without duplicating KV heads, the boundary explanation is falsified.
