# Multi-Head Latent Attention (MLA), Decoupled RoPE & Weight Absorption

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** note, folder, merge, read, save

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** Why does a memory-saving trick that speeds up text generation actually waste memory if you copy it straight into training?

When generating text one word at a time, you must read a huge folder of past notes from slow memory on every step. Merging two lookup tables lets you store one tiny summary note per word instead of a full folder per head. That cuts slow memory reads when generating text. During training, however, you must save the full expanded notes for the backward pass, so merging the tables early inflates saved memory instead. You switch to explicit expansion during training and merge only for generation.

## 5-Rung Why-Ladder (Fundamental Limit: `waiting_or_movement`)
1. **What changed:** Separated MLA into explicit up-projection (forward) for training, weight absorption (absorb_mla_weights + forward_absorbed) for decode, and latent AllGather (Laga) for sequence-parallel training.
2. **Why it helps:** Absorbing W_UK into W_Q and W_UV into W_O shrinks cached KV vectors from n_heads * (d_k + d_v) down to a single shared latent (kv_lora_rank + qk_rope_head_dim), cutting HBM cache reads ~32x during decode while Laga avoids saving n_heads * kv_lora_rank activations during training.
3. **Why that matters:** Autoregressive decode is limited by moving cached KV bytes from HBM, while distributed training is limited by both interconnect movement and activation memory.
4. **Simple picture:** A model generating one word at a time saves memory bandwidth by storing one compact summary per past word, whereas during training it keeps the small summary shared across GPUs and expands only inside each step so backward memory stays small.
5. **What would disprove it:** Measure peak activation memory during backward pass of forward_absorbed vs explicit forward at DeepSeek-V3 dimensions (n_heads=128, kv_lora_rank=512); if forward_absorbed uses less activation memory than explicit forward, the training memory trap is falsified.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** During one-word-at-a-time generation, storing a single 576-number summary per word instead of 32,768 expanded numbers cuts slow memory reads by 56.89x; during training, however, storing the expanded form for backward math would quadruple saved activation memory.
- **Where the analogy breaks:** In MLA, weight absorption is an exact linear-algebra reassociation (Q @ W_UK) @ c_KV rather than data decompression, and it requires decoupled RoPE so position rotations do not sit between W_Q and W_UK.
- **Boundary / counterexample:** Weight absorption cannot be applied to the decoupled RoPE slice (qk_rope_head_dim) because position-dependent rotations sit between Q and K, and absorbed attention hurts training memory whenever kv_lora_rank > d_head.
- **Transfer puzzle:** A restaurant kitchen pre-mixes 512-ingredient sauces into 128-gram jars for delivery drivers, but for dishwashers it tries to store 512-gram bowls on every prep station. *Why does the delivery driver go faster while the prep kitchen runs out of counter space?*
  - *Strong answer:* Explains that delivery (decode) only moves the compact 512-wide shared item, whereas the prep kitchen (training) multiplies that 512 width across every station (head) and must hold it until cleanup (backward).
  - *Common misconception:* Assumes any trick that shrinks inference KV cache automatically shrinks training activation memory.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **Multi-Head Latent Attention (MLA)** (compressing keys and values into one shared low-rank note per token), **Weight Absorption** (merging up-projection matrices into W_Q and W_O so decode reads only the compact latent), **Laga (Latent All-Gather Attention)** (communicating the compact latent across ranks and expanding locally to avoid the 20-34% training memory spike)
- **Source:** `raw-material/frontier-sources/mla-weight-absorption-and-laga-sp.md` (SHA-256: `2e267a912e6717c7…`)
- **What proof does not establish:** Local torchfeather code implements explicit and absorbed MLA on a single rank; the 20-34% (9.2 GB) training memory spike and 1.98x communication reduction are reported in Laga (arXiv:2607.17644v1) and verified analytically via tensor shapes.
