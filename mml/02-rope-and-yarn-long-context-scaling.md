# RoPE & YaRN Long-Context Extension

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** clock, spin, stretch, edge, nearby

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** How can a model read a book four times longer than it trained on without losing track of nearby words or getting lost on distant ones?

Position tracking works like a set of clock hands that spin at different speeds for each word step. Fast hands track nearby words, while slow hands track where you are in the whole book. If you pass the page edge the model trained on, slow hands enter angles they never saw. You must stretch only the slow hands to stay inside the trained edge while leaving fast hands alone. That changes if you stretch every hand equally, which blurs nearby word order.

## 5-Rung Why-Ladder (Fundamental Limit: `boundary_constraint`)
1. **What changed:** Added NTK-by-parts frequency-band partitioning (find_correction_range + linear_ramp_factor) and softmax temperature scaling (mscale) in precompute_freqs_cis and Attention.__init__.
2. **Why it helps:** Dividing slow frequencies by rope_factor keeps their total phase rotation inside the pretrained range, while leaving fast frequencies unscaled preserves fine-grained local token spacing.
3. **Why that matters:** A model pretrained up to original_seq_len has never seen phase angles beyond that boundary on low-frequency dimensions, causing attention scores to collapse past the limit.
4. **Simple picture:** Position tracking uses fast-turning pairs for nearby word order and slow-turning pairs for whole-document distance; stretching only the slow pairs keeps 16K-word turns inside the 4K-word range without blurring adjacent words.
5. **What would disprove it:** Compare needle-in-a-haystack retrieval and local copy accuracy at 4x original_seq_len between uniform linear scaling and YaRN; if uniform scaling matches YaRN on local syntax without extra training, selective band stretching is unnecessary.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** When a model trained on 4,096-word texts is given 16,384 words, slowing only the long-range position angles by 4x keeps them inside the trained turn range while leaving short-range word-spacing angles untouched.
- **Where the analogy breaks:** This simplified view omits the smooth ramp across 32 frequency pairs and the attention temperature multiplier (mscale) needed to keep dot-product sharpness steady.
- **Boundary / counterexample:** Extending context without any brief fine-tuning or exceeding extreme rope_factor values still degrades retrieval because intermediate frequency bands and attention entropy shift slightly.
- **Transfer puzzle:** A surveyor has a fine-toothed ruler for millimeters and a long tape for kilometers, and must map a 4x larger city without printing new tools. *If the surveyor shrinks both tools by 4x instead of only re-labeling the kilometer tape, what breaks first and why?*
  - *Strong answer:* Predicts fine millimeter measurements blur because the fine-toothed ruler was needlessly compressed, whereas re-labeling only the kilometer tape keeps local precision intact while staying within the long-range boundary.
  - *Common misconception:* Believes all position signals behave identically and can be scaled by the same constant without losing local resolution.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **Rotary Position Embedding (RoPE)** (complex-plane 2D clock rotations whose angle difference encodes relative token distance), **YaRN (NTK-by-parts)** (splitting fast and slow clock hands with a smooth ramp so only slow hands stretch), **mscale** (attention softmax temperature multiplier that restores score sharpness at longer lengths)
- **Source:** `raw-material/torchfeather/torchfeather/model/rope.py` (SHA-256: `b75bf5846278a244…`)
- **What proof does not establish:** rope.py implements the exact YaRN frequency ramp and complex exponential precomputation, but does not itself run perplexity benchmarks across extended sequence lengths.
