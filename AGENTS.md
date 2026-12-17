# Agent Working Standard: Plain-Language & First-Principles Research (MML)

All research notes, concept packets, and study briefs in this repository MUST follow the **Plain-Language & First-Principles Standard** (Research-Signals provenance + 5-Rung Why-Ladder + Mental-Model-Lab 3-Layer contract).

## 1. Evidence Pinning First
- Never rewrite, summarize, or claim results without pinning the exact `source` path or URL, its SHA-256 hash (`source_sha256`), and honest `inspection_scope` (`complete_source_read` or `selected_sections_read`).
- Never invent numbers, titles, or claims not supported by the inspected source.
- Keep `review_status: "draft_awaiting_meaning_review"` and `claims_allowed: false` on every draft packet until a human completes Meaning Review (`Accept / Revise / Reject`).

## 2. The 5-Rung Why-Ladder (Down to the 6 Fundamental Limits)
Every packet must bottom out in one of: `information`, `waiting_or_movement`, `feedback_or_delay`, `sample_support`, `boundary_constraint`, or `incentive_or_proxy_gap`.
- `why_it_helps` MUST NOT use circular result-words (*more robust, more efficient, works better, better performance, higher accuracy, more scalable*).
- `disproof_test` MUST name an observable condition or test that would falsify the explanation.

## 3. MML 3-Layer Plain Language (Everyday Words First)
- **Layer 1:** Everyday puzzle + 4–6 declared `everyday_words` + plain answer (avg <= 26 words/sentence, zero technical jargon or marketing clichés).
- **Layer 2:** Familiar analogy + explicit `what_analogy_does_not_preserve` + unfamiliar transfer puzzle with `strong / partial / misconception` rubric.
- **Layer 3:** Formal `precise_terms` anchored to plain meanings + `evidence` boundaries.

---

## Signal-Desk OS — Thin Reusable Fleet Loop

This repository is wired to the canonical Signal-Desk Engine (`mehtama1234/frontier-signal-atlas/.github/workflows/reusable-signal-desk.yml@main`) via `signal-desk.json` and `.github/workflows/signal-desk.yml`.

To process the next bounded wave (4 topics) from `data/exports/BACKFILL-QUEUE.md`:
1. Write evidence-pinned `research/deep-surveys/<slug>.md` citing only verified local files.
2. Scaffold, fill, validate (`exit 0`, `draft_awaiting_meaning_review`, `claims_allowed: false`), and render `mml/<slug>.json` + `mml/<slug>.md`.
3. Add deterministic Zero-GPU lab `labs/labNN_<slug>.py` (`simulate() -> dict`) and run `python3 labs/run_all_labs.py`.
4. Run `build_repo_pack.py --target .` and `sync_drive_subfolder.py --target .` (from `frontier-signal-atlas/engine/` or the global `signal-desk-ops` skill) to sync native Google Docs into `Signal-Desk-NotebookLM/<repo>/`.
