# Later regeneration mini-spec — M-F1b
> **Status:** design-only · ACCEPT WITH EDITS (2026-11-09) · not Step 4a · not implementation-ready ·
> **RM record:** `/workspace/phd/kb/briefs/2026-11-09-mf1b-later-regen-minispec-rm.md` ·
> **Milestone:** M-F1b `committed-timings-record` ·
> **Cites:** `DETAILED_PLANNING_COMMITTED_TIMINGS_RECORD.md` §11.5, `PHASE31_SURFACE_ENUMERATION.md` §3.1 and its addendum, `SURFACE_CLASSIFICATION_POINTER.md`, `PARTITION_BUDGET_OPTIONS.md` ·
> **Also:** `/workspace/phd/kb/briefs/2026-11-09-mf1b-partition-budget-rm.md` and `/workspace/phd/kb/briefs/2026-11-09-mf1b-surface-enum-rm.md` ·
> This file does not authorize regeneration, implementation, Step 4a, `task-1/`, a new branch, a push, or a pull request. No timings were run.

## Authority

`ROADMAP.md` M-F1b and the 2026-10-04 roadmap review state the product outcome. The 9 November steering applies that outcome and adds methodology.
The 9 November steering wins over the 8 November landscape notes where a planning choice is needed.
This note packages decisions already recorded. It does not make new ones. Tech Lead consults Research Manager before engineering leaves planning.

## Runner and identifiers

Later current rows use `benchmarks/density_matrix/performance_evidence/phase31_counted_matrix_validation.py` on the existing 26 Phase-3.1 identifiers in `PHASE31_SURFACE_ENUMERATION.md` §3.1 (`build_phase31_performance_inventory_cases`). Do not expand or shrink that list (ALIGN C2). `phase31_hybrid_pilot_validation.py` covers `phase31_pair_repeat_q8_periodic_seed20260318`, one of those 26, and is not an extra case. `validation_pipeline.py` is not the runner. It remains the cited home of the older 34-name package. Do not regenerate the 34.

## Budget family

Option B, as recorded in `PARTITION_BUDGET_OPTIONS.md`: measure the same 26 identifiers at each already-recorded budget `span_budget_q2`, `span_budget_q3`, and `span_budget_q4` (`max_partition_qubits` 2, 3, and 4). Each counted current row records the budget used for that row as an explicit input. The record as a whole is the family, not one selected policy. This is not a case-list expansion and not a new matrix.

Do not silently follow `_selected_partition_qubits()` or `build_selected_candidate()` as the counted policy. Do not adopt `span_budget_q4` or `selected_candidate` as the counted policy. The claim-selection bundle stays historical. Do not invent a new candidate family. Do not re-run the claim-selection tournament on each repeat and treat the changing winner as the distribution.

Option A is not selected. No numeric budget is pinned, including no reuse of the M-F1a C.0 pin.

## Sampling and provenance

Sampling extends the existing Phase-3.1 median-of-three procedure: one untimed warm-up, a distribution over repeats with spread, and absolute times beside any ratio. Carry M-F5a provenance hygiene. Do not use the M-F5a QA-007 protocol of 50 warm-up and 1000 counted calls. Timing repeats stay that median-of-three extension and are separate from the budget family.

Every counted current row names the `INITIAL_REQUIREMENTS.md` REQ-002 fields: revision, host, CPU, compiler and flags, dependencies, threading and affinity, warm-up, sampling protocol, workload, route label, partition-budget policy, and claim boundary. Keep raw data for every counted current row. The aligned plan already says that raw data stays with that row's existing artifact path and that a new raw-data repository is not created. State each baseline's fusion setting on counted current rows (REQ-006).

## Exactness

A timing row is claim-bearing only if it meets QA-001 / ADR-F1A-002 against the sequential oracle, as written in the aligned plan: Frobenius norm, max-abs entry, and absolute trace deviation at most `1e-10`, and `lambda_min` at least `-1e-12`, with every state entry and residual finite. Where an Aer comparison is used, the M-F5a external-reference wording stands and is not loosened: at most 1.2e-16 versus the sequential reference on width-4 data, and at most 5e-16 versus Qiskit Aer. If Aer is used again, pin released 0.18.2 and state fusion options (`fusion_max_qubit=2`, `fusion_threshold=7` by default on `density_matrix`; Aer skips fusion when `num_qubits <= threshold`). Do not add Aer or another engine as a new speed baseline.

## History and what is measured

Current regenerable count today is 0. The 26 become current only after a later, authorized regeneration on HEAD `35ba31dad57f80aecd93fb9067a2b9f575f92b62` under this packaged protocol. Do not copy historical numbers into the current table.

Keep separate: the frozen 26-case matrix (historical speedup-only record; no Table 2 retcon); the Phase-3 fused baseline as a named route column; the Phase-3 millisecond table; the 34-name Phase 3 package. Sequential and Phase-3 fused stay route columns on the same 26 identifiers, not extra cases.

The record measures the cost of the exact path, not workload acceleration. Report route costs as implementation cost in update-step time, never as kernel time. This is not a new speedup campaign. The annotate-only alternative of shipping zero claim-bearing current rows is not selected.

Do not requote the older about-95 ms versus about-15 ms sentence as an M-F1b result (ALIGN C5). If a historical annotation already contains it, leave that annotation historical.

## Still later, and out of scope

Still Ask-first later: freezing or changing a product-owner bar; expanding or shrinking the case list; changing the frozen sampling protocol after trials start.

Out of scope: new speedup experiments; a workload-acceleration claim; any at-least-1.2× sentence; kernel-first; a 17/9/0 retcon; M-F2, M-F-CE, M-F3, M-F4; AVX, GPU, M-F5b; VQA; a new branch, a pull request, or a push.
