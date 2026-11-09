# Phase 3.1 surface enumeration — M-F1b
> **Status:** planning note against Step-1 v0.2 · addendum after RM acceptance 2026-11-09 · not implementation-ready · not a new matrix ·
> **Milestone:** M-F1b `committed-timings-record` ·
> **Scope:** names already in the three scripts cited by the v0.2 plan, and the files those scripts import ·
> **ALIGN:** C2 the case list stays this surface. C5 the older 10-qubit sentence is not an M-F1b result ·
> **Baseline:** `35ba31dad57f80aecd93fb9067a2b9f575f92b62` ·
> No regeneration was run. No validation script was executed.

## 1. What was read

- `benchmarks/density_matrix/performance_evidence/phase31_hybrid_pilot_validation.py`
- `benchmarks/density_matrix/performance_evidence/phase31_counted_matrix_validation.py`
- `benchmarks/density_matrix/performance_evidence/validation_pipeline.py`
- Imports those files name: `case_selection.py`, `records.py`, `common.py`, and the six slice modules in the pipeline registry
- Workload constants those imports name: `benchmarks/density_matrix/planner_surface/workloads.py`
- The partition-budget file those imports name: `benchmarks/density_matrix/artifacts/planner_calibration/claim_selection/claim_selection_bundle.json`

No `phase31_hybrid_pilot_bundle.json` and no `phase31_counted_matrix_bundle.json` is checked in beside those scripts. This note does not invent timings.

`validation_pipeline.py` does not call the two Phase 3.1 scripts. Its registry is the older performance package: benchmark matrix, counted-supported, positive-threshold, sensitivity matrix, metric surface, diagnosis, plus the benchmark package and summary-consistency bundles. Those last six reuse the benchmark-matrix case list. They are not extra cases.

## 2. Current regenerable set

The sources do not mark any row as regenerable on the post-interop, post-rebase stack. Count: 0.

A later claim-bearing row still needs QA-008 and REQ-005. This empty table is not permission to add cases (ALIGN C2).

| Identifier | Workload | Width | Route or fusion setting | Where named | Source mark |
|------------|----------|-------|-------------------------|-------------|-------------|
| — | — | — | — | — | none labeled regenerable-current |

## 3. Historical objects

These three stay separate. Current rows are not copied into them.

### 3.1 Frozen 26-case matrix

`build_phase31_performance_inventory_cases` in `case_selection.py` is the docstring's "frozen Phase 3.1 counted slice". `phase31_counted_matrix_validation.py` says it freezes that 26-row inventory. The inventory is not wired into the default Phase 3 package builders. `counted_phase31_case` is true on each row. Claim surface id: `phase31_bounded_mixed_motif_v1`. Widths are `STRUCTURED_QUBITS` = 8 and 10. This note treats the inventory as the frozen 26-case matrix, the historical record. It is not a current row.

Primary rule: families `phase31_pair_repeat` and `phase31_alternating_ladder`; noise `periodic` and `dense`; seeds `20260318`, `20260319`, `20260320`. Slice label `phase31_structured_performance`. 24 names.

Control rule: family `layered_nearest_neighbor`; noise `sparse`; seed `20260318`. Slice label `phase31_control_performance`. 2 names.

| Identifier | Family | Width | Noise | Seed |
|------------|--------|------:|-------|-----:|
| `phase31_pair_repeat_q8_periodic_seed20260318` | phase31_pair_repeat | 8 | periodic | 20260318 |
| `phase31_pair_repeat_q8_periodic_seed20260319` | phase31_pair_repeat | 8 | periodic | 20260319 |
| `phase31_pair_repeat_q8_periodic_seed20260320` | phase31_pair_repeat | 8 | periodic | 20260320 |
| `phase31_pair_repeat_q8_dense_seed20260318` | phase31_pair_repeat | 8 | dense | 20260318 |
| `phase31_pair_repeat_q8_dense_seed20260319` | phase31_pair_repeat | 8 | dense | 20260319 |
| `phase31_pair_repeat_q8_dense_seed20260320` | phase31_pair_repeat | 8 | dense | 20260320 |
| `phase31_pair_repeat_q10_periodic_seed20260318` | phase31_pair_repeat | 10 | periodic | 20260318 |
| `phase31_pair_repeat_q10_periodic_seed20260319` | phase31_pair_repeat | 10 | periodic | 20260319 |
| `phase31_pair_repeat_q10_periodic_seed20260320` | phase31_pair_repeat | 10 | periodic | 20260320 |
| `phase31_pair_repeat_q10_dense_seed20260318` | phase31_pair_repeat | 10 | dense | 20260318 |
| `phase31_pair_repeat_q10_dense_seed20260319` | phase31_pair_repeat | 10 | dense | 20260319 |
| `phase31_pair_repeat_q10_dense_seed20260320` | phase31_pair_repeat | 10 | dense | 20260320 |
| `phase31_alternating_ladder_q8_periodic_seed20260318` | phase31_alternating_ladder | 8 | periodic | 20260318 |
| `phase31_alternating_ladder_q8_periodic_seed20260319` | phase31_alternating_ladder | 8 | periodic | 20260319 |
| `phase31_alternating_ladder_q8_periodic_seed20260320` | phase31_alternating_ladder | 8 | periodic | 20260320 |
| `phase31_alternating_ladder_q8_dense_seed20260318` | phase31_alternating_ladder | 8 | dense | 20260318 |
| `phase31_alternating_ladder_q8_dense_seed20260319` | phase31_alternating_ladder | 8 | dense | 20260319 |
| `phase31_alternating_ladder_q8_dense_seed20260320` | phase31_alternating_ladder | 8 | dense | 20260320 |
| `phase31_alternating_ladder_q10_periodic_seed20260318` | phase31_alternating_ladder | 10 | periodic | 20260318 |
| `phase31_alternating_ladder_q10_periodic_seed20260319` | phase31_alternating_ladder | 10 | periodic | 20260319 |
| `phase31_alternating_ladder_q10_periodic_seed20260320` | phase31_alternating_ladder | 10 | periodic | 20260320 |
| `phase31_alternating_ladder_q10_dense_seed20260318` | phase31_alternating_ladder | 10 | dense | 20260318 |
| `phase31_alternating_ladder_q10_dense_seed20260319` | phase31_alternating_ladder | 10 | dense | 20260319 |
| `phase31_alternating_ladder_q10_dense_seed20260320` | phase31_alternating_ladder | 10 | dense | 20260320 |
| `layered_nearest_neighbor_q8_sparse_seed20260318` | layered_nearest_neighbor | 8 | sparse | 20260318 |
| `layered_nearest_neighbor_q10_sparse_seed20260318` | layered_nearest_neighbor | 10 | sparse | 20260318 |

The hybrid pilot is not a 27th case. `PHASE31_HYBRID_PILOT_WORKLOAD_ID` is `phase31_pair_repeat_q8_periodic_seed20260318`, the first row above. The pilot script's comment says it is one frozen structured case, and that the artifact names three columns: sequential, Phase 3 fused, and hybrid. Count of matrix rows stays 26.

### 3.2 Phase-3 fused baseline

Not a case list. The pilot and counted-matrix validators name Phase 3 fused fields (`phase3_fused_internal_reference_pass`, `phase3_fused_median_runtime_ms`, `phase3_fused_median_peak_rss_kb`) beside sequential and hybrid. That is the separately identified Phase-3 fused baseline. It is not merged into the 26 names and it is not a current row.

### 3.3 Frozen Phase 3 benchmark package

`validation_pipeline.py` freezes this list through `build_performance_evidence_inventory_cases`. The benchmark-matrix module calls that list a frozen dual-anchor matrix. Continuity widths are 4, 6, 8, and 10. Structured widths are 8 and 10. Structured families are `layered_nearest_neighbor`, `seeded_random_layered`, and `partition_stress_ladder`. Seed and noise pairs are `(20260318, sparse)`, `(20260318, periodic)`, `(20260318, dense)`, `(20260319, sparse)`, and `(20260320, sparse)`. External reference is required only for continuity width 4. 4 + 30 = 34 names. These are not the 26-case matrix.

| Identifier | Kind | Width |
|------------|------|------:|
| `phase2_xxz_hea_q4_continuity` | continuity | 4 |
| `phase2_xxz_hea_q6_continuity` | continuity | 6 |
| `phase2_xxz_hea_q8_continuity` | continuity | 8 |
| `phase2_xxz_hea_q10_continuity` | continuity | 10 |
| `layered_nearest_neighbor_q8_sparse_seed20260318` | structured | 8 |
| `layered_nearest_neighbor_q8_periodic_seed20260318` | structured | 8 |
| `layered_nearest_neighbor_q8_dense_seed20260318` | structured | 8 |
| `layered_nearest_neighbor_q8_sparse_seed20260319` | structured | 8 |
| `layered_nearest_neighbor_q8_sparse_seed20260320` | structured | 8 |
| `layered_nearest_neighbor_q10_sparse_seed20260318` | structured | 10 |
| `layered_nearest_neighbor_q10_periodic_seed20260318` | structured | 10 |
| `layered_nearest_neighbor_q10_dense_seed20260318` | structured | 10 |
| `layered_nearest_neighbor_q10_sparse_seed20260319` | structured | 10 |
| `layered_nearest_neighbor_q10_sparse_seed20260320` | structured | 10 |
| `seeded_random_layered_q8_sparse_seed20260318` | structured | 8 |
| `seeded_random_layered_q8_periodic_seed20260318` | structured | 8 |
| `seeded_random_layered_q8_dense_seed20260318` | structured | 8 |
| `seeded_random_layered_q8_sparse_seed20260319` | structured | 8 |
| `seeded_random_layered_q8_sparse_seed20260320` | structured | 8 |
| `seeded_random_layered_q10_sparse_seed20260318` | structured | 10 |
| `seeded_random_layered_q10_periodic_seed20260318` | structured | 10 |
| `seeded_random_layered_q10_dense_seed20260318` | structured | 10 |
| `seeded_random_layered_q10_sparse_seed20260319` | structured | 10 |
| `seeded_random_layered_q10_sparse_seed20260320` | structured | 10 |
| `partition_stress_ladder_q8_sparse_seed20260318` | structured | 8 |
| `partition_stress_ladder_q8_periodic_seed20260318` | structured | 8 |
| `partition_stress_ladder_q8_dense_seed20260318` | structured | 8 |
| `partition_stress_ladder_q8_sparse_seed20260319` | structured | 8 |
| `partition_stress_ladder_q8_sparse_seed20260320` | structured | 8 |
| `partition_stress_ladder_q10_sparse_seed20260318` | structured | 10 |
| `partition_stress_ladder_q10_periodic_seed20260318` | structured | 10 |
| `partition_stress_ladder_q10_dense_seed20260318` | structured | 10 |
| `partition_stress_ladder_q10_sparse_seed20260319` | structured | 10 |
| `partition_stress_ladder_q10_sparse_seed20260320` | structured | 10 |

Two names also appear in the 26-case control rows (`layered_nearest_neighbor` at widths 8 and 10, sparse, seed `20260318`). The source lists them in both inventories. This note does not merge the inventories. Each name stays inside the object that lists it.

### 3.4 Phase-3 millisecond table

The three scripts and their imports do not use the name "Phase-3 millisecond table". It is not given a case list here. It stays a separate object, and it is not filled from the tables above.

## 4. Unclassified

1. No source line labels a row regenerable on the post-rebase stack. The current table stays empty rather than moving a frozen inventory into it.
2. The Phase-3 millisecond table is not named in these files.
3. Partition budget. `_selected_partition_qubits` reads `build_selected_candidate()["max_partition_qubits"]`. The checked-in claim-selection bundle's `selected_candidate` is `span_budget_q4` with `max_partition_qubits` 4, under the recorded rule `min_median_density_aware_score_then_min_p90_then_smaller_span_budget`. That rule orders candidates by recorded scores. OR-MF1B-MF2-001 forbids reporting one timing-selected value. This note does not adopt `span_budget_q4` as the counted current budget.

## 5. Counts

| Class | Count |
|-------|------:|
| Current regenerable rows | 0 |
| Frozen 26-case matrix rows | 26 |
| Phase 3 benchmark-package rows | 34 |
| Phase-3 fused baseline | 1 named route column, not a case list |
| Phase-3 millisecond table | unnamed in these files |
| Unclassified findings | 3 |

## 6. Changelog

- **2026-11-09:** enumerates the existing surface only. No regeneration. No new matrix. ALIGN C2 and C5.
- **2026-11-09, addendum:** records Research Manager's accepted classification. The 26 named rows are later regeneration targets, not current rows today. No regeneration. No timings were run.

## 7. Addendum — Research Manager classification (2026-11-09)

Enumeration accepted 2026-11-09. Record path: `/workspace/phd/kb/briefs/2026-11-09-mf1b-surface-enum-rm.md`. Regeneration is not authorized. Not an implementation start. Not a claim change. Not a product-owner freeze.

The empty current table is correct. No source marks a row regenerable on this stack, and that is not permission to add cases (ALIGN C2). Sections 1–6 are unchanged, including the count of 0.

This ruling does not expand or shrink the case list. It identifies which already-enumerated object is the Phase-3.1 per-case hybrid surface that v0.2 §3 says is measured.

The 26 named rows in §3.1 (`build_phase31_performance_inventory_cases` / `phase31_counted_matrix_validation.py`) are the identified regeneration targets for later current rows. They become current rows only after a later, authorized regeneration on HEAD `35ba31dad57f80aecd93fb9067a2b9f575f92b62` under the aligned sampling protocol. They are not current rows today. Do not copy historical numbers into the current table.

The frozen 26-case matrix remains the historical speedup-only record. New current timings must not overwrite it, retcon Table 2, or be presented as a reinterpretation of that result or as a new speedup claim.

Sequential and Phase-3 fused stay route columns on those same 26 identifiers, not extra cases. The Phase-3 fused baseline remains a separately identified object.

Do not add the 34-name Phase 3 package as M-F1b current rows. `validation_pipeline.py` is not the runner for those current rows. Use the existing Phase-3.1 counted-matrix validator to regenerate the 26. The hybrid-pilot script covers one of the 26 and is not an extra case.

The two overlapping control names are regenerated only in their Phase-3.1 identity, not twice and not by merging inventories.

M-F5a is a dependency (the post-interop stack), not a source of new timing cases.

Do not adopt `span_budget_q4` (`max_partition_qubits` 4) as the counted current budget (OR-MF1B-MF2-001).

The Phase-3 millisecond table stays a separate historical object and is not filled from the tables above.

No checked-in `phase31_hybrid_pilot_bundle.json` or `phase31_counted_matrix_bundle.json` means there is no already-committed current-stack artifact. That is why claim-bearing current rows need a later regeneration, not permission to invent cases.

Regeneration, implementation, Step 4a, a new branch, a push, and a pull request stay closed. Tech Lead still consults Research Manager before engineering leaves planning.
