# Partition-budget options — M-F1b
> **Status:** Option B selected (2026-11-09) · no numeric budget pinned · regeneration not authorized ·
> **Milestone:** M-F1b `committed-timings-record` ·
> **Requirement:** OR-MF1B-MF2-001 (2026-10-05) · RM classification 2026-11-09 ·
> This note does not authorize regeneration, implementation, Step 4a, `task-1/`, a new branch, a push, or a pull request. No timings were run.

## Requirement

OR-MF1B-MF2-001: the partition budget must be either a pinned, recorded input, or reported as a distribution over repeats. It must never be reported as a single selected value from a timing-based choice.

Recorded reason (2026-10-05): a timing-based choice flipped q2 to q4 on a 1.8% margin, and four recomputes in one week picked q4, q3, q2, and q2.

Related context only, not this note's work: M-F1a C.0 approved pinning `max_partition_qubits` per route in that milestone's manifest. That pin is not a recommended M-F1b number.

## What the files do today

`phase31_counted_matrix_validation.py` builds cases through `build_phase31_counted_performance_records` and `build_phase31_counted_performance_inventory_cases`. `phase31_hybrid_pilot_validation.py` builds one case through `build_phase31_hybrid_pilot_case_context`. Both paths, in `case_selection.py`, call `_selected_partition_qubits()`, which returns `int(build_selected_candidate()["max_partition_qubits"])`.

`build_selected_candidate()` in `benchmarks/density_matrix/correctness_evidence/common.py` reads `benchmarks/density_matrix/artifacts/planner_calibration/claim_selection/claim_selection_bundle.json` when that file exists. The checked-in bundle's `selected_candidate` is `span_budget_q4`, `max_partition_qubits` 4, `planner_family` `phase3_span_budget`. `summary.claim_selection_rule` is `min_median_density_aware_score_then_min_p90_then_smaller_span_budget`. `summary.selected_candidate_id` is `span_budget_q4`. `candidate_summaries` names a family: `span_budget_q2`, `span_budget_q3`, and `span_budget_q4`.

The scripts therefore consume one selected value. Adopting `span_budget_q4`, or that `selected_candidate`, as the counted current budget would be reporting a timing-selected value. OR-MF1B-MF2-001 forbids that. This note does not adopt `span_budget_q4`. No numeric budget is recommended.

The case list is unchanged (ALIGN C2). Sequential and Phase-3 fused stay route columns on the same 26 identifiers. The 34-name package is not added. Historical numbers are not copied into a current table.

## Option A — pin a recorded input

Later, counted current rows would record an explicit input budget. They would not silently follow `selected_candidate`. `phase31_counted_matrix_validation.py` and the hybrid-pilot script would have to take that recorded input instead of `_selected_partition_qubits()` alone. The claim-selection bundle would stay the calibration and historical record it already is. Its `selected_candidate` would not become the counted policy by default.

## Option B — report a distribution over repeats

The same two scripts today consume a single selected value, so a distribution is not what they write now. The bundle already records the candidate family above, ordered by the score rule. A distribution would report across those recorded candidates, or across repeats, rather than collapsing to one tournament winner. This note does not invent another candidate family.

## Selection

Option B is selected. Record path: `/workspace/phd/kb/briefs/2026-11-09-mf1b-partition-budget-rm.md`.

Later counted current rows report a distribution across the already-recorded candidate family `span_budget_q2`, `span_budget_q3`, and `span_budget_q4` (`max_partition_qubits` 2, 3, and 4). They do not collapse to `selected_candidate` or to `span_budget_q4`. No new candidate family is invented.

Each counted current row still records the budget used for that row as an explicit input, so a reader can see whether that row is q2, q3, or q4. The record as a whole is the family, not one selected policy. Timing repeats stay the already decided Phase-3.1 median-of-three extension that meets the community floor (untimed warm-up, spread, absolute times beside any ratio). That sampling is separate from the budget family. Do not re-run the claim-selection tournament on each repeat and treat the changing winner as the distribution: that would still be a timing-based choice.

The claim-selection bundle stays the calibration and historical record it already is. The later runner (`phase31_counted_matrix_validation.py`; the hybrid-pilot script covers one of the 26) must not silently follow `_selected_partition_qubits()` / `build_selected_candidate()` as the counted policy.

This is not a case-list expansion (ALIGN C2). The 26 Phase-3.1 identifiers stay the same. Sequential and Phase-3 fused stay route columns. The 34-name package is not added. Historical numbers are not copied into the current table. Measuring the same 26 identifiers at each of the three recorded budgets is how the distribution is reported. It is not a new matrix or a new speedup campaign.

Option A is not selected. A single pinned number would need a non-timing reason. The only checked-in choice is the forbidden tournament winner, and the M-F1a C.0 pin is not an M-F1b number. Naming a new single budget would be a product-owner bar, which this ALIGN does not freeze. No numeric budget is pinned. `span_budget_q4` is not adopted as a single counted policy.

This selection does not authorize regeneration, implementation, Step 4a, `task-1/`, a new branch, a push, or a pull request.
