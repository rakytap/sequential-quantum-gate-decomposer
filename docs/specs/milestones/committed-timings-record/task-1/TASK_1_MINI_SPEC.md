# Task 1 — Additive committed timings record
> **Status:** planning · not code-ready · Step 2 HELD ·
> **Slice:** M-F1b `committed-timings-record` task-1 ·
> **Traces:** REQ-001, REQ-002, REQ-003, REQ-004, REQ-005, REQ-006 · CAP-004, CAP-007 · QA-001, QA-008 ·
> **Protocol:** `docs/specs/milestones/committed-timings-record/LATER_REGENERATION_MINI_SPEC.md` ·
> sha256 `cfc38a3d45622c29d1f6c6644fe18aca5aacaf88e7e1e00664785d00268162f3` ·
> This mini-spec packages that protocol for one slice. It adds no research decision. It does not authorize regeneration.

## Required behavior
- An explicit partition-budget input for `span_budget_q2`, `span_budget_q3`, and `span_budget_q4` (`max_partition_qubits` 2, 3, and 4) is additive. Omitting it leaves `_selected_partition_qubits()` and existing callers unchanged.
- Each counted current row records the budget used, the REQ-002 fields, each baseline's fusion setting (REQ-006), and the QA-001 / ADR-F1A-002 check.
- The runner is `benchmarks/density_matrix/performance_evidence/phase31_counted_matrix_validation.py` on the 26 identifiers from `build_phase31_performance_inventory_cases`.
- Raw data stays on the existing artifact path. No new raw-data repository.

## Unsupported behavior
- Adopting `span_budget_q4` or `selected_candidate` as the counted policy. Re-running the claim-selection tournament per repeat.
- Using `validation_pipeline.py` as the runner, or regenerating the 34-name package. Treating the hybrid pilot id as a 27th case.
- A budget outside the recorded family. Merging current rows with the frozen 26-case matrix or the Phase-3 millisecond table. Table 2 retcon.
- A speedup claim, kernel time, or requoting the older about-95 ms versus about-15 ms sentence as an M-F1b result (ALIGN C5).

## Acceptance evidence
- Four test intents in `ENGINEERING_TASKS.md`. The tests are not written in this Step 1 document.
- Doc review against the protocol hash above before any later run.

## Evidence matrix
| Trace id | Evidence type | Command / CI gate | Expected result | Owner artifact |
|----------|---------------|-------------------|-----------------|----------------|
| REQ-001, REQ-006 | doc review | `benchmarks/density_matrix/performance_evidence/phase31_counted_matrix_validation.py` | Later, only after Step 2 release: 26 ids per budget, budget recorded | `ENGINEERING_TASKS.md` |
| REQ-002, REQ-003, REQ-004 | doc review | `docs/specs/milestones/committed-timings-record/LATER_REGENERATION_MINI_SPEC.md` | Provenance present; historical objects stay separate | `DELIVERY_STORIES.md` |
| REQ-005, QA-001 | doc review | `docs/specs/milestones/committed-timings-record/INITIAL_REQUIREMENTS.md` | Exactness before a claim-bearing row; tolerances not loosened | `ENGINEERING_TASKS.md` |

## Affected interfaces
- Additive argument on the counted-matrix case builder. Default remains the current selected-budget path.
- Existing artifact directory `benchmarks/density_matrix/artifacts/performance_evidence/phase31_counted_matrix/` as already named by that runner. The bundle file is not checked in. No new storage scheme.
