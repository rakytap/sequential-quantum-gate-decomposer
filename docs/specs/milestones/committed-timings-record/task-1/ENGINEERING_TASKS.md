# Engineering tasks — M-F1b slice 1
> **Status:** Step 2 executed · counted record regenerated 2026-11-09 · see `../COMMITTED_TIMINGS_RECORD.md` ·
> **SDD stage:** step-4a
> **Slice:** M-F1b `committed-timings-record` task-1 ·
> **Milestone:** M-F1b (P-E2) ·
> **Scope:** one task · docs only until TL/RM release Step 2 ·
> **Traces:** REQ-001, REQ-002, REQ-003, REQ-004, REQ-005, REQ-006 · CAP-004, CAP-007 · QA-001, QA-008 ·
> **Protocol:** `docs/specs/milestones/committed-timings-record/LATER_REGENERATION_MINI_SPEC.md` ·
> sha256 `cfc38a3d45622c29d1f6c6644fe18aca5aacaf88e7e1e00664785d00268162f3` ·
> The step-4a token is accepted by RM as the checker's planning marker only (`/workspace/phd/kb/briefs/2026-11-09-mf1b-story-task1-rm.md`). Step 2 executed 2026-11-09; counted record at `../COMMITTED_TIMINGS_RECORD.md`.

## ET-1 — Record the 26 identifiers at the three recorded budgets

**Implements delivery story**
- DS-1 — An additive timings record on the current stack.

**Change type**
- tests | evidence code, later. This file does not implement them.

**Held**
- Step 2 regeneration completed 2026-11-09 at C3 `c55530694d80d9fa95e9cbf27da7f97bc7f12e69`; slice closeout is task-1 `CLOSEOUT.md` (C4, Reviewer-gated). Planning hold items above Step 2 no longer apply to the counted record.
- Tech Lead consults Research Manager before engineering leaves planning.
- Before any local commit, Reviewer checks `git status --porcelain --untracked-files=all` and the commit is staged with an exact path list (`AGENTS.md` non-negotiable 7). No commit is made from this Step 1 document.

### (a) Additive budget input

The explicit input `span_budget_q2` / `span_budget_q3` / `span_budget_q4` (`max_partition_qubits` 2 / 3 / 4) is additive. Callers that omit it, and the default `_selected_partition_qubits()` path in `benchmarks/density_matrix/performance_evidence/case_selection.py`, keep their current behaviour. Historical outputs do not change. The counted record is the family, not one selected policy. Do not follow `build_selected_candidate()` as the counted policy.

### (b) What each row records

Each counted current row records:

- the budget used, as an explicit input field
- REQ-002 / QA-008 provenance: revision, host, CPU, compiler and flags, dependencies, threading and affinity, warm-up, sampling protocol, workload, route label, partition-budget policy, and claim boundary
- each baseline's fusion setting (REQ-006)
- the QA-001 / ADR-F1A-002 check against the sequential oracle: Frobenius norm, max-abs entry, and absolute trace deviation at most `1e-10`; `lambda_min` at least `-1e-12`; every state entry and residual finite

Any new Aer use pins released 0.18.2 and states fusion options (`fusion_max_qubit=2`, `fusion_threshold=7` by default on `density_matrix`; Aer skips fusion when `num_qubits <= threshold`). M-F5a external-reference wording is not loosened: at most 1.2e-16 versus the sequential reference on width-4 data, and at most 5e-16 versus Qiskit Aer. Aer is not a new speed baseline.

### (c) Identifiers and runner

Runs cover exactly the 26 frozen Phase-3.1 identifiers (`build_phase31_performance_inventory_cases`, `PHASE31_SURFACE_ENUMERATION.md` §3.1) through `benchmarks/density_matrix/performance_evidence/phase31_counted_matrix_validation.py`. No claim-selection tournament per repeat. Do not adopt `span_budget_q4` or `selected_candidate` as counted policy. The 34-name package is out. `validation_pipeline.py` is not the runner. `phase31_pair_repeat_q8_periodic_seed20260318` is one of the 26, not an extra case.

### (d) Raw data, sampling, history

Raw data stays on the existing artifact path. The runner already names `benchmarks/density_matrix/artifacts/performance_evidence/phase31_counted_matrix/phase31_counted_matrix_bundle.json`. That bundle is not checked in. A new raw-data repository is not created, and no new storage scheme is added.

Sampling on the explicit-budget M-F1b path extends the existing Phase-3.1 median-of-three procedure (`PERFORMANCE_EVIDENCE_REPETITIONS = 3` in `benchmarks/density_matrix/performance_evidence/common.py`) with M-F5a provenance hygiene: one untimed warm-up, a distribution over repeats with spread, and absolute times beside any ratio. That untimed warm-up applies only on the explicit-budget path. The default path and the historical `median_3` loops keep their current behaviour and add no extra warm-up sample. Not the QA-007 protocol of 50 warm-up and 1000 counted calls.

Current, historical, and Phase-3 fused-baseline rows stay separate. Do not merge them with the frozen 26-case matrix or the Phase-3 millisecond table. No Table 2 retcon. Current regenerable count is 0 until a later authorized regeneration.

### (e) Claim boundary

No speedup claim. Route costs are implementation cost in update-step time, never kernel time. Do not requote the older about-95 ms versus about-15 ms sentence as an M-F1b result (ALIGN C5). If a historical annotation already contains it, leave that annotation historical.

### (f) Wall-clock bound from artifacts already on disk

No timing was run for this estimate. No `phase31_counted_matrix_bundle.json` is checked in. No artifact under `benchmarks/density_matrix/artifacts/` contains a numeric `phase31_hybrid_median_runtime_ms`. Twenty-four of the 26 identifiers have no runtime field. The bound below is a planning envelope from historical rows. It is not a current row and must not be copied into the current table.

**Same-identifier medians.** `benchmarks/density_matrix/artifacts/performance_evidence/metric_surface/metric_surface_bundle.json`, fields `sequential_median_runtime_ms` and `fused_median_runtime_ms`, `timing_mode` `median_3`, `max_partition_qubits` 4, only the two sparse controls:

| Identifier | sequential_median_runtime_ms | fused_median_runtime_ms |
|------------|-----------------------------:|------------------------:|
| `layered_nearest_neighbor_q8_sparse_seed20260318` | 25.79243096988648 | 26.59432392101735 |
| `layered_nearest_neighbor_q10_sparse_seed20260318` | 798.1796400854364 | 900.8357739076018 |

Three counted repeats, one budget, those two routes, no warm-up: `3 × (25.79243096988648 + 26.59432392101735 + 798.1796400854364 + 900.8357739076018) = 5254.207` ms (5.25 s). That is the fragment that does not substitute other workloads.

**Same-width envelope used for the full cross product.** The same file's other `median_3` rows are sparse Phase-3 families, not the 24 missing identifiers. Per-execution min and max of those sequential and fused medians: width 8, 24.935808032751083 to 39.160906919278204 ms; width 10, 796.8258960172534 to 1081.0339140007272 ms. The 26 split 13 and 13 by width (`PHASE31_SURFACE_ENUMERATION.md` §3.1). Executions counted: 26 identifiers × 3 budgets × 3 routes × (1 warm-up + 3 repeats) = 936, and 13 × 3 × 3 × 4 = 468 per width.

- Low: `468 × (24.935808032751083 + 796.8258960172534) / 1000 = 384.584` s (6.41 min)
- High: `468 × (39.160906919278204 + 1081.0339140007272) / 1000 = 524.251` s (8.74 min)

**Budget spread on the two controls only.** `benchmarks/density_matrix/artifacts/planner_calibration/claim_selection/claim_selection_bundle.json` field `runtime_ms`, `runtime_path` `partitioned_density_descriptor_baseline`, single run, not `median_3`. For `layered_nearest_neighbor_q8_sparse_seed20260318`, q2/q3/q4 are 27.334904007147998, 43.41528099030256, and 38.94641296938062 ms (q2 and q3 are 0.702× and 1.115× the q4 value). For the q10 sparse control, 811.7172689526342, 735.3091109544039, and 744.8907709913328 ms (1.090× and 0.987×). That supports treating the three budgets as the same order of cost for those two baseline rows. It does not measure fused, hybrid, or the other 24.

**Uncertainty.** Hybrid is unrecorded, so the 6.41–8.74 min envelope prices hybrid inside the recorded sequential/fused band. The 24 Phase-3.1 pair-repeat and alternating-ladder identifiers are unrecorded; the envelope prices them as the recorded sparse same-width band. `benchmarks/density_matrix/artifacts/partitioned_runtime/fused_performance/fused_performance_bundle.json` records `fused_median_runtime_ms` 3154.422492021695 for the same q10 control, against 900.8357739076018 in the metric-surface file, so one fused column already sits outside the envelope. Exactness checks, including `lambda_min`, are not in these fields. The 936-execution count prices one untimed warm-up only on the explicit-budget path. The default path and the stored `median_3` loops add no extra warm-up sample. These artifacts are historical and are not timings on HEAD `35ba31dad57f80aecd93fb9067a2b9f575f92b62`.

### Stop rule

The 6.4–8.7 min envelope in (f) is historical. It does not price hybrid, the 24 unrecorded identifiers, or the 3154 ms fused q10 reading. Stop and consult RM through Tech Lead before continuing if the run exceeds 60 min wall clock, or if any single execution exceeds 10× the same-width envelope maximum from (f). Width 8: 10 × 39.160906919278204 ms = 391.609 ms (about 392 ms). Width 10: 10 × 1081.0339140007272 ms = 10810.339 ms (about 10.8 s). Any QA-001 / ADR-F1A-002 exactness failure also stops the run. Report a failing row; do not drop it.

### Acceptance tests to write later

Intents only. Do not write the tests in Step 1. Intended file: `tests/partitioning/evidence/test_mf1b_partition_budget_input.py`.

1. `test_mf1b_default_budget_matches_selected_path` — calling without the explicit budget yields the same selected budget and the same case/row structure as today, and the default path produces no extra warm-up sample.
2. `test_mf1b_explicit_q2_q3_q4_recorded_per_row` — each of the three budgets is stored as an explicit input field on every row of that run.
3. `test_mf1b_rejects_budget_outside_recorded_family` — a budget outside `span_budget_q2`, `span_budget_q3`, and `span_budget_q4` raises a clear error.
4. `test_mf1b_each_budget_has_exactly_the_26` — per budget, the row count is 26 and the identifiers equal `build_phase31_performance_inventory_cases`.

**Definition of done** (only after Step 2 is released)
- The four tests exist, fail first for the missing behaviour, then pass. The default-path test asserts no extra warm-up sample.
- A later authorized run writes rows under the existing artifact path with the fields in (b), for exactly the 26 identifiers at each of the three budgets.
- Historical bundles are not rewritten. No speedup claim is added.

**Execution checklist (TDD: red → green → refactor)**
- [ ] Write the four failing tests in the intended file **first**, including no extra warm-up sample on the default path (blocked until Step 2 release)
- [ ] Run them and confirm they fail for the missing additive input
- [ ] Implement the minimal additive budget argument
- [ ] Refactor without changing the default path; re-run the tests
- [ ] Regeneration follows `### Step 2 order` and is not part of the red-green edit

**Evidence produced**
- Doc review of this task against the protocol hash, now.
- Later, the four tests and the counted-matrix artifact, only after release.

**Risks / rollback**
- Risk: an explicit budget accidentally replaces the default and changes historical rows.
- Rollback: keep the default as today's `_selected_partition_qubits()` result and drop the explicit argument.

### Step 2 order

This document does not start Step 2. Once Tech Lead verifies these edits, the order is: the four tests go red first, then the minimal additive change goes green, then refactor. Reviewer gates a local commit with an exact path list. Only after that commit, regenerate 26 identifiers × 3 budgets × 3 routes on HEAD `35ba31dad57f80aecd93fb9067a2b9f575f92b62` plus that commit, under the packaged protocol, with raw data on the existing artifact path. Regenerated rows go to Research Manager for interpretation before anyone words them. Routing: Composer 2.5 implements and tests; Grok high reviews (Opus 5.5 1M Extra High only if a design gap appears); never fast mode. Push, a pull request, a new branch, and any speedup or claim wording stay closed.

## Out of scope

New speedup experiments. A workload-acceleration claim. Any at-least-1.2× sentence. Kernel-first. A 17/9/0 retcon. M-F2, M-F-CE, M-F3, M-F4. AVX, GPU, M-F5b. VQA. A new branch, a pull request, or a push.

## Ask first

Freezing or changing a product-owner bar. Expanding or shrinking the case list. Changing the frozen sampling protocol after trials start.

## Verdict

Not code-ready. This document does not start Step 2.
