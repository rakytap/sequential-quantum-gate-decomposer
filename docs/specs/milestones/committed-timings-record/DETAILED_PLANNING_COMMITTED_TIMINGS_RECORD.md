# Detailed planning — M-F1b `committed-timings-record`
> **Status:** Step 1 draft v0.2, ALIGN WITH EDITS (2026-11-09) — §11.5 corrected (2026-11-09) — not implementation-ready; no slice opened ·
> **Milestone:** M-F1b `committed-timings-record` (P-E2) ·
> **Owner skill:** `spec-driven-development` Step 1 ·
> **Authority:** `ROADMAP.md` M-F1b and the 2026-10-04 roadmap review state the product outcome. The 9 November steering applies that outcome and adds methodology ·
> The 9 November steering wins over the 8 November landscape notes where a planning choice is needed ·
> **ALIGN:** `2026-11-09-mf1b-sdd-align.md`. Not a product-owner freeze. Not an implementation start ·
> **Traces:** CAP-004, CAP-007 · QA-008 · REQ-001…REQ-006 ·
> **Authorization:** planning against v0.2. Step 4a is not opened ·
> **Baseline:** `35ba31dad57f80aecd93fb9067a2b9f575f92b62` ·
> **Readiness:** `PRE_IMPLEMENTATION_COMPLETION_CHECKLIST.md` · **Decisions:** ALIGN answers in the ADR file; no architecture ADR accepted ·

## 1. Purpose and authority

M-F1b commits Phase-3.1 per-case hybrid timings on the current post-interop, post-rebase stack. It is the keep-list timing record after shipped M-F5a. Registration map: Partitioning and Fusion (task 2) and Verification and Calibration (task 4).

A timing record measures the cost of the exact path. It does not show workload acceleration. Workload acceleration stays OPEN.

`ROADMAP.md` M-F1b and the 2026-10-04 roadmap review state the product outcome. The 9 November steering applies that outcome and adds methodology.
The 9 November steering wins over the 8 November landscape notes where a planning choice is needed.
`INITIAL_REQUIREMENTS.md` v0.2 and this plan record that reading. The 8 Nov interpretation and refresh, OR-MF1B-MF2-001 (2026-10-05), and the ALIGN note are sources. They are not claim changes. This draft does not edit `ROADMAP.md`, `ARCHITECTURE_OVERVIEW.md`, or `TECH_STACK.md`.

Zoltán, via PhD Manager, authorized planning on 2026-11-09. Research Manager ALIGN WITH EDITS is dated the same day. That ALIGN is not an implementation start and not a product-owner freeze.

Rebase-gate counts below are provenance that the planning baseline is green. Research Manager did not independently re-run them. They are not M-F1b timing results and they do not change scope. Finished 2026-11-08T16:56:22-05:00 (about 22:56 Europe/Budapest on Sunday 8 November), overall exit 0: density_matrix 661 passed / 5 skipped; mf5a_interop 221 passed; partition_ilp 19 passed; collect_smoke 371 collected.

## 2. Goal and non-goals

**Goal.** Existing Phase-3.1 per-case hybrid timings are committed, additive only, with revision, host, method, route, and claim boundary pinned. Regenerable current rows are separated from historical rows. No row retcons or merges the frozen 26-case matrix with the Phase-3 millisecond table. The Phase-3 fused baseline record is a third, separate object.

**What ships.** A validated timing record with provenance and separate historical annotations, and no speedup claim.

**Non-goals.** Not implementation, not Developer or Tester work, and not M-F2. Not kernel-first. Not a workload-acceleration result. Not a 17/9/0 disclosure. Not a new speedup experiment. Not a Table 2 retcon. Not a reinterpretation of the frozen 26-case result. Not VQA. Not M-F-CE, M-F3, M-F4, AVX, GPU, or M-F5b.

## 3. What is measured

The measured object is the cost of the exact path on the Phase-3.1 per-case hybrid surface, on the stack at `35ba31dad57f80aecd93fb9067a2b9f575f92b62`.

Route costs are implementation cost in update-step time. They are not reported as kernel time.

On-disk surfaces this plan cites, without adding cases:

- `benchmarks/density_matrix/performance_evidence/phase31_hybrid_pilot_validation.py`
- `benchmarks/density_matrix/performance_evidence/phase31_counted_matrix_validation.py`
- `benchmarks/density_matrix/performance_evidence/validation_pipeline.py`

`validation_pipeline.py` is cited as the home of the older 34-name package and is not the regeneration runner (see §11.5).

The case list stays the existing Phase-3.1 / post-M-F5a surface (ALIGN 2026-11-09). Expanding or shrinking it later remains Ask-first.

## 4. Workloads and frozen inputs

The workload is the existing Phase-3.1 per-case hybrid surface. This draft does not name a new matrix.

The frozen 26-case matrix stays the historical speedup-only record. Table 2 is not retconned. The Phase-3 millisecond table stays its own table. The Phase-3 fused baseline record is identified separately from both. Current rows are not copied into any of those three.

M-F1a exactness bundles and M-F5a interop bundles stay the records they already are. They are not relabelled as this timing record. M-F5a is a dependency (the post-interop stack), not a source of new cases.

## 5. Methodology

Counted current rows use a methods record. The sampling base is the existing Phase-3.1 median-of-three procedure, as recorded in the current `performance_evidence` scripts. Extend that procedure until every counted current row meets the community floor. Carry over M-F5a provenance hygiene: host, CPU, compiler and flags, dependencies, threading and affinity, and a named protocol.

This timing record does not adopt the M-F5a QA-007 protocol of 50 warm-up and 1000 counted calls. That protocol measured language-boundary overhead, which is a different object. Neighbour recipes (how many repeats JAQSI or arXiv:2611.01176 used) are not copied in as our protocol. After trials start, changing the frozen sampling protocol remains Ask-first.

Community floor for every counted current row:

- pinned versions and thread or affinity settings;
- one untimed warm-up;
- a distribution over repeats with spread (mean and standard deviation, or median and spread);
- absolute times next to any ratio;
- raw data kept;
- correctness against a stated tolerance.

Best-of-N numbers, single-run numbers, and ratios without absolute times are not an acceptable form for a counted current row. A historical figure that is only a single number stays historical and non-counted. It is not upgraded.

**Exactness first.** A timing row is claim-bearing only if it meets QA-001 / ADR-F1A-002 against the sequential oracle: Frobenius norm, max-abs entry, and absolute trace deviation at most `1e-10`, and `lambda_min` at least `-1e-12`, with every state entry and residual finite, as accepted in `ADRS_EXACTNESS_RECONFIRMATION.md`. Where an Aer comparison is used, the row also meets the M-F5a external-reference wording: at most 1.2e-16 versus the sequential reference on width-4 data, and at most 5e-16 versus Qiskit Aer. Those tolerances are not loosened. The mention of Aer 0.17.2 is historical context for what that wording was measured against. If Aer is used again, pin released 0.18.2 and state its fusion options. Do not make 0.17.2 the required pin for a new comparison.

**Partition budget.** OR-MF1B-MF2-001 is in force. The budget is a pinned recorded input, or a distribution over repeats. It is never one value chosen because it won on timing. The 2026-10-05 note records why: a timing-based choice flipped q2 to q4 on a 1.8% margin, and four recomputes in one week were not stable.

## 6. Baselines and fusion settings

Every baseline in the record states its fusion setting.

No external engine is added as a new speed baseline (ALIGN 2026-11-09). Aer may appear only as an already planned exactness reference. If it appears, pin released 0.18.2 and record the fusion options. On `density_matrix` the defaults are `fusion_max_qubit=2` and `fusion_threshold=7`. Aer skips fusion when `num_qubits <= threshold`, so the default path is unfused at 7 qubits or fewer. A small-width result against that unfused path is not presented as a fusion win. Prefer 0.18.2 over unreleased `main`. If `main` is used, note PR #2500 (merged 2026-10-28, on `main` only; not a fusion-behaviour change).

Neighbour times are not comparable to this record unless hardware, threads, and fusion settings match. This draft does not assert that match.

The CSCS Aer slice ran Aer's unfused path at 4 qubits and below. That remains an exactness reference. It is not a fair speed baseline against fused Aer.

Small-width density-matrix fusion often does not pay. That sentence is context for the frozen 0-of-26 record (Aer off by default at 7 qubits or fewer; JAQSI's lead over Aer falling from about 12× at 4 qubits to 1.5× at 12, attributed mainly to per-sample overhead). It is not a new claim and it does not select kernel-first work.

## 7. Deliverables and record format

| Record | Role |
|--------|------|
| Counted current rows | Regenerable Phase-3.1 per-case hybrid timings with the REQ-002 provenance list |
| Historical rows | Explicitly historical; non-counted when they cannot regenerate |
| Phase-3 fused baseline | Separate record; not the 26-case matrix and not the millisecond table |
| Frozen 26-case matrix | Unchanged. Not Table 2 retcon |
| Phase-3 millisecond table | Unchanged. Not merged |
| Methods note | States the extended Phase-3.1 median-of-three hygiene, fusion settings, and the tolerance used |

Raw data for a counted current row stays with that row's existing artifact path. A new raw-data repository is not created in this draft.

`TECH_STACK.md` is updated only if an evidence lane is added. This Step-1 draft does not add one.

`milestone_counted` is not set by this draft. A current row becomes claim-bearing only under REQ-005. A historical row that cannot regenerate stays non-counted.

## 8. Claim boundaries

- The record measures the cost of the exact path. It is not workload acceleration.
- Kernel-first remains unselected.
- 17/9/0 stays held. This draft does not propose disclosure wording.
- NARROW stands. No EXACT_MATCH. Superoperator-level noisy fusion in dense density-matrix simulation is established engine practice (TANQ-Sim, Qiskit Aer, NWQ-Sim, JAQSI). Our contribution is not fusion as such.
- No-silent-fallback means the exactness routing contract. A transparent hardware memory fallback is not that contract.
- Do not summarize this milestone as a fusion-priority claim. The related-work lock's forbidden phrasings stay forbidden and are not repeated here.
- Do not requote the older sentence about 95 ms per two-qubit term versus 15 ms per sequential operation as an M-F1b result (ALIGN 2026-11-09). If an existing historical annotation already contains it, leave that annotation historical. It describes only the shipped full-dimension apply at 10 qubits. Do not promote it to a counted current row.

## 9. ALIGN answers, and what stays Ask-first

Decided on 2026-11-09. None of these freezes a product-owner bar:

1. No product-owner bar is frozen by this ALIGN. The community reporting floor, OR-MF1B-MF2-001, and the already accepted exactness tolerances stay in force as methodology and as previously accepted bars. They are not a new freeze.
2. The case list stays the existing Phase-3.1 / post-M-F5a surface.
3. No external engine is added as a new speed baseline. Aer may appear only as an already planned exactness reference, with the pin and fusion-setting rules in §6.
4. Sampling extends the Phase-3.1 median-of-three procedure, plus M-F5a provenance hygiene. It does not adopt the M-F5a QA-007 protocol of 50 warm-up and 1000 counted calls.
5. The older 10-qubit sentence is not requoted as an M-F1b result.
6. No Demo, paper, or supervisor wording is authorized now.

Still Ask-first, later: freezing or changing a product-owner bar; expanding or shrinking the case list; changing the frozen sampling protocol after trials start.

## 10. Never

- Present the record as workload acceleration, or as a fusion win against an unfused baseline.
- Retcon Table 2, or mix historical and current rows.
- Loosen exactness tolerances so a timing row counts.
- Select a partition budget by timing and report only that value.
- Start M-F2, kernel-first work, or the next milestone.
- Push, open a pull request, or cut a new branch.

## 11. Validation plan (design only)

No suite is run for this draft. Later, still before any implementation slice:

1. `bash .cursor/skills/spec-driven-development/scripts/specs_check.sh docs/specs/milestones/committed-timings-record` and the same command with `--strict`.
2. A diff that shows the frozen 26-case assets and the Phase-3 millisecond table unchanged.
3. A check that every counted current row has the REQ-002 fields, a fusion setting, absolute times beside any ratio, and either a pinned partition budget or a distribution.
4. A check that claim-bearing rows pass ADR-F1A-002 and, where used, the M-F5a external-reference wording.
5. Later current rows are produced by regenerating the existing 26 Phase-3.1 identifiers with `benchmarks/density_matrix/performance_evidence/phase31_counted_matrix_validation.py`. The hybrid-pilot script covers one of those 26 and is not an extra case. Previous figures stay historical. Do not copy historical numbers into the current table. Do not use `validation_pipeline.py` as the runner. Do not regenerate the 34. This is not a new matrix and not a new speedup campaign. The annotate-only alternative of shipping zero current rows is not selected. This item does not authorize starting regeneration.

## 12. Goals

| Goal | Acceptance | Requirement |
|------|------------|-------------|
| G1 Commit the hybrid timings | Additive Phase-3.1 per-case rows on this stack | REQ-001 |
| G2 Provenance | REQ-002 fields on every counted row | REQ-002 |
| G3 Separate history | Current, historical, fused baseline, 26-case matrix, and millisecond table stay distinct | REQ-003, REQ-004 |
| G4 Exactness first | Accepted tolerances, not loosened | REQ-005 |
| G5 Methods floor | Community floor, fusion settings, partition-budget rule | REQ-006 |

This plan does not open `task-1/`. Current-state documents change only at a later close, and `TECH_STACK.md` only if a lane is added.

### Changelog
- **2026-11-09, §11.5 correction:** the runner is the Phase-3.1 counted-matrix validator for the 26 identifiers. `validation_pipeline.py` is not the runner. Regeneration is not authorized.
