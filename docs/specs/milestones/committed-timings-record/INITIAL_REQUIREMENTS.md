# Initial requirements — M-F1b `committed-timings-record`
> **Status:** draft v0.2, ALIGN WITH EDITS (2026-11-09) · **Milestone:** M-F1b `committed-timings-record` (P-E2) ·
> **Owner skill:** `spec-driven-development` Step 1 ·
> **Upstream:** `ROADMAP.md` M-F1b · CAP-004, CAP-007 · QA-008 ·
> **ALIGN:** `2026-11-09-mf1b-sdd-align.md`. Not a product-owner freeze. Not an implementation start ·
> **Steering:** `2026-11-09-mf1b-research-steering.md` applies the roadmap outcome and adds methodology ·
> **Authorized scope:** aligned planning baseline. Not a claim change ·
> **Baseline:** `35ba31dad57f80aecd93fb9067a2b9f575f92b62` on `feature/dm-perf-tuning` ·
> **Downstream:** further SDD planning may continue. No slice. No product code ·

## 1. Milestone scope

- **Milestone:** M-F1b `committed-timings-record`, also called P-E2. The frozen M3A 26-case matrix is not retconned. Registration map: Partitioning and Fusion (task 2) and Verification and Calibration (task 4).
- **Depends on:** the closed M-F5a outcome and the rebase-green tip `35ba31dad57f80aecd93fb9067a2b9f575f92b62`.
- **Outcome:** commit Phase-3.1 per-case hybrid timings on the current post-interop, post-rebase stack. Regenerable current rows stay separate from historical rows. The Phase-3 fused baseline record is identified separately and is not merged with the frozen 26-case matrix or the Phase-3 millisecond table. What ships is a validated timing record with provenance and separate historical annotations, and no speedup claim.
- **What it measures:** the cost of the exact path. It is not workload acceleration. Workload acceleration stays OPEN.
- **In scope:** additive commit of those existing timings on the existing Phase-3.1 / post-M-F5a surface; QA-008 provenance on every counted row; exactness before a row is claim-bearing; the community reporting floor by extending the Phase-3.1 median-of-three procedure, carrying M-F5a provenance hygiene and not the M-F5a QA-007 protocol of 50 warm-up and 1000 counted calls; each baseline's fusion setting; OR-MF1B-MF2-001.
- **Out of scope:** new speedup experiments; any at-least-1.2× sentence; kernel-first; a 17/9/0 retcon; Table 2 retcon; M-F2, M-F-CE, M-F3, M-F4, AVX, GPU, M-F5b; VQA; a new external speed race; a new branch, push, or pull request.
- **This file does not edit** `ROADMAP.md`, `ARCHITECTURE_OVERVIEW.md`, or `TECH_STACK.md`. `TECH_STACK.md` is updated only if an evidence lane is added, and not in this draft.

## 2. Requirements

### REQ-001 — Commit the Phase-3.1 hybrid timings
- **Upstream:** M-F1b · CAP-004, CAP-007 · QA-008.
- **Acceptance:** Given the post-interop, post-rebase stack at `35ba31dad57f80aecd93fb9067a2b9f575f92b62`, when the record is committed, then it carries Phase-3.1 per-case hybrid timings on the existing surface and no new workload. The commit is additive.
- **Negative/error:** Given a new speedup experiment or a new case outside that surface, when review runs, then the row is not part of this baseline. Expanding or shrinking the case list later remains Ask-first.

### REQ-002 — Provenance on every counted row
- **Upstream:** M-F1b · CAP-007 · QA-008.
- **Acceptance:** Given a counted current row, when it is published, then it names revision, host, CPU, compiler and flags, dependencies, threading and affinity, warm-up, sampling protocol, workload, route label, partition-budget policy, and claim boundary.
- **Negative/error:** Given a counted row missing one of those fields, when validation runs, then the row is not claim-bearing.

### REQ-003 — Current rows separate from historical rows
- **Upstream:** M-F1b · CAP-007 · QA-008.
- **Acceptance:** Given the record, when it is read, then regenerable current rows are separate from historical rows. A historical number that cannot regenerate stays explicitly historical and non-counted.
- **Negative/error:** Given a historical figure copied into a current row, or a current row labelled as the frozen 26-case matrix, when review runs, then the record fails.

### REQ-004 — Three historical objects stay separate
- **Upstream:** M-F1b · CAP-007 · QA-008.
- **Acceptance:** Given the Phase-3 fused baseline record, the frozen 26-case matrix, and the Phase-3 millisecond table, when the record is published, then each is identified separately. No row merges any two of them. Table 2 is not retconned.
- **Negative/error:** Given a merged row or a changed meaning of a historical row, when review runs, then the record fails.

### REQ-005 — Exactness before a claim-bearing timing row
- **Upstream:** M-F1b · CAP-004 · QA-001, QA-008.
- **Acceptance:** Given a timing row offered as claim-bearing, when it is checked, then it meets the already accepted QA-001 / ADR-F1A-002 tolerances against the sequential oracle. Where an Aer comparison is used, it meets the M-F5a external-reference wording: at most 1.2e-16 versus the sequential reference on width-4 data, and at most 5e-16 versus Qiskit Aer. Those tolerances are not loosened. Aer 0.17.2 is historical context for what that wording was measured against. If Aer is used again, pin released 0.18.2. Do not make 0.17.2 the required pin for a new comparison.
- **Negative/error:** Given a widened tolerance used so that a timing row counts, or a new comparison that requires Aer 0.17.2 as its pin, when review runs, then the row is not claim-bearing under this baseline.

### REQ-006 — Reporting floor, fusion settings, and partition budget
- **Upstream:** M-F1b · CAP-007 · QA-008.
- **Acceptance:** Given a counted current row, when it is published, then it follows the community floor in `DETAILED_PLANNING_COMMITTED_TIMINGS_RECORD.md` §5 by extending the Phase-3.1 median-of-three procedure, states each baseline's fusion setting, and either pins the partition budget or reports a distribution. It never reports one timing-selected budget. Route cost is implementation cost in update-step time. It does not use the M-F5a QA-007 protocol of 50 warm-up and 1000 counted calls.
- **Negative/error:** Given a ratio without absolute times, a single-run number, a Best-of-N figure, a timing-selected budget, a route cost labelled as kernel time, or that QA-007 call count used as this record's protocol, when review runs, then the row is not accepted.

## 3. Always, ask first, never

- **Always:** stay on `feature/dm-perf-tuning`; keep NARROW; keep no-silent-fallback as the exactness routing contract, which is not a transparent hardware memory fallback.
- **Outcome versus methodology:** `ROADMAP.md` M-F1b and the 2026-10-04 roadmap review state the product outcome. The 9 November steering applies that outcome and adds methodology.
- The 9 November steering wins over the 8 November landscape notes where a planning choice is needed.
- **Ask first, later:** freezing or changing a product-owner bar; expanding or shrinking the case list; changing the frozen sampling protocol after trials start.
- **Decided by ALIGN WITH EDITS (2026-11-09), not left open:** no product-owner bar is frozen; the case list stays the existing surface; no external engine is added as a speed baseline; sampling extends Phase-3.1 median-of-three and does not adopt the M-F5a QA-007 call counts; the older 10-qubit sentence is not an M-F1b result; no Demo, paper, or supervisor wording is authorized now.
- **Never:** present the record as workload acceleration or as a fusion win against an unfused baseline; retcon Table 2; mix historical and current rows; loosen exactness tolerances; select a partition budget by timing and report only that value; start M-F2, kernel-first work, or the next milestone; push, open a pull request, or cut a new branch.

## 4. Non-claims

Workload acceleration stays OPEN. Kernel-first stays unselected. The 17/9/0 disclosure wording stays held. Small-width density-matrix fusion often not paying is context for the frozen 0-of-26 record, not a new claim. Superoperator-level noisy fusion in dense density-matrix simulation is established engine practice (TANQ-Sim, Qiskit Aer, NWQ-Sim, JAQSI). This milestone's contribution is not fusion as such. No EXACT_MATCH is claimed.

### Change log
- **v0.1 (2026-11-09):** draft from the 9 Nov steering, for Research Manager ALIGN. Not an implementation start.
- **v0.2 (2026-11-09):** applies ALIGN WITH EDITS. Not an implementation start. Not a product-owner freeze.
- **2026-11-09, v0.2 §11.5 correction:** the runner is the Phase-3.1 counted-matrix validator for the 26 identifiers. `validation_pipeline.py` is not the runner. Regeneration is not authorized.
