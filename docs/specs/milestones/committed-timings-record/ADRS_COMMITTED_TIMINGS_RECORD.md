# ADRs — M-F1b `committed-timings-record`
> **Status:** Step 1 draft v0.2 · no architecture ADR accepted ·
> **Milestone:** M-F1b `committed-timings-record` ·
> **Owner skill:** `spec-driven-development` Step 1 ·
> **Scope:** ALIGN WITH EDITS decisions, 2026-11-09. Not accepted architecture ADRs ·
> **ALIGN:** `2026-11-09-mf1b-sdd-align.md`. Not a product-owner freeze ·
> **Traces:** CAP-004, CAP-007 · QA-008 ·

## 1. No architecture ADR

Step 1 accepts no architecture ADR. Accepted exactness stays where it already is: ADR-F1A-002 in `milestones/exactness-reconfirmation/ADRS_EXACTNESS_RECONFIRMATION.md`. M-F1b does not amend it.

The rows below are Research Manager decisions for this milestone, dated 2026-11-09. They are not ADR-MF1B ids.

## 2. ALIGN decisions (2026-11-09)

| Id | Decision |
|----|----------|
| C1 | No product-owner bar is frozen by this ALIGN. The community reporting floor, OR-MF1B-MF2-001, and the already accepted exactness tolerances (QA-001 / ADR-F1A-002, plus the M-F5a external-reference wording where Aer is used) stay in force as methodology and as previously accepted bars. They are not a new freeze. Freezing or changing a product-owner bar later remains Ask-first. |
| C2 | The case list stays the existing Phase-3.1 / post-M-F5a surface. Do not expand or shrink it. Expanding or shrinking later remains Ask-first. |
| C3 | No external engine is added as a new speed baseline. Aer may appear only as an already planned exactness reference, with the released 0.18.2 pin and the fusion-setting rules in the plan. |
| C4 | Extend the existing Phase-3.1 median-of-three procedure, as recorded in the current `performance_evidence` scripts, until every counted current row meets the community floor. Carry over M-F5a provenance hygiene. Do not replace this timing record with the M-F5a QA-007 protocol of 50 warm-up and 1000 counted calls. After trials start, changing the frozen sampling protocol remains Ask-first. |
| C5 | Do not requote the older "about 95 ms per two-qubit term versus about 15 ms per sequential operation" sentence as an M-F1b result. If an existing historical annotation already contains it, leave that annotation historical. It describes only the shipped full-dimension apply at 10 qubits. Do not promote it to a counted current row. |
| C6 | No Demo, paper, or supervisor wording is authorized now (checklist G-06). Claim text for a Demo package comes after close, under the usual authorization. |
