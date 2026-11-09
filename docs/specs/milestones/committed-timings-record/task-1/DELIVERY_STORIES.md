# Delivery story — M-F1b slice 1
> **Status:** Step 1 document · not code-ready · Step 2 HELD ·
> **Slice:** M-F1b `committed-timings-record` task-1 ·
> **Milestone:** M-F1b (P-E2) ·
> **Scope:** one behavioral outcome · additive timings record · regeneration not authorized ·
> **Protocol:** `docs/specs/milestones/committed-timings-record/LATER_REGENERATION_MINI_SPEC.md` ·
> sha256 `cfc38a3d45622c29d1f6c6644fe18aca5aacaf88e7e1e00664785d00268162f3` ·
> **Traces:** REQ-001, REQ-002, REQ-003, REQ-004, REQ-005, REQ-006 · CAP-004, CAP-007 · QA-008 ·
> **Contract:** `TASK_1_MINI_SPEC.md` ·

## DS-1 — An additive timings record on the current stack

**Stakeholder / system value**
- Commits Phase-3.1 per-case timings on the post-interop, post-rebase stack, with provenance, and keeps historical objects separate. Current regenerable count is 0 until a later authorized regeneration.

**Given / When / Then**
- Given HEAD `35ba31dad57f80aecd93fb9067a2b9f575f92b62`, the packaged protocol above, and the explicit budgets `span_budget_q2`, `span_budget_q3`, and `span_budget_q4`
- When a later authorized regeneration records the 26 identifiers
- Then each counted current row names the budget it used, the REQ-002 provenance fields, each baseline's fusion setting, and a passing QA-001 / ADR-F1A-002 check against the sequential oracle
- And sequential, Phase-3 fused, and hybrid stay route columns on those same 26 identifiers
- Given a call that omits the explicit budget
- When existing callers run
- Then they keep today's `_selected_partition_qubits()` behaviour and add no extra warm-up sample, so historical outputs do not change
- Given a budget outside that recorded family, a copied historical number, or a merged historical object
- When review runs
- Then the row is not a counted current row

**Authority**
- `ROADMAP.md` M-F1b and the 2026-10-04 roadmap review state the product outcome.
- The 9 November steering applies that outcome and adds methodology.
- The 9 November steering wins over the 8 November landscape notes where a planning choice is needed.

**Scope**
- In: additive record; family of three recorded budgets; 26 identifiers; provenance; exactness; separate history.
- Out: new speedup experiments; a workload-acceleration claim; any at-least-1.2× sentence; kernel-first; a 17/9/0 retcon; M-F2, M-F-CE, M-F3, M-F4; AVX, GPU, M-F5b; VQA; a new branch, a pull request, or a push.
- Ask first, later: freezing or changing a product-owner bar; expanding or shrinking the case list; changing the frozen sampling protocol after trials start.

**Acceptance signals**
- Default path unchanged and produces no extra warm-up sample; explicit q2, q3, and q4 recorded per row; a budget outside the family errors; each budget has exactly the 26 identifiers.
- No speedup claim. Route cost is update-step time. The older about-95 ms versus about-15 ms sentence is not an M-F1b result (ALIGN C5).

**Traceability**
- Initial requirements: REQ-001, REQ-002, REQ-003, REQ-004, REQ-005, REQ-006
- Capability / quality attribute: CAP-004, CAP-007 · QA-008 · exactness also QA-001
- Milestone planning: goals G1–G5 in `DETAILED_PLANNING_COMMITTED_TIMINGS_RECORD.md`
- Protocol: `LATER_REGENERATION_MINI_SPEC.md` at the hash above
