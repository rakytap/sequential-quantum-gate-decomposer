# Pre-implementation completion checklist — M-F1b `committed-timings-record`
> **Status:** Step 1 draft v0.2, ALIGN WITH EDITS (2026-11-09) · **Verdict:** not implementation-ready ·
> **Milestone:** M-F1b `committed-timings-record` ·
> **Owner skill:** `spec-driven-development` Step 1 ·
> **Inputs:** `INITIAL_REQUIREMENTS.md` v0.2, `DETAILED_PLANNING_COMMITTED_TIMINGS_RECORD.md` ·
> **Traces:** REQ-001…REQ-006 · CAP-004, CAP-007 · QA-008 ·
> **Boundary:** planning only. No `task-1/`. No Step 4a. No product code. No push. No pull request ·
> **Baseline:** `35ba31dad57f80aecd93fb9067a2b9f575f92b62`

## 1. Readiness

**Verdict: not implementation-ready.** v0.2 is the aligned Step-1 baseline. Tech Lead still consults Research Manager before engineering leaves planning. No slice is opened. Step 4a is not opened.

The code-ready gate is not met. There is no mini-spec, no delivery story, and no engineering task.

## 2. Gaps

| Id | Gap | Closure | Owner | State |
|----|-----|---------|-------|-------|
| G-01 | Product-owner bar | ALIGN WITH EDITS 2026-11-09 | Research Manager | **closed — no freeze.** No product-owner bar is frozen by this ALIGN. The community reporting floor, OR-MF1B-MF2-001, and the already accepted exactness tolerances stay in force as methodology and as previously accepted bars. They are not a new freeze |
| G-02 | Case list | ALIGN WITH EDITS 2026-11-09 | Research Manager | **closed.** The case list stays the existing Phase-3.1 / post-M-F5a surface. Expanding or shrinking later remains Ask-first |
| G-03 | External engine as a speed baseline | ALIGN WITH EDITS 2026-11-09 | Research Manager | **closed.** No external engine is added. Aer may appear only as an already planned exactness reference |
| G-04 | Sampling extension base | ALIGN WITH EDITS 2026-11-09 | Research Manager | **closed.** Extend the Phase-3.1 median-of-three procedure in the current `performance_evidence` scripts until the community floor is met. Carry over M-F5a provenance hygiene. Do not use the M-F5a QA-007 protocol of 50 warm-up and 1000 counted calls. After trials start, changing the frozen sampling protocol remains Ask-first |
| G-05 | 10-qubit full-dimension apply sentence | ALIGN WITH EDITS 2026-11-09 | Research Manager | **closed.** Do not requote it as an M-F1b result. If a historical annotation already contains it, leave it historical. It describes only the shipped full-dimension apply at 10 qubits |
| G-06 | Demo, paper, or supervisor wording | after close, under the usual authorization | Research Manager | **open — later.** No such wording is authorized now |
| G-07 | `TECH_STACK.md` lane | only if a lane is added, at a later close | SDD at close | **open — not edited now** |
| G-08 | `ROADMAP.md` hold note | a later roadmap revalidation, not this file | `create-product-roadmap` | **open — this draft does not promote M-F1b** |

## 3. Held on purpose

- Kernel-first stays unselected.
- 17/9/0 disclosure wording stays held.
- Workload acceleration stays OPEN.
- NARROW stands. No EXACT_MATCH.
- No slice directory is created in this step.

## 4. Go / no-go

**No-go** for implementation, for Step 4a, for a new speedup experiment, for M-F2, and for a push or a pull request.

Further SDD planning may continue against v0.2. Tech Lead still consults Research Manager before engineering leaves planning.
