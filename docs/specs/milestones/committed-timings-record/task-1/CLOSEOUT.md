# M-F1b slice 1 closeout — committed timings record
> **Status:** shipped · **Date:** 2026-11-09 · **Work package:** task-1 ·
> **Scope:** 26 identifiers × 3 budgets × 3 routes; counted bundles and record doc ·
> **C1:** `3a618f22047b1a5cbf6d9e3e75c780c944eca3a7` ·
> **C2:** `d2a13fe95d53014d8d21fa76355c8f7a873ab10e` ·
> **C3:** `c55530694d80d9fa95e9cbf27da7f97bc7f12e69` · **C4:** `848032cef43af7081758b7923cab396e4b782be7` ·
> **No push/PR**

## Summary

This closeout records the local commit chain through C3 and the three counted
`phase31_counted_matrix_bundle.json` files at `span_budget_q2`, `span_budget_q3`, and
`span_budget_q4`. Tabular rows live in `docs/specs/milestones/committed-timings-record/COMMITTED_TIMINGS_RECORD.md`. This file does not authorize push, a pull request, or
speedup wording.

## Commit chain

| Role | SHA |
|------|-----|
| C1 — implementation and tests | `3a618f22047b1a5cbf6d9e3e75c780c944eca3a7` |
| C2 — planning artifacts | `d2a13fe95d53014d8d21fa76355c8f7a873ab10e` |
| C3 — counted bundles and `COMMITTED_TIMINGS_RECORD.md` | `c55530694d80d9fa95e9cbf27da7f97bc7f12e69` |

## Counted bundles

| Budget | Repo path | SHA-256 (file) | Git blob (C3) |
|--------|-----------|----------------|---------------|
| `span_budget_q2` | `benchmarks/density_matrix/artifacts/performance_evidence/phase31_counted_matrix/span_budget_q2/phase31_counted_matrix_bundle.json` | `c2dc5b3e94886bb56dba0a6b4a66dadc247eebd98d62b49208aeb37eeb7000eb` | `592faa2851b2ef0db79eac828c60ce211aeb5b78` |
| `span_budget_q3` | `benchmarks/density_matrix/artifacts/performance_evidence/phase31_counted_matrix/span_budget_q3/phase31_counted_matrix_bundle.json` | `850f96231fb09e6e221b4aaea74ec683ef082701c4b248336bfff28d6993c2b5` | `b5420a8823c1be7c7101ae2ab080df0d41e8cdcc` |
| `span_budget_q4` | `benchmarks/density_matrix/artifacts/performance_evidence/phase31_counted_matrix/span_budget_q4/phase31_counted_matrix_bundle.json` | `1bd0ef2136b5271fdc0b7cc093a6e00a056f257aefc62f41064172af49d302e3` | `195a3beab673f54bc908e0f020f331a9bccdfcc2` |

Record pointer: `docs/specs/milestones/committed-timings-record/COMMITTED_TIMINGS_RECORD.md` (committed at C3).

## Stop-rule history

The original post-hoc **10× planning-envelope check** in `ENGINEERING_TASKS.md` §(f) is a
wall-clock planning envelope, not a validity or correctness criterion for counted rows.

During the first q2-only regeneration session, hybrid per-repeat timings on twelve dense
identifiers exceeded that planning envelope. The run **stopped** under that rule before q3
and q4; q2 rows were retained. Those twelve q2 dense hybrid rows passed QA-001 / ADR-F1A-002
exactness and provenance checks (`qa001_pass` true; counted-bundle `revision_dirty` false on
the committed q2 bundle). They remain in the counted `span_budget_q2` bundle and in
`COMMITTED_TIMINGS_RECORD.md`.

Counted `span_budget_q3` and `span_budget_q4` were regenerated later under the RM-approved
planning check (twice the q2 per-repeat maximum per identifier and route, plus the 3600 s
watchdog), not as a validity criterion, with the unmodified CLI
(`phase31_counted_matrix_validation.py`).

## Non-counted pilot

A guarded q3/q4 run on 2026-11-09 14:15–14:32 CET used an in-process timing wrapper;
`revision_dirty` was true on pilot rows. Counted rows list `host` `dfe1.elte.hu`. **rocky** is the team's name for the
rocky-squander worker on host `dfe1.elte.hu`. On the shared
assistant box, `/workspace/phd/kb/briefs/2026-11-09-mf1b-regen-q34-PILOT/` holds three
report files (`AGENT_FINAL_REPORT.md`, `PILOT_README.md`, `Q2_Q3_Q4_TABLE.md`) and no
pilot bundles; sha256 values are in `COMMITTED_TIMINGS_RECORD.md`. On `dfe1.elte.hu`,
non-durable `/tmp/mf1b-regen-q34-20261109/` pilot bundles and helper files are listed there
by sha256. The pilot remains non-counted and is not part of the counted record.

## Acceptance verdicts

| Signal | Verdict | Evidence |
|--------|---------|----------|
| REQ-001 / ET-1 row coverage | recorded | Each counted bundle: 26 identifiers × 3 routes for one budget; total 26 × 3 budgets × 3 routes = 234 rows in `COMMITTED_TIMINGS_RECORD.md` |
| QA-001 per row | recorded | `qa001_pass` true on all counted rows in the three bundles at C3 |
| Provenance hygiene | recorded | `revision_dirty` false on counted rows in the three bundles at C3 |
| Additive budget input (C1) | recorded | `tests/partitioning/evidence/test_mf1b_partition_budget_input.py` in C1 |

## Validation

```bash
bash .cursor/skills/spec-driven-development/scripts/specs_check.sh
bash .cursor/skills/spec-driven-development/scripts/specs_check.sh --strict
```

Both modes at closeout write: 0 errors, 0 warnings (`SLICE_MISSING_CLOSEOUT` absent).

## Open follow-ups (not done)

| Id | Item | Status |
|----|------|--------|
| Reviewer N3 | Wire QA-001 into bundle status and exit code | open |
| Reviewer N2 | Tighten the q4-leak test | open |
| — | `mf5a_interop` marker note | open |

## Evidence commands (reproduce)

```bash
bash .cursor/skills/spec-driven-development/scripts/specs_check.sh
bash .cursor/skills/spec-driven-development/scripts/specs_check.sh --strict
```
