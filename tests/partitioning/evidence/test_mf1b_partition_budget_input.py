"""M-F1b ET-1: additive recorded partition-budget input on the Phase 3.1 counted matrix."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
import sys
from typing import Any
from unittest.mock import patch

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.density_matrix.correctness_evidence.common import build_selected_candidate
from benchmarks.density_matrix.correctness_evidence.mf1a_q4_baseline_validation import (
    MF1A_QA001_LAMBDA_MIN_FLOOR,
    MF1A_QA001_MATRIX_TOL,
)
from benchmarks.density_matrix.performance_evidence.case_selection import (
    _selected_partition_qubits,
    build_phase31_counted_performance_case_contexts,
    build_phase31_counted_performance_case_contexts_for_recorded_budget,
    build_phase31_counted_performance_inventory_cases,
    build_phase31_performance_inventory_cases,
)
from benchmarks.density_matrix.performance_evidence.common import (
    RECORDED_PARTITION_BUDGET_IDS,
    RECORDED_PARTITION_BUDGET_MAX_QUBITS,
    REQ002_PROVENANCE_KEYS,
    build_recorded_partition_budget_candidate,
    collect_mf1b_req002_environment,
    validate_recorded_partition_budget_input,
)
from benchmarks.density_matrix.performance_evidence.phase31_counted_matrix_validation import (
    build_artifact_bundle,
    build_cases,
)
from benchmarks.density_matrix.performance_evidence.records import (
    _measure_phase31_hybrid_timings,
    build_phase31_counted_performance_record,
    build_phase31_counted_performance_record_for_recorded_budget,
)


def _git_head() -> str:
    return subprocess.run(
        ("git", "rev-parse", "HEAD"),
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _assert_budget_identity(record: dict[str, Any], budget_id: str) -> None:
    expected_q = RECORDED_PARTITION_BUDGET_MAX_QUBITS[budget_id]
    assert record["recorded_partition_budget_input"] == budget_id
    assert record["candidate_id"] == budget_id
    assert record["planner_calibration_selected_candidate_id"] == budget_id
    assert record["max_partition_qubits"] == expected_q
    assert record["planner_settings"]["max_partition_qubits"] == expected_q
    assert record["planner_variant"] == f"max_partition_qubits_{expected_q}"
    if budget_id in {"span_budget_q2", "span_budget_q3"}:
        blob = json.dumps(record, sort_keys=True, default=str)
        assert "span_budget_q4" not in blob
        assert "max_partition_qubits_4" not in blob


def _walk_values(value: Any) -> list[Any]:
    if isinstance(value, dict):
        items: list[Any] = []
        for nested in value.values():
            items.extend(_walk_values(nested))
        return items
    if isinstance(value, (list, tuple)):
        items = []
        for nested in value:
            items.extend(_walk_values(nested))
        return items
    return [value]


def _assert_no_q4_leak(record: dict[str, Any], budget_id: str) -> None:
    if budget_id == "span_budget_q4":
        return
    for value in _walk_values(record):
        if value == "span_budget_q4":
            raise AssertionError("span_budget_q4 leaked into explicit row")
        if value == 4 and budget_id != "span_budget_q4":
            # integer 4 is allowed only when explicitly the width field unrelated — skip generic 4
            continue
        if isinstance(value, str) and "max_partition_qubits_4" in value:
            raise AssertionError("max_partition_qubits_4 leaked into explicit row")


def _assert_req002_provenance(provenance: dict[str, Any], budget_id: str) -> None:
    for key in REQ002_PROVENANCE_KEYS:
        assert key in provenance
    assert provenance["revision"] == _git_head()
    assert provenance["host"] not in {"", "unknown"}
    assert provenance["cpu_model"] not in {"", "unknown"}
    compiler = provenance["compiler_and_flags"]
    assert isinstance(compiler, dict)
    assert compiler.get("version_line") not in {None, "unknown"}
    affinity = provenance["threading_and_affinity"]
    assert "affinity_cpus" in affinity
    assert affinity.get("thread_env") is not None
    assert provenance["partition_budget_policy"] == budget_id


def _assert_qa001_block(qa001: dict[str, Any]) -> None:
    assert "qa001_exactness_pass" in qa001
    for route_key in (
        "phase3_fused_against_sequential_oracle",
        "phase31_hybrid_against_sequential_oracle",
    ):
        route = qa001[route_key]
        assert route["lambda_min"] is not None
        assert route["eigensolver_pass"] is True
        assert route["finite_entries_pass"] is True
        assert route["finite_residuals_pass"] is True
        assert route["finite_eigenvalues_pass"] is True
        assert route["frobenius_norm_diff"] <= MF1A_QA001_MATRIX_TOL
        assert route["max_abs_diff"] <= MF1A_QA001_MATRIX_TOL
        assert route["trace_abs_deviation"] <= MF1A_QA001_MATRIX_TOL
        assert route["lambda_min"] >= MF1A_QA001_LAMBDA_MIN_FLOOR


def _assert_req006_fusion(block: dict[str, Any], budget_id: str) -> None:
    sequential = block["sequential"]
    fused = block["phase3_fused"]
    hybrid = block["phase31_hybrid"]
    expected_q = RECORDED_PARTITION_BUDGET_MAX_QUBITS[budget_id]
    assert sequential["fusion_enabled"] is False
    assert sequential["actual_fused_execution"] is False
    assert sequential["aer_used"] is False
    assert fused["aer_used"] is False
    assert hybrid["aer_used"] is False
    assert fused["fusion_enabled"] == fused["actual_fused_execution"]
    assert hybrid["fusion_enabled"] == hybrid["actual_fused_execution"]
    assert isinstance(fused["fused_region_count"], int)
    assert isinstance(fused["fused_gate_count"], int)
    assert fused["partition_budget_qubits"] == expected_q
    assert hybrid["partition_budget_qubits"] == expected_q
    assert "runtime_path" in fused
    assert fused["runtime_path"] != "partitioned_density"


def test_mf1b_default_budget_matches_selected_path():
    selected = build_selected_candidate()
    inventory = build_phase31_counted_performance_inventory_cases()
    assert len(inventory) == 26
    assert all(
        case["max_partition_qubits"] == selected["max_partition_qubits"] for case in inventory
    )
    assert _selected_partition_qubits() == selected["max_partition_qubits"]
    assert all("recorded_partition_budget_input" not in case for case in inventory)

    context = build_phase31_counted_performance_case_contexts()[0]
    warmup_calls: list[bool] = []

    def _spy_measure(case_context, *, apply_untimed_warmup: bool = False):
        warmup_calls.append(apply_untimed_warmup)
        return _measure_phase31_hybrid_timings(
            case_context, apply_untimed_warmup=apply_untimed_warmup
        )

    with patch(
        "benchmarks.density_matrix.performance_evidence.records._measure_phase31_hybrid_timings",
        side_effect=_spy_measure,
    ):
        record = build_phase31_counted_performance_record(context)

    assert warmup_calls == [False]
    assert "recorded_partition_budget_input" not in record
    assert "req002_provenance" not in record
    assert "qa001_exactness" not in record
    assert record["max_partition_qubits"] == selected["max_partition_qubits"]
    assert record["case_name"] == context.metadata["case_name"]


def test_mf1b_req002_environment_collects_identity():
    env = collect_mf1b_req002_environment()
    assert env["revision"] == _git_head()
    assert env["host"] not in {"", "unknown"}
    assert env["cpu_model"] not in {"", "unknown"}
    assert env["cpu_logical_count"] > 0
    assert env["threading_and_affinity"]["affinity_cpus"] is not None


def test_mf1b_explicit_q2_q3_q4_recorded_per_row():
    for budget_id in RECORDED_PARTITION_BUDGET_IDS:
        contexts = build_phase31_counted_performance_case_contexts_for_recorded_budget(budget_id)
        assert len(contexts) == 26
        assert all(ctx.metadata["recorded_partition_budget_input"] == budget_id for ctx in contexts)

        context = contexts[0]
        warmup_calls: list[bool] = []

        def _spy_measure(case_context, *, apply_untimed_warmup: bool = False):
            warmup_calls.append(apply_untimed_warmup)
            return _measure_phase31_hybrid_timings(
                case_context, apply_untimed_warmup=apply_untimed_warmup
            )

        with patch(
            "benchmarks.density_matrix.performance_evidence.records._measure_phase31_hybrid_timings",
            side_effect=_spy_measure,
        ):
            record = build_phase31_counted_performance_record_for_recorded_budget(
                context, budget_id
            )

        assert warmup_calls == [True]
        _assert_budget_identity(record, budget_id)
        _assert_no_q4_leak(record, budget_id)
        assert record["untimed_warmup_applied"] is True
        _assert_req002_provenance(record["req002_provenance"], budget_id)
        _assert_qa001_block(record["qa001_exactness"])
        _assert_req006_fusion(record["req006_baseline_fusion_settings"], budget_id)

        bundle = build_artifact_bundle(
            [record],
            recorded_partition_budget_input=budget_id,
        )
        assert bundle["recorded_partition_budget_input"] == budget_id
        header = bundle["selected_candidate"]
        assert header["candidate_id"] == budget_id
        assert header["max_partition_qubits"] == RECORDED_PARTITION_BUDGET_MAX_QUBITS[budget_id]
        if budget_id in {"span_budget_q2", "span_budget_q3"}:
            header_blob = json.dumps(header)
            assert "span_budget_q4" not in header_blob


@pytest.mark.parametrize("budget_id", ("span_budget_q2", "span_budget_q3"))
def test_mf1b_explicit_q2_q3_bundle_header_matches_budget(budget_id: str):
    candidate = build_recorded_partition_budget_candidate(budget_id)
    assert candidate["candidate_id"] == budget_id
    assert candidate["max_partition_qubits"] == RECORDED_PARTITION_BUDGET_MAX_QUBITS[budget_id]


def test_mf1b_rejects_budget_outside_recorded_family():
    with pytest.raises(ValueError, match="recorded partition budget"):
        validate_recorded_partition_budget_input("span_budget_q5")
    with pytest.raises(ValueError, match="recorded partition budget"):
        validate_recorded_partition_budget_input("selected_candidate")
    with pytest.raises(ValueError, match="recorded partition budget"):
        build_phase31_counted_performance_case_contexts_for_recorded_budget("span_budget_q1")
    with pytest.raises(ValueError, match="recorded partition budget"):
        build_cases(recorded_partition_budget_input="not_a_budget")


def test_mf1b_each_budget_has_exactly_the_26():
    reference_ids = [case["case_name"] for case in build_phase31_performance_inventory_cases()]
    assert len(reference_ids) == 26
    for budget_id in RECORDED_PARTITION_BUDGET_IDS:
        contexts = build_phase31_counted_performance_case_contexts_for_recorded_budget(budget_id)
        assert len(contexts) == 26
        assert [ctx.metadata["case_name"] for ctx in contexts] == reference_ids
