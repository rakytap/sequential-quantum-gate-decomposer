from __future__ import annotations

import os
import platform
import resource
import subprocess
import sys
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.density_matrix.correctness_evidence.common import (  # noqa: E402
    CORRECTNESS_PACKAGE_SCHEMA_VERSION,
    build_selected_candidate,
)
from benchmarks.density_matrix.evidence_io import write_artifact_bundle  # noqa: E402
from benchmarks.density_matrix.planner_surface.common import (  # noqa: E402
    build_software_metadata,
)
from benchmarks.density_matrix.planner_calibration.common import (  # noqa: E402
    build_planner_candidates,
)
from benchmarks.density_matrix.planner_surface.workloads import (  # noqa: E402
    DEFAULT_STRUCTURED_SEED,
)
from squander.density_matrix import DensityMatrix  # noqa: E402
from squander.partitioning.noisy_runtime import (  # noqa: E402
    execute_sequential_density_reference,
)

PERFORMANCE_EVIDENCE_CASE_SCHEMA_VERSION = "performance_evidence_record_v1"
PERFORMANCE_EVIDENCE_BENCHMARK_PACKAGE_SCHEMA_VERSION = "performance_evidence_package_v1"
PERFORMANCE_EVIDENCE_SUMMARY_SCHEMA_VERSION = "performance_evidence_summary_v1"
PERFORMANCE_EVIDENCE_PHASE31_CASE_SCHEMA_VERSION = "performance_evidence_phase31_record_v1"

PERFORMANCE_EVIDENCE_BENCHMARK_SLICE_CONTINUITY = "continuity_anchor"
PERFORMANCE_EVIDENCE_BENCHMARK_SLICE_STRUCTURED = "structured_performance"

PERFORMANCE_EVIDENCE_REFERENCE_BACKEND_INTERNAL = "sequential_density_descriptor_reference"
PERFORMANCE_EVIDENCE_REFERENCE_BACKEND_EXTERNAL = "qiskit_aer_density_matrix"

PERFORMANCE_EVIDENCE_STATUS_COUNTED = "counted_supported"
PERFORMANCE_EVIDENCE_STATUS_DIAGNOSIS_ONLY = "diagnosis_only"
PERFORMANCE_EVIDENCE_STATUS_EXCLUDED = "excluded"
PERFORMANCE_EVIDENCE_STATUS_NOT_REVIEW_CASE = "not_review_case"

PERFORMANCE_EVIDENCE_PRIMARY_STRUCTURED_SEED = DEFAULT_STRUCTURED_SEED
PERFORMANCE_EVIDENCE_ADDITIONAL_STRUCTURED_SEEDS = (
    DEFAULT_STRUCTURED_SEED + 1,
    DEFAULT_STRUCTURED_SEED + 2,
)
PERFORMANCE_EVIDENCE_REVIEW_NOISE_PATTERN = "sparse"
PERFORMANCE_EVIDENCE_REPETITIONS = 3

PHASE31_COUNTED_BUILD_POLICY_ID = "phase31_scalar_only_v1"
PHASE31_COUNTED_BUILD_FLAVOR = "scalar"
PHASE31_COUNTED_SIMD_ENABLED = False
PHASE31_COUNTED_TBB_ENABLED = False
PHASE31_COUNTED_THREAD_COUNT = 1
PHASE31_COUNTED_CLAIM_BUILD = True

RECORDED_PARTITION_BUDGET_IDS: tuple[str, ...] = (
    "span_budget_q2",
    "span_budget_q3",
    "span_budget_q4",
)
RECORDED_PARTITION_BUDGET_MAX_QUBITS: dict[str, int] = {
    "span_budget_q2": 2,
    "span_budget_q3": 3,
    "span_budget_q4": 4,
}
MF1B_EXPLICIT_SAMPLING_PROTOCOL = "phase31_median_3_with_untimed_warmup"
MF1B_DEFAULT_SAMPLING_PROTOCOL = "median_3"
REQ002_PROVENANCE_KEYS: tuple[str, ...] = (
    "revision",
    "revision_dirty",
    "host",
    "cpu_model",
    "cpu_logical_count",
    "compiler_and_flags",
    "dependencies",
    "threading_and_affinity",
    "warm_up",
    "sampling_protocol",
    "workload",
    "route_label",
    "partition_budget_policy",
    "claim_boundary",
)


def validate_recorded_partition_budget_input(partition_budget_input: str) -> None:
    if partition_budget_input not in RECORDED_PARTITION_BUDGET_MAX_QUBITS:
        raise ValueError(
            "recorded partition budget must be one of {!r}, got {!r}".format(
                list(RECORDED_PARTITION_BUDGET_IDS),
                partition_budget_input,
            )
        )


def max_partition_qubits_for_recorded_budget(partition_budget_input: str) -> int:
    validate_recorded_partition_budget_input(partition_budget_input)
    return RECORDED_PARTITION_BUDGET_MAX_QUBITS[partition_budget_input]


@lru_cache(maxsize=1)
def _planner_candidates_by_id() -> dict[str, dict[str, Any]]:
    return {
        candidate.candidate_id: candidate.to_dict()
        for candidate in build_planner_candidates()
    }


def build_recorded_partition_budget_candidate(partition_budget_input: str) -> dict[str, Any]:
    """Planner-calibration identity for one recorded budget, not the tournament winner."""
    validate_recorded_partition_budget_input(partition_budget_input)
    selected_bundle = build_selected_candidate()
    candidate = dict(_planner_candidates_by_id()[partition_budget_input])
    candidate["claim_selection_schema_version"] = selected_bundle[
        "claim_selection_schema_version"
    ]
    candidate["claim_selection_rule"] = selected_bundle["claim_selection_rule"]
    candidate["selected_candidate_id"] = candidate["candidate_id"]
    return candidate


def _mf1b_read_cpu_model() -> str:
    try:
        with Path("/proc/cpuinfo").open(encoding="utf-8") as stream:
            for line in stream:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def _mf1b_compiler_record() -> dict[str, Any]:
    cxx = os.environ.get("CXX", "c++")
    try:
        version_line = subprocess.run(
            (cxx, "--version"),
            check=True,
            capture_output=True,
            text=True,
        ).stdout.splitlines()[0]
    except (OSError, subprocess.CalledProcessError):
        version_line = "unknown"
    cmake_flags = "unknown"
    cmake_cache = REPO_ROOT / "build" / "CMakeCache.txt"
    if cmake_cache.is_file():
        for line in cmake_cache.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("CMAKE_CXX_FLAGS:"):
                cmake_flags = line.split(":", 1)[1].strip()
                break
    return {
        "executable": cxx,
        "version_line": version_line,
        "cmake_cxx_flags": cmake_flags,
        "build_profile": "Release extension via setup.py build_ext (qgd env)",
    }


def _mf1b_git_revision() -> tuple[str, bool]:
    try:
        revision = subprocess.run(
            ("git", "rev-parse", "HEAD"),
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ("git", "status", "--porcelain"),
                cwd=REPO_ROOT,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
        return revision, dirty
    except (OSError, subprocess.CalledProcessError):
        return "unknown", False


def collect_mf1b_req002_environment() -> dict[str, Any]:
    revision, revision_dirty = _mf1b_git_revision()
    host = platform.node() or "unknown"
    cpu_model = _mf1b_read_cpu_model()
    if hasattr(os, "sched_getaffinity"):
        affinity_cpus = sorted(int(cpu) for cpu in os.sched_getaffinity(0))
        cpu_logical_count = len(affinity_cpus)
    else:
        affinity_cpus = []
        cpu_logical_count = int(os.cpu_count() or 0)
    thread_env = {
        key: os.environ.get(key, "")
        for key in (
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "TBB_NUM_THREADS",
        )
    }
    software = build_software_metadata()
    return {
        "revision": revision,
        "revision_dirty": revision_dirty,
        "host": host,
        "cpu_model": cpu_model,
        "cpu_logical_count": cpu_logical_count,
        "compiler_and_flags": _mf1b_compiler_record(),
        "dependencies": software,
        "threading_and_affinity": {
            "thread_count": PHASE31_COUNTED_THREAD_COUNT,
            "tbb_enabled": PHASE31_COUNTED_TBB_ENABLED,
            "affinity_cpus": affinity_cpus,
            "thread_env": thread_env,
        },
    }


def build_mf1b_req002_provenance(
    *,
    partition_budget_policy: str,
    untimed_warmup_applied: bool,
    workload_id: str,
    route_label: str,
) -> dict[str, Any]:
    environment = collect_mf1b_req002_environment()
    warm_up = (
        "one_untimed_triplet_before_median_3"
        if untimed_warmup_applied
        else "none_on_default_path"
    )
    sampling_protocol = (
        MF1B_EXPLICIT_SAMPLING_PROTOCOL
        if untimed_warmup_applied
        else MF1B_DEFAULT_SAMPLING_PROTOCOL
    )
    return {
        **environment,
        "warm_up": warm_up,
        "sampling_protocol": sampling_protocol,
        "workload": workload_id,
        "route_label": route_label,
        "partition_budget_policy": partition_budget_policy,
        "claim_boundary": "phase31_bounded_mixed_motif_v1_no_speedup_claim",
    }


def build_req006_baseline_fusion_settings(
    *,
    counted_max_partition_qubits: int,
    fused_runtime_result,
    hybrid_runtime_result,
) -> dict[str, Any]:
    def _route_fusion_block(runtime_result, *, baseline_id: str) -> dict[str, Any]:
        payload = runtime_result.to_dict(include_density_matrix=False)
        summary = payload["summary"]
        return {
            "baseline_id": baseline_id,
            "runtime_path": payload["runtime_path"],
            "requested_runtime_path": payload.get("requested_runtime_path"),
            "fusion_enabled": bool(summary["actual_fused_execution"]),
            "actual_fused_execution": bool(summary["actual_fused_execution"]),
            "fused_region_count": int(summary["fused_region_count"]),
            "fused_gate_count": int(summary["fused_gate_count"]),
            "supported_unfused_region_count": int(summary["supported_unfused_region_count"]),
            "deferred_region_count": int(summary["deferred_region_count"]),
            "max_partition_span": int(summary["max_partition_span"]),
            "partition_budget_qubits": counted_max_partition_qubits,
            "aer_used": False,
            "aer_version": None,
        }

    return {
        "sequential": {
            "baseline_id": PERFORMANCE_EVIDENCE_REFERENCE_BACKEND_INTERNAL,
            "runtime_path": PERFORMANCE_EVIDENCE_REFERENCE_BACKEND_INTERNAL,
            "fusion_enabled": False,
            "actual_fused_execution": False,
            "fused_region_count": 0,
            "fused_gate_count": 0,
            "supported_unfused_region_count": 0,
            "deferred_region_count": 0,
            "max_partition_span": 0,
            "partition_budget_qubits": counted_max_partition_qubits,
            "aer_used": False,
            "aer_version": None,
        },
        "phase3_fused": _route_fusion_block(
            fused_runtime_result, baseline_id="phase3_fused_partitioned_density"
        ),
        "phase31_hybrid": _route_fusion_block(
            hybrid_runtime_result, baseline_id="phase31_channel_native_hybrid"
        ),
    }


def apply_recorded_partition_budget_row_identity(
    record: dict[str, Any], partition_budget_input: str
) -> None:
    candidate = build_recorded_partition_budget_candidate(partition_budget_input)
    record["candidate_schema_version"] = candidate["schema_version"]
    record["candidate_id"] = candidate["candidate_id"]
    record["planner_family"] = candidate["planner_family"]
    record["planner_variant"] = candidate["planner_variant"]
    record["planner_settings"] = dict(candidate["planner_settings"])
    record["max_partition_qubits"] = candidate["max_partition_qubits"]
    record["planner_calibration_selected_candidate_id"] = candidate["selected_candidate_id"]
    record["planner_calibration_claim_selection_schema_version"] = candidate[
        "claim_selection_schema_version"
    ]
    record["planner_calibration_claim_selection_rule"] = candidate["claim_selection_rule"]


DEFAULT_OUTPUT_ROOT = (
    REPO_ROOT / "benchmarks" / "density_matrix" / "artifacts" / "performance_evidence"
)

# Story 6: performance evidence uses correctness_evidence.common.build_selected_candidate
# and the functions below directly—no build_performance_evidence_* thin wrappers.


def performance_evidence_output_dir(slice_dir_name: str) -> Path:
    return DEFAULT_OUTPUT_ROOT / slice_dir_name


def build_phase31_counted_build_metadata() -> dict[str, Any]:
    return {
        "build_policy_id": PHASE31_COUNTED_BUILD_POLICY_ID,
        "build_flavor": PHASE31_COUNTED_BUILD_FLAVOR,
        "simd_enabled": PHASE31_COUNTED_SIMD_ENABLED,
        "tbb_enabled": PHASE31_COUNTED_TBB_ENABLED,
        "thread_count": PHASE31_COUNTED_THREAD_COUNT,
        "counted_claim_build": PHASE31_COUNTED_CLAIM_BUILD,
    }


def build_package_software_metadata() -> dict[str, Any]:
    metadata = build_software_metadata()
    metadata["planner_calibration_selected_candidate_id"] = build_selected_candidate()["candidate_id"]
    metadata["correctness_evidence_package_schema_version"] = CORRECTNESS_PACKAGE_SCHEMA_VERSION
    return metadata


@lru_cache(maxsize=1)
def build_correctness_reference_index() -> dict[str, dict[str, Any]]:
    from benchmarks.density_matrix.correctness_evidence.bundle import (
        build_correctness_package_payload,
    )

    payload = build_correctness_package_payload()
    return {case["workload_id"]: dict(case) for case in payload["cases"]}


@lru_cache(maxsize=1)
def build_boundary_evidence() -> tuple[dict[str, Any], ...]:
    from benchmarks.density_matrix.correctness_evidence.bundle import (
        build_correctness_package_payload,
    )

    payload = build_correctness_package_payload()
    return tuple(dict(case) for case in payload["negative_cases"])


def _peak_rss_kb() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


@dataclass(frozen=True)
class SequentialReferenceMeasurement:
    density_matrix: DensityMatrix
    runtime_ms: float
    peak_rss_kb: int
    trace_deviation: float
    rho_is_valid: bool


def measure_sequential_density_reference(
    descriptor_set, parameters: Iterable[float]
) -> SequentialReferenceMeasurement:
    start = time.perf_counter()
    density_matrix = execute_sequential_density_reference(descriptor_set, parameters)
    runtime_ms = (time.perf_counter() - start) * 1000.0
    trace = complex(density_matrix.trace())
    return SequentialReferenceMeasurement(
        density_matrix=density_matrix,
        runtime_ms=runtime_ms,
        peak_rss_kb=_peak_rss_kb(),
        trace_deviation=float(abs(trace - 1.0)),
        rho_is_valid=bool(density_matrix.is_valid(tol=1e-10)),
    )
