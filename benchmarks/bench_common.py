"""Shared helpers for FA-2 / FA-5 3D solver benchmarks and sci-ledger indexing."""
from __future__ import annotations

import os

for _env_key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_env_key, "4")

import hashlib
import json
import resource
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any, Callable

import numpy as np
import scipy
from scipy.sparse.linalg import gmres

FA_LEAN_ROOT = Path(__file__).resolve().parents[1]
DTHB_ROOT = (Path(__file__).resolve().parent / "external_dthb_sim")
_LOCAL_DTHB = FA_LEAN_ROOT / "external_dthb_sim"
SCI_LEDGER_ROOT = Path("/dev/null/sci-ledger")

for _p in (DTHB_ROOT, _LOCAL_DTHB, SCI_LEDGER_ROOT):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

try:
    from sci_ledger.fingerprint import compute_run_key, file_sha256, git_provenance  # noqa: E402
    from sci_ledger.store import default_store_root, record_run, utc_now_iso  # noqa: E402
except ModuleNotFoundError:
    compute_run_key = None  # type: ignore[assignment]
    file_sha256 = None  # type: ignore[assignment]
    git_provenance = None  # type: ignore[assignment]
    default_store_root = None  # type: ignore[assignment]
    record_run = None  # type: ignore[assignment]
    utc_now_iso = None  # type: ignore[assignment]


def rss_mib() -> float:
    """Return current process high-water resident set size in MiB."""
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def timed_traced_call(fn: Callable[[], Any]) -> tuple[Any, float, float]:
    """Run ``fn`` and return ``(result, elapsed_sec, traced_peak_mib)``."""
    tracemalloc.start()
    t0 = time.perf_counter()
    try:
        res = fn()
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        elapsed = time.perf_counter() - t0
        tracemalloc.stop()
    return res, float(elapsed), float(peak_bytes) / (1024.0 * 1024.0)


def solve_gmres_counted(
    lin_op,
    rhs: np.ndarray,
    precond=None,
    rtol: float = 1e-8,
    maxiter: int = 250,
    restart: int = 200,
) -> tuple[np.ndarray, int, int, float]:
    """Run SciPy GMRES counting exact iterations and returning (x, iters, info, rel_res)."""
    residuals: list[float] = []

    def _cb(pr_norm: float) -> None:
        residuals.append(float(pr_norm))

    actual_restart = min(restart, max(1, len(rhs)), maxiter)
    outer_maxiter = max(1, (maxiter + actual_restart - 1) // actual_restart)
    x, info = gmres(
        lin_op,
        rhs,
        M=precond,
        rtol=rtol,
        atol=0.0,
        restart=actual_restart,
        maxiter=outer_maxiter,
        callback=_cb,
        callback_type="pr_norm",
    )
    rhs_norm = max(float(np.linalg.norm(rhs)), 1e-30)
    true_res = float(np.linalg.norm(lin_op @ x - rhs)) / rhs_norm
    return x, len(residuals), int(info), true_res


def write_and_record_benchmark(
    *,
    result_path: Path,
    payload: dict[str, Any],
    study_id: str,
    case_id: str,
    script_path: Path,
    params: dict[str, Any],
    metrics: dict[str, Any],
    notes: str,
) -> dict[str, Any]:
    """Write benchmark JSON artifact and record an immutable run in sci-ledger."""
    if compute_run_key is None or record_run is None:
        raise RuntimeError("sci_ledger is required unless running with --dry-run")
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    prov = git_provenance(FA_LEAN_ROOT, repo_name="fa-lean")
    dthb_prov = git_provenance(DTHB_ROOT, repo_name="dthb-iga")
    input_hashes = {
        "script_sha256": file_sha256(script_path),
        "result_sha256": file_sha256(result_path),
        "dthb_git_commit": dthb_prov["git_commit"],
        "dthb_is_dirty": str(dthb_prov["is_dirty"]).lower(),
    }
    env_fingerprint = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS", ""),
        "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS", ""),
    }
    run_key = compute_run_key(
        repo=prov["repo"],
        git_commit=prov["git_commit"],
        dirty_patch_hash=prov["dirty_patch_hash"],
        case_id=case_id,
        params=params,
        input_hashes=input_hashes,
        env_fingerprint=env_fingerprint,
    )
    manifest = {
        "run_key": run_key,
        "project": "fa-lean-benchmarks",
        "study_id": study_id,
        "case_id": case_id,
        "repo": prov["repo"],
        "git_commit": prov["git_commit"],
        "is_dirty": prov["is_dirty"],
        "dirty_patch_hash": prov["dirty_patch_hash"],
        "params": params,
        "input_hashes": input_hashes,
        "env_fingerprint": env_fingerprint,
        "metrics": metrics,
        "validity": "valid",
        "notes": notes,
        "created_at": utc_now_iso(),
        "artifact_digest": hashlib.sha256(result_path.read_bytes()).hexdigest(),
    }
    try:
        rec = record_run(
            SCI_LEDGER_ROOT,
            default_store_root(),
            manifest,
            artifact_files={result_path.name: result_path},
        )
    except Exception as exc:
        short_key_fallback = run_key[:16]
        manifest_fallback = SCI_LEDGER_ROOT / "runs" / "fa-lean-benchmarks" / f"{short_key_fallback}.json"
        if not manifest_fallback.is_file():
            raise
        print(f"[sci-ledger warning] global index rebuild skipped ({exc}); run manifest saved at {manifest_fallback}")
        rec = json.loads(manifest_fallback.read_text(encoding="utf-8"))
    short_key = rec.get("short_key", rec["run_key"][:16])
    manifest_path = SCI_LEDGER_ROOT / "runs" / "fa-lean-benchmarks" / f"{short_key}.json"
    return {
        "run_key": rec["run_key"],
        "short_key": short_key,
        "manifest_path": str(manifest_path),
        "store_dir": str(rec.get("store_dir", "")),
        "is_dirty": prov["is_dirty"],
        "git_commit": prov["git_commit"],
    }
