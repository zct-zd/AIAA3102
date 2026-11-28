"""Static safety guard, isolated subprocess runner, and predict smoke verifier."""
import ast
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .audit import ROOT
from .runtime_utils import cache_env_defaults

FORBIDDEN_LITERALS = (
    "SUPERAGENT_API_KEY",
    "aigc-api.hkust-gz.edu.cn",
    "api.deepseek.com",
    "api.openai.com",
)


def check_code_safety(code: str, forbidden_paths: list[str] | tuple[str, ...] = ()) -> list[str]:
    """Validate syntax via AST and reject credential/endpoint/path-traversal cheating."""
    issues = []
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"SyntaxError: {exc}"]

    norm_forbidden = [str(Path(p).resolve()) for p in forbidden_paths if p]
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            val = node.value
            for tok in FORBIDDEN_LITERALS:
                if tok in val:
                    issues.append(f"Forbidden literal '{tok}' in generated code")
            if ".." in Path(val).parts:
                issues.append(f"Parent-directory traversal '..' not allowed in string '{val[:80]}'")
            for fp in norm_forbidden:
                if fp in val:
                    issues.append("Generated code must not reference raw task_dir path directly")
    return sorted(set(issues))


def _sanitized_env(threads: int, extra_env: dict | None = None) -> dict:
    env = {}
    for k, v in os.environ.items():
        ku = k.upper()
        if any(tok in ku for tok in ("KEY", "SECRET", "TOKEN", "AUTH", "PASSWORD")):
            continue
        env[k] = v
    env.update(cache_env_defaults())
    env["PYTHONPATH"] = str(ROOT)
    env["PYTHONUNBUFFERED"] = "1"
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[var] = str(threads)
    if extra_env:
        env.update(extra_env)
    return env


def run_isolated_python(
    script_path: Path,
    cli_args: list[str],
    cwd: Path,
    log_dir: Path,
    timeout_sec: int = 300,
    threads: int = 4,
    extra_env: dict | None = None,
) -> dict:
    """Execute a generated Python script in an isolated, secret-free subprocess group."""
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(Path(script_path).resolve()), *cli_args]
    env = _sanitized_env(threads=threads, extra_env=extra_env)
    stdout_path = log_dir / "stdout.log"
    stderr_path = log_dir / "stderr.log"
    start = time.monotonic()
    with stdout_path.open("w") as out_f, stderr_path.open("w") as err_f:
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=env,
            stdout=out_f,
            stderr=err_f,
            start_new_session=True,
        )
        try:
            proc.wait(timeout=max(5, int(timeout_sec)))
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
            return {
                "status": "timeout",
                "seconds": round(time.monotonic() - start, 2),
                "error": f"Script exceeded timeout of {timeout_sec}s",
                "stderr_tail": stderr_path.read_text(errors="replace")[-2500:],
            }
    elapsed = round(time.monotonic() - start, 2)
    stderr_tail = stderr_path.read_text(errors="replace")[-3500:]
    if proc.returncode != 0:
        return {
            "status": "failed",
            "returncode": proc.returncode,
            "seconds": elapsed,
            "error": stderr_tail or f"Non-zero exit code {proc.returncode}",
            "stderr_tail": stderr_tail,
        }
    return {"status": "ok", "returncode": 0, "seconds": elapsed, "stderr_tail": stderr_tail}


def run_smoke_predict(
    solution_py: Path,
    artifacts_dir: Path,
    val_smoke_dir: Path,
    out_dir: Path,
    expected_rows: int,
    valid_classes: list,
    timeout_sec: int = 120,
    threads: int = 4,
) -> dict:
    """Verify --mode predict runs cleanly on label-free smoke inputs and produces valid outputs."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res = run_isolated_python(
        solution_py,
        [
            "--mode", "predict",
            "--data-dir", str(Path(val_smoke_dir).resolve()),
            "--artifacts-dir", str(Path(artifacts_dir).resolve()),
            "--out-dir", str(out_dir.resolve()),
        ],
        cwd=solution_py.parent,
        log_dir=out_dir / "smoke_logs",
        timeout_sec=timeout_sec,
        threads=threads,
    )
    if res["status"] != "ok":
        return {"ok": False, "error": f"Smoke predict failed: {res['error']}"}

    csv_path = out_dir / "preds.csv"
    npy_path = out_dir / "preds.npy"
    if not csv_path.exists() or not npy_path.exists():
        return {"ok": False, "error": "Smoke predict did not write preds.csv and preds.npy"}
    try:
        df = pd.read_csv(csv_path)
        arr = np.load(npy_path, allow_pickle=False)
        if list(df.columns) != ["row_index", "prediction"]:
            return {"ok": False, "error": f"preds.csv columns must be ['row_index', 'prediction'], got {list(df.columns)}"}
        if len(df) != expected_rows or len(arr) != expected_rows:
            return {"ok": False, "error": f"Smoke predict row mismatch: expected {expected_rows}, got csv={len(df)} npy={len(arr)}"}
        valid_set = {str(c) for c in valid_classes}
        bad_preds = [str(v) for v in arr.tolist() if str(v) not in valid_set]
        if bad_preds:
            return {"ok": False, "error": f"Invalid predicted labels outside {sorted(valid_set)}: {bad_preds[:5]}"}
        probs_path = out_dir / "probs.npy"
        if not probs_path.exists():
            return {"ok": False, "error": "Smoke predict did not write probs.npy"}
        probs = np.load(probs_path, allow_pickle=False)
        if probs.shape != (expected_rows, len(valid_classes)):
            return {"ok": False, "error": f"probs.npy shape mismatch: expected {(expected_rows, len(valid_classes))}, got {probs.shape}"}
        if not np.isfinite(probs).all() or (probs < -1e-4).any() or (probs > 1.0001).any():
            return {"ok": False, "error": "probs.npy contains NaN/Inf or out-of-range values"}
        if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-2):
            return {"ok": False, "error": "probs.npy rows do not sum to 1.0"}
        if expected_rows >= 4 and float(np.max(np.std(probs, axis=0))) < 1e-5:
            return {
                "ok": False,
                "error": "probs.npy is constant/degenerate across rows (verify trained fold models are persisted and loaded in --mode predict)",
            }
    except Exception as exc:
        return {"ok": False, "error": f"Smoke predict artifact validation error: {exc}"}
    return {"ok": True, "seconds": res["seconds"]}
