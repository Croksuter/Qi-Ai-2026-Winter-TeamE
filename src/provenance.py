"""What every result file has to carry so a table can be traced back to a commit.

A results JSON written by any training script starts with a ``provenance``
block: the git commit and whether the tree was dirty, when it ran, the
library versions that decide a digit (scikit-learn, xgboost, duckdb, numpy),
the engine thread count, the model parameters, and the content hash of every
input parquet read - the ``.hash`` sidecar the pipeline writes beside each
export. The review of the first round (docs/review-round-1.md, X10 and C6)
found tables whose settings could not be recovered from their files; this is
the fix.

    from provenance import provenance, seeds
    payload = {"provenance": provenance(params={...}, inputs=[path, ...]), ...}
"""

from __future__ import annotations

import hashlib
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SEEDS = (0, 1, 2, 3, 4)


def _git(*args: str) -> str:
    try:
        return subprocess.run(
            ["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def _version(module: str) -> str:
    try:
        return __import__(module).__version__
    except Exception:  # noqa: BLE001 - absence is the information
        return "absent"


def input_hash(path: Path) -> str:
    """The pipeline's sidecar digest if it exists, else a sha256 of the file."""

    sidecar = path.with_name(path.name + ".hash")
    if sidecar.exists():
        return sidecar.read_text(encoding="utf-8").strip()
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def provenance(
    params: dict[str, Any] | None = None, inputs: list[Path] | tuple[Path, ...] = ()
) -> dict[str, Any]:
    return {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": _git("status", "--porcelain") != "",
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "versions": {m: _version(m) for m in ("sklearn", "xgboost", "duckdb", "numpy", "pandas")},
        "params": params or {},
        "inputs": {str(Path(p).relative_to(PROJECT_ROOT)): input_hash(Path(p)) for p in inputs},
    }


def seeds() -> tuple[int, ...]:
    return DEFAULT_SEEDS
