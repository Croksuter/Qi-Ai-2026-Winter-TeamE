"""Step runner: content-addressed skip for pipeline stages.

Every stage is one module under ``src/steps/`` exposing ``build(**kwargs)``.
``run()`` hashes the step's own source, ``common.py`` (shared SQL every step
leans on), any declared dependency modules, and the call's arguments. Each
output file carries a ``<output>.hash`` sidecar holding that digest; when the
caller allows skipping and every output exists with a matching sidecar, the
build is skipped — the inputs that produced it are provably identical.

Upstream invalidation is by argument: the caller passes each step the hashes of
the steps it consumes (the ``upstream`` argument), so a rebuilt ancestor changes
this step's digest even when its own source did not move.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import ModuleType

__all__ = ["run"]


def _digest(module: ModuleType, args: dict, deps: tuple[ModuleType, ...]) -> str:
    from . import common

    hasher = hashlib.sha256()
    for source in (common, module, *deps):
        path = Path(source.__file__)
        hasher.update(path.read_bytes())
        hasher.update(b"\x00")
        # A step's SQL lives in <step>.<what>.sql files beside its module;
        # they are as much its source as the .py file, so they hash with it.
        for sql_file in sorted(path.parent.glob(f"{path.stem}.*.sql")):
            hasher.update(sql_file.read_bytes())
            hasher.update(b"\x00")
    canonical = json.dumps(
        {key: str(value) for key, value in sorted(args.items())},
        ensure_ascii=False,
        separators=(",", ":"),
    )
    hasher.update(canonical.encode("utf-8"))
    return hasher.hexdigest()


def _sidecar(output: Path) -> Path:
    return output.with_name(output.name + ".hash")


def run(
    module: ModuleType,
    args: dict,
    *,
    outputs: tuple[Path, ...],
    skip_unchanged: bool,
    deps: tuple[ModuleType, ...] = (),
) -> str:
    """Execute one step, or skip it when its outputs already match the digest.

    ``args`` is both the hash material and the call: every key except
    ``upstream`` (hash material only) is passed to ``module.build``. Returns
    the digest so the caller can hand it to the next step as upstream material.
    """

    step = module.__name__.rsplit(".", 1)[-1]
    digest = _digest(module, args, deps)
    up_to_date = all(
        output.exists()
        and _sidecar(output).exists()
        and _sidecar(output).read_text() == digest
        for output in outputs
    )
    if skip_unchanged and up_to_date:
        print(f"[steps] {step}: unchanged, skipped ({digest[:12]})")
        return digest
    build_args = {key: value for key, value in args.items() if key != "upstream"}
    print(f"[steps] {step}: building ({digest[:12]})")
    module.build(**build_args)
    for output in outputs:
        _sidecar(output).write_text(digest)
    return digest
