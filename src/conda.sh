#!/usr/bin/env bash
# Create or update the kkbox conda environment from environment.yml.
#
#     bash src/conda.sh            # create if missing, otherwise update (prunes removed packages)
#     bash src/conda.sh --fresh    # remove and recreate
#
# Uses mamba or micromamba when available (much faster solve), else conda.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ENV_FILE="$ROOT/environment.yml"
ENV_NAME="$(sed -n 's/^name: *//p' "$ENV_FILE")"

if command -v mamba >/dev/null 2>&1; then
    CONDA=mamba
elif command -v micromamba >/dev/null 2>&1; then
    CONDA=micromamba
elif command -v conda >/dev/null 2>&1; then
    CONDA=conda
else
    echo "conda, mamba or micromamba not found on PATH" >&2
    exit 1
fi

exists() { "$CONDA" env list 2>/dev/null | awk '{print $1}' | grep -qx "$ENV_NAME"; }

if [ "${1:-}" = "--fresh" ] && exists; then
    echo "removing $ENV_NAME"
    "$CONDA" env remove -n "$ENV_NAME" -y
fi

if exists; then
    echo "updating $ENV_NAME from $ENV_FILE"
    "$CONDA" env update -n "$ENV_NAME" -f "$ENV_FILE" --prune
else
    echo "creating $ENV_NAME from $ENV_FILE"
    "$CONDA" env create -n "$ENV_NAME" -f "$ENV_FILE"
fi

"$CONDA" run -n "$ENV_NAME" python -c '
import duckdb, sklearn, xgboost, yaml
print("python ok: duckdb", duckdb.__version__, "sklearn", sklearn.__version__, "xgboost", xgboost.__version__)
try:
    import cuml; print("cuml", cuml.__version__)
except Exception as e: print("cuml not importable:", e)
'
echo
echo "activate with:  conda activate $ENV_NAME"
