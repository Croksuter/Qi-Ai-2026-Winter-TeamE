#!/usr/bin/env bash
# Snapshot every results JSON under a commit-stamped directory that IS tracked
# by git, so a number in docs/ can be traced to a commit and an input hash.
#
#     scripts/register_results.sh            # -> results/<YYYYMMDD>-<sha>/
#
# Only JSON (and the parquet .hash sidecars) go in - never the parquets.
set -eu
cd "$(dirname "$0")/.."
sha=$(git rev-parse --short HEAD)
dirty=$(git status --porcelain | grep -q . && echo "-dirty" || true)
dest="results/$(date +%Y%m%d)-${sha}${dirty}"
mkdir -p "$dest"
cp data/processed/*.json "$dest/" 2>/dev/null || true
for h in data/processed/*.parquet.hash data/ablation/*.parquet.hash; do [ -f "$h" ] && cp "$h" "$dest/"; done
{
  echo "# $dest"
  echo
  echo "| file | keys | provenance.git_commit | inputs |"
  echo "|---|---|---|---|"
  for f in "$dest"/*.json; do
    python3 - "$f" <<'PY'
import json, sys, pathlib
p = pathlib.Path(sys.argv[1]); d = json.load(open(p))
prov = d.get("provenance", {})
keys = len(d.get("results", d))
print(f"| {p.name} | {keys} | {prov.get('git_commit', '—')[:12]}{' (dirty)' if prov.get('git_dirty') else ''} | {len(prov.get('inputs', {}))} |")
PY
  done
} > "$dest/INDEX.md"
echo "registered -> $dest"
cat "$dest/INDEX.md"
