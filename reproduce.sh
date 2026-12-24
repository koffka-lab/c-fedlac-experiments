#!/usr/bin/env bash
# Run with bash reproduce.sh [verify|full] from the package directory.
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
workers="${WORKERS:-5}"
case "${1:-verify}" in
 verify)
   sha256sum -c SHA256SUMS
   python -m unittest -v test_baselines test_certificates
   auditfile=$(mktemp)
   trap 'rm -f "$auditfile"' EXIT
   python audit.py --published --out "$auditfile"
   cmp results/audit.json "$auditfile"
   python outcomes.py --check
   ;;
 full)
   # The frozen sources use ../data. Build in an isolated directory so the
   # archived answers are never overwritten by a different numerical stack.
   bash reproduce.sh verify
   fresh=$(mktemp -d)
   echo "Working copy at $fresh"
   mkdir -p "$fresh/package/results" "$fresh/package/figures"
   cp *.py *.json frozen.sha256 "$fresh/package/"
   src=$PWD
   cd "$fresh/package"
   python prepare.py --workers "$workers"
   python experiment.py --workers "$workers"
   python analyse.py
   python audit.py --published
   python frontier.py
   python head.py --workers "$workers"
   python head_diagnostic.py
   python viability.py --workers "$workers"
   python tables.py
   python outcomes.py
   python plots.py
   python - "$src" <<'PY'
from pathlib import Path
import sys, hashlib
src=Path(sys.argv[1])
for tree in ['results','figures']:
    expected={p.relative_to(src) for p in (src/tree).rglob('*') if p.is_file() and p.name!='replay.json'}
    got={p for p in Path(tree).rglob('*') if p.is_file()}
    assert expected==got,expected^got
    for p in sorted(got):
        if (src/p).read_bytes()!=p.read_bytes():
            raise RuntimeError(f'Difference in {p}. Inspect library, CPU, RNG and floating point versions.')
    print(tree,len(got),'files byte-identical')
PY
   ;;
 *) echo "Use verify or full" >&2; exit 2;;
esac
