#!/usr/bin/env bash
# Run this from the repository root on the documented Linux CPU stack.
set -euo pipefail
cd "$(dirname "$0")"
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
whichmode="${1:-verify}"
workers="${WORKERS:-5}"
if [[ "$whichmode" != verify && "$whichmode" != full ]]; then echo 'Use verify or full' >&2; exit 2; fi
sha256sum --check --quiet SHA256SUMS
python -m extended.radio
export CFLAC_RADIO="${CFLAC_RADIO:-$PWD/../rtmp/nuwins-255526a8b067347377016e825090c02ff0fa1315.zip}"
python audit_inference.py
python ageaudit.py
python score/returns.py
python -m probes.probe
python -m horizon.report
python -m horizon.intervals
python -m safety.report
python -m safety.tables
python -m safety.plot
if [[ "$whichmode" = full ]]; then
  tmp=$(mktemp -d)
  echo "Working copy at $tmp"
  mkdir -p "$tmp/package"
  cp -r *.py *.json frozen.sha256 age results extended horizon safety "$tmp/package/"
  cd "$tmp/package"
  python prepare.py --workers "$workers"
  python -m extended.images
  python ageaudit.py --rerun-head
  python agerecovery.py
  python -m horizon.run --workers "$workers"
  python -m horizon.report --jobs "$tmp/horizon_jobs"
  python -m safety.run --workers "$workers"
  python -m safety.report --jobs "$tmp/safety_jobs"
fi
echo "Additional verification passed ($whichmode)."
