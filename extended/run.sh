#!/usr/bin/env bash
# Run from a clean directory that contains the original and extension sources.
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
workers="${WORKERS:-4}"
mode="${1:-verify}"
if [[ "$mode" != verify && "$mode" != full ]]; then echo 'Specify verify or full' >&2; exit 2; fi
sha256sum --check --quiet SHA256SUMS
python -m extended.audit_results
python -m extended.lit_tests
python -m extended.lit_direct_check
python -m extended.native --fetch
python -m unittest -v extended.native_tests
python -m extended.radio
tmp=$(mktemp -d)
echo "Working directory $tmp"
python -m extended.audit_results --extract "$tmp/archive"
python -m extended.radio_audit --jobs "$tmp/archive/cnn_jobs" --out "$tmp/physical.json"
cmp extended/radio_audit.json "$tmp/physical.json"
mkdir -p "$tmp/package/extended/results"
cp *.py *.json frozen.sha256 "$tmp/package"
cp extended/*.py extended/*.json extended/*.csv "$tmp/package/extended/"
src=$PWD
export CFLAC_RADIO="${CFLAC_RADIO:-$PWD/../rtmp/nuwins-255526a8b067347377016e825090c02ff0fa1315.zip}"
cd "$tmp/package"
if [[ "$mode" = full ]]; then
  python prepare.py --workers "$workers"
  python -m extended.images
  python -m extended.native_gradient > "$tmp/gradients.json"
  cmp "$src/extended/gradient_check.json" "$tmp/gradients.json"
  python -m extended.replay --workers "$workers"
  python -m extended.pressure --workers "$workers"
  python -m extended.tuning --workers "$workers"
  python -m extended.repair --workers "$workers"
  python -m extended.transfer --workers "$workers"
  python -m extended.check_prices --jobs ../price_jobs --tuned ../tuned_jobs --workers "$workers" > "$tmp/price.json"
  cmp "$src/extended/price_audit.json" "$tmp/price.json"
  python -m extended.lit_resource --verify
  python -m extended.lit_direct --verify
  python -m extended.lit_direct_fresh --verify
  (cd "$src" && python -m extended.audit_results --jobs "$tmp")
  inputs="$tmp"
else
  inputs="$tmp/archive"
fi
python -m extended.summary --parent "$inputs"
python -m extended.bridge --parent "$inputs"
python -m extended.service --parent "$inputs"
python -m extended.report
python -m extended.charts
cmp extended/Comparisons.md "$src/extended/Comparisons.md"
diff -rq extended/results "$src/extended/results"
echo "Extended verification passed ($mode)."

