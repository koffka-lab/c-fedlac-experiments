#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
workers=${WORKERS:-4}
mode=${1:-verify}
case "$mode" in verify|repeat|full) ;; *) echo 'Specify verify, repeat or full' >&2; exit 2;; esac
sha256sum --check --quiet SHA256SUMS
python -m extended.radio
export CFLAC_RADIO="${CFLAC_RADIO:-$PWD/../rtmp/nuwins-255526a8b067347377016e825090c02ff0fa1315.zip}"
python -m continuity.report
python -m continuity.diagnose
python -m continuity.witness
python -m continuity.repair
python -m windowcheck.audit
if [[ $mode != verify ]]; then
    wd=$(mktemp -d)
    echo "Working copy at $wd"
    mkdir "$wd/package"
    cp -r *.py *.json age results extended limits prospective continuity frozen.sha256 "$wd/package/"
    if [[ -n "${CFEDLAC_DATA:-}" ]]; then
        [[ -d "$CFEDLAC_DATA" ]] || exit 2
        ln -s "$(cd "$CFEDLAC_DATA" && pwd)" "$wd/data"
    fi
    cd "$wd/package"
    if [[ -z "${CFEDLAC_DATA:-}" ]]; then
        python prepare.py --workers "$workers"
        python -m extended.images
    fi
    flags=()
    if [[ $mode = repeat ]]; then flags+=(--repeat); fi
    python -m continuity.run --workers "$workers" "${flags[@]}"
    python -m continuity.report --jobs ../mobile_jobs "${flags[@]}"
    if [[ $mode = full ]]; then python -m continuity.diagnose --loose ../mobile_jobs; fi
fi
echo "Mobile LTE and 5G checks passed ($mode)."
