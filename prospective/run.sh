#!/usr/bin/env bash
# Execute with Bash from a clean checkout. All CPU stages use single-thread workers.
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
workers=${WORKERS:-4}
case ${1:-verify} in verify|full|repeat) ;; *) echo 'Specify verify, repeat or full' >&2; exit 2;; esac
sha256sum --check --quiet SHA256SUMS
python -m extended.radio
export CFLAC_RADIO="${CFLAC_RADIO:-$PWD/../rtmp/nuwins-255526a8b067347377016e825090c02ff0fa1315.zip}"
python -m limits.history
python -m limits.report
python -m limits.oracle
python -m limits.check
python -m limits.service
python outcomes/audit.py --radio
python -m prospective.proofcheck
python -m prospective.report
python -m prospective.robustness
python -m prospective.outages
python -m prospective.winners
python -m prospective.display
if [[ ${1:-verify} != verify ]]; then
    wd=$(mktemp -d)
    echo "Working copy at $wd"
    mkdir "$wd/package"
    cp -r *.py *.json age results extended limits prospective frozen.sha256 "$wd/package/"
    if [[ -n "${CFEDLAC_DATA:-}" ]]; then
        [[ -d "$CFEDLAC_DATA" ]] || exit 2
        ln -s "$(cd "$CFEDLAC_DATA" && pwd)" "$wd/data"
    fi
    cd "$wd/package"
    if [[ -z "${CFEDLAC_DATA:-}" ]]; then
        python prepare.py --workers "$workers"
        python -m extended.images
    fi
    python -m limits.orders
    python -m limits.recover
    flags=()
    if [[ "$1" = repeat ]]; then flags+=(--repeat); fi
    python -m prospective.run --workers "$workers" "${flags[@]}"
    python -m prospective.report --jobs ../prospective_jobs "${flags[@]}"
fi
echo "Service and prospective verification passed (${1:-verify})."
