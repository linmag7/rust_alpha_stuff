#!/bin/bash
set -euo pipefail
: "${ABI_WORK_DIR:?Set a fresh absolute directory containing this suite}"
[[ $ABI_WORK_DIR = /* ]]
bash "$ABI_WORK_DIR/run-abi.sh"
bash "$ABI_WORK_DIR/run-statfs.sh"
