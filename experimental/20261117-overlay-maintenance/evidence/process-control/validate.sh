#!/bin/bash
set -euo pipefail
[[ $(hostname) == ansgar && $(uname -m) == alpha && $(cat /etc/machine-id) == 182a64e422855e1c38a75c516812d25b ]]
b=/root/rust-alpha-packages-r4-20261114
exec 9>/root/rust-alpha-overnight-20261111/candidates.lock
flock -n 9
! pgrep -x cargo
mkdir "$b/process-control-validation-started"
trap 'echo "$?" > "$b/process-control-validation-exit-status"' EXIT
python3 "$b/validate-process-control.py"
