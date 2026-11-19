#!/bin/bash
set -e
[[ $(hostname) == ansgar && $(uname -m) == alpha && $(cat /etc/machine-id) == 182a64e422855e1c38a75c516812d25b ]]
exec 9>/root/rust-alpha-overnight-20261111/candidates.lock
flock -n 9
! pgrep -x emerge
cd /root/rust-alpha-jj-20261116
[[ $(cat jj-exit-status) == 0 ]]
mkdir runtime-started
set +e
python3 check-runtime.py > runtime.log 2>&1
r=$?
echo "$r" > runtime-exit-status
tail -60 runtime.log
exit "$r"
