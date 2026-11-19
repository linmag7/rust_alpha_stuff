#!/bin/bash
set -euo pipefail
[[ $(hostname) == ansgar && $(uname -m) == alpha && $(cat /etc/machine-id) == 182a64e422855e1c38a75c516812d25b ]]
b=/root/rust-alpha-packages-r4-20261114
exec 9>/root/rust-alpha-overnight-20261111/candidates.lock
flock -n 9
! pgrep -x cargo
mkdir "$b/thread-replay-started"
cp -a /var/tmp/portage/app-shells/nushell-0.116.0-r1/work/alpha-rustix-1.1.5 "$b/rustix-before-thread-fix"
cd /var/tmp/portage/app-shells/nushell-0.116.0-r1/work/alpha-rustix-1.1.5
patch -p1 --fuzz=0 < "$b/thread-only.patch"
python3 "$b/replay.py"
