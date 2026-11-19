#!/bin/bash
set -euo pipefail
[[ $(hostname) == ansgar && $(uname -m) == alpha && $(cat /etc/machine-id) == 182a64e422855e1c38a75c516812d25b ]]
cd "${ABI_WORK_DIR:?Set the fresh absolute directory containing the suite}"
exec 9>/root/rust-alpha-overnight-20261111/candidates.lock
flock 9
[[ $(cat exit-status) == 0 ]]
mkdir statfs-started statfs-results
trap 'echo "$?" > "$ABI_WORK_DIR/statfs-exit-status"' EXIT
export TMPDIR=$PWD/statfs-results CARGO_HOME=$PWD/statfs-results/cargo-home CARGO_TARGET_DIR=$PWD/statfs-results/target
export RUSTFLAGS="-Clink-arg=-B$PWD/results/crt/"
cd statfs
for opt in 0 2 3; do
 export CARGO_PROFILE_RELEASE_OPT_LEVEL=$opt
 /opt/rust-alpha-experimental/bin/cargo-alpha run --offline --release -j3 > "../statfs-results/O$opt.log" 2>&1
 echo "statfs O$opt PASS"
done
cd ..
sha256sum -c results/sdk-before.sha256 > statfs-results/sdk-unchanged.log
