#!/bin/bash
set -euo pipefail
[[ $(hostname) == ansgar && $(uname -m) == alpha && $(cat /etc/machine-id) == 182a64e422855e1c38a75c516812d25b ]]
cd /root/rust-alpha-abi-ffi-20261119
exec 9>/root/rust-alpha-overnight-20261111/candidates.lock
flock 9
[[ $(cat exit-status) == 0 ]]
[[ $(cat statfs-exit-status) != 0 ]]
mkdir statfs-retry1-started statfs-retry1-results
trap 'echo "$?" > statfs-retry1-exit-status' EXIT
export TMPDIR=$PWD/statfs-retry1-results CARGO_HOME=$PWD/statfs-retry1-results/cargo-home CARGO_TARGET_DIR=$PWD/statfs-retry1-results/target
export RUSTFLAGS="-Clink-arg=-B$PWD/results/crt/"
cd statfs
for opt in 0 2 3; do
 export CARGO_PROFILE_RELEASE_OPT_LEVEL=$opt
 /opt/rust-alpha-experimental/bin/cargo-alpha run --offline --release -j3 > "../statfs-retry1-results/O$opt.log" 2>&1
 echo "statfs O$opt PASS"
done
cd ..
sha256sum -c results/sdk-before.sha256 > statfs-retry1-results/sdk-unchanged.log
