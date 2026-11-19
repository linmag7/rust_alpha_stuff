#!/bin/bash
set -euo pipefail
[[ $(hostname) == ansgar && $(uname -m) == alpha && $(cat /etc/machine-id) == 182a64e422855e1c38a75c516812d25b ]]
cd "${ABI_WORK_DIR:?Set the fresh absolute directory containing the suite}"
exec 9>/root/rust-alpha-overnight-20261111/candidates.lock
flock -n 9
! pgrep -x emerge
mkdir started results
trap 'echo "$?" > exit-status' EXIT
prefix=/opt/rust-alpha-experimental
export TMPDIR=$PWD/results
sha256sum "$prefix/bin/rustc" "$prefix/lib/rustlib/alphaev6-unknown-linux-gnu/codegen-backends/"*.so "$prefix/lib/libgccjit.so" > results/sdk-before.sha256
"$prefix/bin/rustc" -vV > results/rustc-version.txt
/usr/bin/gcc -v 2> results/gcc-version.txt
mkdir results/crt
for n in crtbegin.o crtbeginS.o crtbeginT.o crtend.o crtendS.o; do cp "$(/usr/bin/gcc -print-file-name=$n)" results/crt/; done
# Independent system C compiler, no LTO: separate translation units cross a real ABI boundary.
for opt in 0 2 3; do
 /usr/bin/gcc -std=c11 -O$opt -mieee -Wall -Wextra -c abi.c -o results/abi-O$opt.o > results/c-O$opt.log 2>&1
 /usr/bin/gcc -std=c11 -O$opt -mieee -DREFERENCE_MAIN abi.c -o results/c-reference-O$opt >> results/c-O$opt.log 2>&1
 timeout 120 results/c-reference-O$opt > results/c-reference-O$opt.log
 "$prefix/bin/rustc" --edition=2021 abi.rs -Cpanic=abort -Clto=off -Ccodegen-units=3 -Cllvm-args=-mieee -Clink-arg=-B"$PWD/results/crt/" -Clink-arg="$PWD/results/abi-O$opt.o" -Copt-level=$opt -o results/rust-O$opt > results/rust-O$opt-compile.log 2>&1
 timeout 120 results/rust-O$opt > results/rust-O$opt-run.log 2>&1
 echo "O$opt C reference and Rust/C bidirectional ABI PASS"
done
sha256sum -c results/sdk-before.sha256 > results/sdk-unchanged.log
echo 'PASS focused native ABI matrix; not a full ABI proof' > results/PASS
