Native Alpha Rust/C ABI checks — 2026-11-19

SDK r4 on ansgar/AlphaServer ES40. No compiler or SDK support crates modified.
PASS at O0/O2/O3:
- 12 ordinary repr(C) aggregate layouts, including 1/2/4/8/12/16/24/32-byte
  structures, floating fields and mixed fields; C sizeof/alignment/offsets.
- 48 aggregate input cases per optimization level, Rust calls C and C calls
  Rust callbacks; signed minima and unsigned high-bit values included.
- 12 mixed integer/float arguments exercise register/stack argument positions.
- libc statfs size/alignment and 9 offsets against native C headers; C and Rust
  syscall entry paths on current filesystem, /proc and /dev; both languages
  interpret the SAME snapshot so changing free-space counters cannot race.
- Synthetic -1/-2/-3 C block counters are interpreted as signed Rust fields.

System /usr/bin/gcc compiles C separately with no LTO; SDK rustc compiles Rust.
Selected rustc wrapper/backend/libgccjit hashes unchanged. No ABI failure found.
These focused cases are not a complete ABI proof: varargs, packed/overaligned
aggregates, vectors, i128/f128, unwinding and broad optimization coverage remain.
The C reference executable tests zero aggregate callbacks; nonzero/boundary
inputs are checked by the bidirectional Rust/C harness.

Initial statfs harness failed because cargo-alpha exports GCC_EXEC_PREFIX,
COMPILER_PATH and LIBRARY_PATH. Fixed build.rs clears those only for system GCC.
Failed logs retained. No SDK fix was needed. Retry completed at all three levels.
Original retry had a relative exit-marker guard warning; corrected drivers here
use absolute statfs markers. See evidence for exact executed source and logs.

Repeat on ES40 in a NEW directory (scripts refuse duplicate result directories):
  # Copy this suite into /root/rust-alpha-abi-ffi-NEW first.
  ABI_WORK_DIR=/root/rust-alpha-abi-ffi-NEW bash /root/rust-alpha-abi-ffi-NEW/run-native.sh
Host/machine guard and shared candidates.lock prevent overlapping native work.
No emerge, network fetching, user repository access or SDK installation occurs.
Only SDK libc is used as an offline path dependency. Corrected reusable runner passed in a fresh directory at O0/O2/O3;
see evidence-repeat. SDK hashes again unchanged.
