# SDK 6.9 on the AlphaServer ES40

**All 25,928 recorded outcomes matched SDK 6.8.** The default Rust UI suite
still reported the same 32 failures. The comparison covers identified tests,
job summaries and stage outcomes. It excludes timing and output paths.

The run used Gentoo Linux on an AlphaServer ES40 (EV67), kernel
`7.4.0-rc1-es40-rpcc-v2-wtint`, on 18–19 December 2026. The target was
`alpha-unknown-linux-gnu` with an EV56 minimum. The native compiler and
rustdoc report 1.102.0-dev, Cargo 1.101.0. The installed 6.9 RC1 payload
supplied the compiler, libraries and tools. Only documentation and file
manifests changed for the final archives.

## Native results

| Selection | Passed | Failed | Ignored |
| --- | ---: | ---: | ---: |
| Full rustc UI suite, three workers, 68 MiB compiler stack | 21,894 | 32 | 1,377 |
| Library and crate batch, Rust test cases | 6,842 | 0 | 185 |
| Additional jobs, Rust test cases | 499 | 0 | 0 |
| libm | 870 | 0 | 235 |
| RustFFT | 64 | 0 | 0 |
| nalgebra | 215 | 0 | 0 |
| ripgrep | 446 | 0 | 0 |

Counts use the selected configurations. Filtered cases are excluded. Rows
and focused reruns can overlap and should not be added together.

- The main batch completed 177 jobs. 163 passed and 14 had no active tests.
- All 176 additional jobs passed, covering 131 backend, 12 SIMD, four
  wide-value, six LTO and 23 Cargo jobs.
- Floating-point operators and conversions matched the reference for
  658,992 inputs at each of O0, O2 and O3. All 20 parser generators passed.
- The Crossbeam checks and 13 smoke checks on already installed applications
  passed. The smoke checks did not rebuild the applications with 6.9.

## What still fails

31 of the 32 failing UI cases passed when rerun with
`feature(c_variadic_experimental_arch)`. The remaining case,
`tests/ui/extern-flag/no-force-extern.rs`, passed with `-Cpanic=unwind`.
Both tests in that focused unwind group passed. These reruns use different
settings and do not change the default result.

Three of six stack-sensitive tests failed in a separate control without
the launcher's stack setting. All six passed with 68 MiB, the native
launcher's default. The stack control is separate from the 32 UI failures.

The first UI attempt stopped before discovery because the test input
archive omitted source directories used by compiletest for file timestamps.
The runner used the previous test bundle's `src/etc` and `src/tools`
for those inputs. The 6.9 compiler, libraries and UI tests were unchanged.
The completed run discovered all 23,303 UI cases with no filters.

## Additional checks

C and Rust agreed on tested aggregate passing, return values, i128 layout
and floating-point cases at O0 and O2. The native probes also covered
wide variadic arguments with an explicit f128 check, proc-macro expansion
and diagnostics, Cargo debug and release tests, and rustdoc output.
Six native and cross-built cache probes each ran 500,000 pairs on the
ES40. All passed, as did 20 two-thread compiler trials.

This is the full rustc UI suite plus selected regression suites. Other
upstream suites, every crate configuration and other Alpha CPU models
are outside this hardware result.

The x86_64 cross kit built the included Cargo example offline. The resulting
executable printed `Hello from Rust on alpha!` on the ES40 and in EV56
emulation. The native run above used the Alpha-hosted toolchain.

The [list of 32 failures](ui-failures.tsv) pairs each default failure with the setting used for its focused rerun. [SHA-256 checksums](SHA256SUMS) identify the release assets.
