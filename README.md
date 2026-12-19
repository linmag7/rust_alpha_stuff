# Experimental Rust on Linux/Alpha

[**SDK 6.9 downloads**](https://github.com/linmag7/rust_alpha_stuff/releases/tag/alpha-sdk-20261219-r6.9) · [Installation](docs/sdk-6.9/INSTALL-SDK6.9.txt) · [ES40 results](docs/sdk-6.9/ES40-RESULTS.md)

Build Rust applications for `alpha-unknown-linux-gnu` on an Alpha or an
x86_64 Linux workstation. Both kits target EV56 (21164A with BWX) or newer
and include the downstream Rust standard library, Cargo and GCC/libgccjit.

| Where you build | Download | Verify |
| --- | --- | --- |
| Alpha GNU/Linux | [Native SDK](https://github.com/linmag7/rust_alpha_stuff/releases/download/alpha-sdk-20261219-r6.9/alpha-native-sdk-ev56-20261219-r6.9.tar.xz) | [SHA-256](https://github.com/linmag7/rust_alpha_stuff/releases/download/alpha-sdk-20261219-r6.9/alpha-native-sdk-ev56-20261219-r6.9.tar.xz.sha256) |
| x86_64 Linux | [Alpha cross SDK](https://github.com/linmag7/rust_alpha_stuff/releases/download/alpha-sdk-20261219-r6.9/alpha-cross-ev56-x86_64-20261219-r6.9.tar.xz) | [SHA-256](https://github.com/linmag7/rust_alpha_stuff/releases/download/alpha-sdk-20261219-r6.9/alpha-cross-ev56-x86_64-20261219-r6.9.tar.xz.sha256) |

Use [the target guide](docs/alpha-unknown-linux-gnu.md) for hardware and
kernel requirements. On a memory-constrained Alpha, [cross-compile a Cargo
application](docs/cross-compiling-to-alpha.md) and copy just the executable
to the board. The native SDK installs under `/opt/rust-alpha-ev56-r6.9`
and can coexist with older versions.

## What changed in 6.9

- Added gated Alpha C variadic reads of `i128`, `u128` and `f128` and a
  local GCC JIT correction for [GCC PR 129506](https://gcc.gnu.org/bugzilla/show_bug.cgi?id=129506).
- Enabled `-msafe-partial` to avoid disturbing adjacent memory during
  unaligned stores. Use the supplied launchers and a fresh Cargo target
  directory.
- The ES40 run matched all 25,928 outcomes recorded for SDK 6.8. The
  full rustc UI suite had 21,894 passes, 32 known failures and 1,377
  ignored cases. See the [failure breakdown](docs/sdk-6.9/ES40-RESULTS.md)
  and [archive checksums](docs/sdk-6.9/SHA256SUMS).

This personal experiment includes AI-assisted work. The SDK includes
downstream changes beyond the proposed upstream target. Rust and Gentoo
do not distribute these kits.

## Historical EV6 prototype and Gentoo overlay

The following November 2026 records describe the earlier EV6 snapshot and
its Portage setup. For the EV56 SDK, use the installation link above.

- Rust 1.102.0-dev, Cargo 1.101.0, GCC 17 development and upstream binutils
  2.47.50.20261111; target `alphaev6-unknown-linux-gnu` (EV6 or newer).
- Alpha C ABI classification, inline assembly, target layout and libc bindings
  support `std`; additional changes cover metadata, bootstrap and support crates.
- Native C, C++ exception handling and Cargo/Rust compilation passed on the
  ES40. The Rust program exercised threads, atomics and UTF-8 file I/O.
- ripgrep 15.2.0, fd 10.5.0 and zoxide 0.10.0 are installed through Portage and
  passed functional checks on the actual machine.
- Native application source builds through Portage passed under QEMU. The
  original report left the physical ES40 zoxide source rebuild pending.

See [installation results](experimental/20261111/portage/ES40-INSTALL.txt),
[test evidence](experimental/20261111/portage/evidence/es40), and
[the native toolchain record](experimental/20261111/native-toolchain/status.json).
Earlier cross-build results are in [the historical overview](HISTORICAL-CROSS-TOOLCHAIN.md).

### Sources

The publication branch is `alpha-experimental-20261111` in each repository:

| Repository | Purpose |
| --- | --- |
| [rust_alpha_stuff](https://github.com/linmag7/rust_alpha_stuff) | Patches, probes, provenance, build scripts and Gentoo overlay |
| [rust](https://github.com/linmag7/rust) | Native Rust target/std/bootstrap snapshot, including its in-tree GCC backend |
| [rustc_codegen_gcc](https://github.com/linmag7/rustc_codegen_gcc) | Standalone backend used for the cross-build checkpoint |
| [gcc](https://github.com/linmag7/gcc) | Alpha JIT assembler relocation-sequence fix and regression test |

[Exact source revisions](publication/source-revisions.json) distinguish upstream
bases from the experimental commits. The Rust fork includes its own in-tree
backend; the standalone backend branch is not interchangeable with that subtree.
There are no local binutils source changes in this snapshot. Existing upstream
Alpha fixes are used rather than copied into a local binutils patch set.

The libc and other dependency changes are supplied as patches in
[the baseline patch set](experimental/20261111/patches) and
[the native additions](experimental/20261111/native-toolchain/patches).
Cargo's prepared lockfile is in `experimental/20261111/native-toolchain/locks`.

### Trying the historical native toolchain

Read [the Gentoo installation guide](GENTOO-SETUP.txt) first. It explains the
required archives, checksums, overlay registration and source-build command.
The repository contains source and configuration, not compiler binaries.
The installer needs four prepared distfiles; do not assume a Git clone alone
is sufficient. The accompanying install kit is prepared separately for release.

With the native toolchain installed, use:

```sh
/opt/rust-alpha-experimental/bin/cargo-alpha new --vcs none hello-alpha
cd hello-alpha
/opt/rust-alpha-experimental/bin/cargo-alpha run
```

The wrapper selects GCC, libgccjit and the patched support crates. It does not
replace the system compiler. Unused-patch warnings are expected when a project
does not depend on those support crates.

For rebuilding the supported Gentoo package, as root:

```sh
FEATURES="${FEATURES} test" emerge --ask --oneshot --usepkg=n app-shells/zoxide::rust-alpha
```

### Portage integration boundaries

`dev-lang/rust-alpha-bin` owns `/opt/rust-alpha-experimental`. The adapted
application ebuilds inherit `alpha-cargo.eclass`, depend on that compiler, and
select its `cargo-alpha` wrapper. Vendored dependencies allow offline builds.
Per-package keywords and exact-version unmask entries enable only our packages.

This is **not** a `virtual/rust` provider and is not registered with
`eselect rust` or Gentoo's general slotted `rust.eclass`. Arbitrary unmodified
Rust ebuilds do not automatically work. Full integration needs compiler-slot
packaging and selection, component/feature compatibility, and more package tests.
The November package does not provide rustdoc, clippy or rustfmt.

### Limits and reproduction

Rust panics abort; Rust unwinding and doctests are unsupported. Executables use
non-PIE defaults while the loader/linker issue is investigated. LTO and
incremental compilation are disabled in the tested configuration. Rust C-variadic
function definitions and reliable f128 are unavailable. Passing these probes is
not a full compiler correctness claim or a native self-bootstrap.

[Build scripts and configurations](experimental/20261111/native-toolchain/scripts)
record the actual builds. They expect the prepared workspace and Alpha sysroot;
archived TOML files contain the original absolute paths. They are not yet an
empty-machine bootstrap installer. The source snapshots and patches support
inspection and reproducing the experiment with those prerequisites.

For upstream discussions, authors should write their own account of the work
and follow each project's contribution policies. These experimental branches
are not requests for upstream maintainers to review or accept generated code.
