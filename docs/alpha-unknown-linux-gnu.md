# alpha-unknown-linux-gnu

[SDK 6.9](https://github.com/linmag7/rust_alpha_stuff/releases/tag/alpha-sdk-20261219-r6.9) builds Rust userspace programs for Alpha Linux with
glibc and `rustc_codegen_gcc`. Both kits use an EV56 (21164A with BWX)
minimum. The CPU setting is independent of the target name.

- **Build on Alpha** with the [native installation guide](sdk-6.9/INSTALL-SDK6.9.txt).
- **Build on x86_64 Linux** with the [cross-compilation walkthrough](cross-compiling-to-alpha.md).
  This saves memory and build time on boards such as the AlphaPC 164SX.
- **Review validation** in the [AlphaServer ES40 report](sdk-6.9/ES40-RESULTS.md).

Use Linux 7.3 or later with Alpha floating-point software completion.
An older kernel may work with both Alpha floating-point fixes backported.
Compile C code that depends on the same IEEE behavior with `-mieee`.
Use the SDK wrappers to select the matching code generation backend
and `-msafe-partial`.

Applications default to `panic=abort`. Native host units, including
procedural macros, can unwind. Alpha variadic definitions still require
the experimental architecture gate. These kits include downstream
`std` support beyond the initial core-only [target proposal](https://github.com/rust-lang/rust/pull/167218).
