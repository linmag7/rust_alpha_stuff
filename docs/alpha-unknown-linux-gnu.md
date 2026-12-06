# alpha-unknown-linux-gnu

The experimental target builds Rust programs for Alpha Linux userspace with glibc and `rustc_codegen_gcc`. The default CPU is EV56 (21164A with BWX). The proposed minimum kernel is Linux 7.3. Older kernels need both Alpha floating-point fixes backported. Compile C code that depends on the same IEEE behavior with `-mieee`.

For an AlphaPC 164SX or another memory-constrained Alpha, build the executable on an x86_64 Linux workstation and transfer it to the board. The walkthrough includes a complete Cargo example and the output observed on an AlphaServer ES40. [Cross-compile a Rust app and run it on Alpha](cross-compiling-to-alpha.md)
