# Cross-compile a Rust app on x86_64 and run it on Alpha

Use the **x86_64 cross kit** on a Linux workstation. Only the executable goes to the Alpha. This example uses Rust `std`, the GNU/Linux target `alpha-unknown-linux-gnu`, and an EV56 (21164A/BWX) CPU baseline suitable for an AlphaPC 164SX.

1. Get `alpha-cross-ev56-x86_64-20261205.tar.xz` and its matching `.sha256` file from the kit provider. Run these commands on x86_64 in the directory containing both files. The kit includes Cargo, the compiler, the GCC backend, the target libraries and an example crate. It was tested on Ubuntu 24.04 x86_64 with the system GMP, MPFR, MPC, zlib, zstd and GNU C/C++ runtime libraries.

   ```bash
   sha256sum -c alpha-cross-ev56-x86_64-20261205.tar.xz.sha256
   tar -xJf alpha-cross-ev56-x86_64-20261205.tar.xz
   kit="$PWD/alpha-cross-ev56-x86_64"
   cp -R "$kit/example" hello-alpha
   cd hello-alpha
   "$kit/bin/alpha-build" --release --offline
   app=target/alpha-unknown-linux-gnu/release/hello-alpha
   file "$app"
   ```

   Look for `ELF 64-bit LSB executable, Alpha` and interpreter `/lib/ld-linux.so.2`. To try another pure-Rust binary crate, run the same wrapper in its project directory. The bundled example has no external dependencies.

2. Set `board` to an SSH login on your Alpha, then send and run the executable. An ordinary user account suffices. The board needs GNU/Linux with a compatible glibc and `libgcc_s.so.1`. The tested sysroot uses glibc 2.41. For floating-point correctness use Linux 7.3 or later, or an older kernel with both Alpha floating-point fixes backported.

   ```bash
   board=jonathan@your-alpha-host
   ssh "$board" 'set -eu
   d=$(mktemp -d)
   trap '\''rm -f -- "$d/hello-alpha"; rmdir -- "$d"'\'' EXIT
   cat > "$d/hello-alpha"
   chmod 700 "$d/hello-alpha"
   "$d/hello-alpha"' < "$app"
   ```

   Expected output on the board:

   ```text
   Hello from Rust on alpha!
   ```

The example ran on an AlphaServer ES40 (EV67) and under EV56 emulation. The 164SX itself has yet to be tested. The native SDK6.x archives contain an Alpha-hosted compiler and are for building directly on Alpha.
