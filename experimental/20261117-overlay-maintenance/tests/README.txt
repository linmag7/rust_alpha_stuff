Reusable native compatibility regressions
=========================================
Run on native Alpha GNU/Linux with SDK r4 installed, Python3, patch and system
GCC. Use a fresh writable output directory on a disk with space. No compiler,
user configuration or installed support crate is modified. Runs offline.

Vendor input: an extracted Gentoo Nushell0.116.0-crates.tar.xz bundle, specifically
its cargo_home/gentoo directory. That verified bundle supplies uucore0.12.0 and
the registry metadata/dependencies needed by the SDK Rustix1.1.5 override.
The bundle is not redistributed in this small maintenance archive. Obtain it
through Gentoo's Nushell ebuild/distfile Manifest and verify its hashes first.

 python3 tests/run-native.py \
   --sdk /opt/rust-alpha-experimental \
   --vendor /path/to/extracted/cargo_home/gentoo \
   --output /path/to/fresh-results \
   --lock /path/to/shared-build.lock --jobs 3

On the ES40 campaign use /root/rust-alpha-overnight-20261111/candidates.lock.
The runner takes an exclusive nonblocking lock, checks architecture, copies and
patches crates privately, resolves offline and checks the active dependency graph.
It runs O0/O2 native checks of 62 UAPI constants, clockid/capability layouts,
thread identity, capabilities, prctl, futex/nanosleep errors and invalid namespace
handling. Uucore's actual patched number_of_links method is extracted from vendor
source and tested against libc stat/std metadata for1/2/3 hard links and unsigned
boundaries through u32::MAX. Tests mutate only disposable fixtures/process state;
no namespace entry or persistent capability/shell settings are changed.
PASS means these focused checks passed, not complete Rustix/uucore/SDK correctness.
