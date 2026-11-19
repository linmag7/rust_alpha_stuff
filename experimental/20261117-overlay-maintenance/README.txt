Alpha Rust overlay maintenance — 2026-11-17
Experimental personal proof of concept. Requires installed SDK r4; no compiler
binaries are included or replaced. Preserve SDK r3 fallback and earlier bundles.

Adds validated Starship 1.27.0-r2 and Jujutsu 0.46.0-r2 to the prior Nushell
maintenance snapshot. Jujutsu enables Git, disables Watchman, and installs a
real configuration schema instead of a dangling documentation symlink.
Crossbeam 0.5.15/0.5.16/0.5.17 timer-result guards and nix 0.29 fs compatibility
are handled by private versioned patches and shared dependency preflight.
process_control 5.2.0 resource-limit compatibility is also included.

On an existing Gentoo Alpha SDK r4 installation:
  sha256sum -c rust-alpha-overlay-maintenance-20261117.tar.xz.sha256
  tar -xJf rust-alpha-overlay-maintenance-20261117.tar.xz
  cd rust-alpha-overlay-maintenance-20261117
  sha256sum -c SHA256SUMS
  # Back up /var/db/repos/rust-alpha and /etc/portage first.
  # With no emerge running, merge files; do not delete newer local recipes.
  cp -a overlay/. /var/db/repos/rust-alpha/
  cp config/package.accept_keywords/rust-alpha-jj /etc/portage/package.accept_keywords/
  cp config/package.unmask/rust-alpha-jj /etc/portage/package.unmask/
  emerge --ask --pretend =dev-vcs/jj-0.46.0-r2::rust-alpha
  MAKEOPTS=-j3 emerge --ask --oneshot =dev-vcs/jj-0.46.0-r2::rust-alpha

Review dependency plans; avoid unrelated upgrades. Starship has corresponding
rust-alpha-starship fragments. No shell integration is activated by this kit.
See packages.json, VALIDATION.txt and RUST-BUILD-RECIPE.txt for exact scope.
No full-suite, general compiler correctness or upstream-readiness claim.
