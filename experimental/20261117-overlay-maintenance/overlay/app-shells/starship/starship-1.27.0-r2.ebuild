# Copyright 2022-2026 Gentoo Authors
# Distributed under the terms of the GNU General Public License v2

EAPI=8

CRATES=""
CARGO_OPTIONAL=1
inherit cargo alpha-rust shell-completion

DESCRIPTION="The minimal, blazing-fast, and infinitely customizable prompt for any shell"
HOMEPAGE="https://starship.rs/"
SRC_URI="https://github.com/starship/starship/archive/refs/tags/v${PV}.tar.gz -> ${P}.tar.gz"
SRC_URI+=" https://github.com/gentoo-crate-dist/${PN}/releases/download/v${PV}/${P}-crates.tar.xz"

LICENSE="ISC"
# Dependent crate licenses
LICENSE+="
	Apache-2.0 BSD CC0-1.0 ISC MIT MPL-2.0 Unicode-3.0 Unlicense WTFPL-2
	ZLIB
"
SLOT="0"
KEYWORDS="~alpha"

BDEPEND="dev-build/cmake"

QA_FLAGS_IGNORED="usr/bin/starship"


pkg_setup() { alpha-rust_pkg_setup; }
src_unpack() { cargo_src_unpack; }
src_prepare() {
 default
 alpha-rust_prepare
 alpha-rust_patch_crate crossbeam-channel 0.5.16 "${ECARGO_VENDOR}/crossbeam-channel-0.5.16"
 alpha-rust_patch_crate process_control 5.2.0 "${ECARGO_VENDOR}/process_control-5.2.0"
 alpha-rust_patch_crate rustix 1.1.5 "${BROOT}/opt/rust-alpha-experimental/share/rust-alpha-experimental/support/rustix-compiler"
 alpha-rust_patch_crate nix 0.31.3 "${BROOT}/opt/rust-alpha-experimental/share/rust-alpha-experimental/support/nix-0.31.3" nix_031
 alpha-rust_finish_prepare
}
src_configure() { alpha-rust_configure --no-default-features; }
src_compile() {
 alpha-rust_build --bin starship --no-default-features
 mkdir "${T}/completions" || die
 local shell
 for shell in bash fish zsh; do
  "${WORKDIR}/alpha-target/release/starship" completions "${shell}" > "${T}/completions/${shell}" || die
 done
}
src_install() {
 dobin "${WORKDIR}/alpha-target/release/starship"
 dodoc README.md
 newbashcomp "${T}/completions/bash" starship
 newfishcomp "${T}/completions/fish" starship.fish
 newzshcomp "${T}/completions/zsh" starship
}
