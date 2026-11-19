# Copyright 2023-2026 Gentoo Authors
# Distributed under the terms of the GNU General Public License v2

EAPI=8

CARGO_OPTIONAL=1

inherit cargo alpha-rust

DESCRIPTION="A new type of shell, written in Rust"
HOMEPAGE="https://www.nushell.sh"
SRC_URI="https://github.com/nushell/${PN}/archive/${PV}.tar.gz -> ${P}.tar.gz"
SRC_URI+=" https://github.com/gentoo-crate-dist/nushell/releases/download/${PV}/${P}-crates.tar.xz"

LICENSE="MIT"
# Dependent crate licenses
LICENSE+="
	0BSD Apache-2.0 BSD Boost-1.0 CC-PD CC0-1.0 ISC MIT MPL-2.0 MPL-2.0
	Unicode-DFS-2016 ZLIB
"
SLOT="0"
KEYWORDS="~alpha"
IUSE=""

DEPEND="dev-db/sqlite:3= dev-libs/libgit2 dev-libs/openssl:0="
RDEPEND="${DEPEND}"
BDEPEND="virtual/pkgconfig >=dev-lang/rust-alpha-bin-1.102.0_pre20261111-r4:0"

RESTRICT+=" test"

QA_FLAGS_IGNORED="usr/bin/nu.*"


QA_PRESTRIPPED="usr/bin/nu"
ALPHA_NU_FEATURES="lsp,native-tls,network,plugin,sqlite,trash-support"
PATCHES=( "${FILESDIR}/nushell-dont-build-plugins-from-106.patch" )
pkg_setup() { alpha-rust_pkg_setup; }
src_unpack() { cargo_src_unpack; }
src_prepare() {
 default
 alpha-rust_prepare
 alpha-rust_patch_crate uucore 0.12.0 "${ECARGO_VENDOR}/uucore-0.12.0"
 alpha-rust_patch_crate sysinfo 0.39.6 "${ECARGO_VENDOR}/sysinfo-0.39.6"
 alpha-rust_patch_crate which 4.4.2 "${ECARGO_VENDOR}/which-4.4.2"
 alpha-rust_patch_crate nix 0.31.3 "${BROOT}/opt/rust-alpha-experimental/share/rust-alpha-experimental/support/nix-0.31.3" nix_031
 alpha-rust_patch_crate rustix 1.1.5 "${BROOT}/opt/rust-alpha-experimental/share/rust-alpha-experimental/support/rustix-compiler"
 alpha-rust_finish_prepare
}
src_configure() {
 export LIBGIT2_NO_VENDOR=1 LIBSQLITE3_SYS_USE_PKG_CONFIG=1 OPENSSL_NO_VENDOR=true PKG_CONFIG_ALLOW_CROSS=1
 alpha-rust_configure --no-default-features --features "${ALPHA_NU_FEATURES}"
}
src_compile() {
 export LIBGIT2_NO_VENDOR=1 LIBSQLITE3_SYS_USE_PKG_CONFIG=1 OPENSSL_NO_VENDOR=true PKG_CONFIG_ALLOW_CROSS=1
 alpha-rust_build --bin nu --no-default-features --features "${ALPHA_NU_FEATURES}"
}
src_install() {
 dobin "${WORKDIR}/alpha-target/release/nu"
 dodoc README.md
}
