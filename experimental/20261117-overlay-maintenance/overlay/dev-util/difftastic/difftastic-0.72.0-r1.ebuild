# Copyright 2024-2026 Gentoo Authors
# Distributed under the terms of the GNU General Public License v2

EAPI=8

CRATES="
"
CARGO_OPTIONAL=1

inherit cargo alpha-rust
BDEPEND=" >=dev-lang/rust-alpha-bin-1.102.0_pre20261111-r2:0"

DESCRIPTION="A structural diff that understands syntax"
HOMEPAGE="http://difftastic.wilfred.me.uk/"
SRC_URI="
	https://github.com/Wilfred/${PN}/archive/refs/tags/${PV}.tar.gz -> ${P}.gh.tar.gz
	https://github.com/gentoo-crate-dist/${PN}/releases/download/${PV}/${P}-crates.tar.xz
"

LICENSE="MIT"
# Dependent crate licenses
LICENSE+=" Apache-2.0 BSD MIT Unicode-DFS-2016 ZLIB"
# tree-sitter-newick
LICENSE+=" CeCILL-C"
SLOT="0"
KEYWORDS="~alpha"
RESTRICT="test"
QA_PRESTRIPPED="usr/bin/difft"



QA_FLAGS_IGNORED="usr/bin/difft"

DOCS=( CHANGELOG.md README.md manual/ )

PATCHES=( "${FILESDIR}/difftastic-0.72.0-alpha-system-allocator.patch" )
pkg_setup() { alpha-rust_pkg_setup; }
src_unpack() { cargo_src_unpack; }
src_prepare() {
 rm manual/.gitignore || die
 default
 alpha-rust_prepare
 alpha-rust_patch_crate terminal_size 0.4.1 "${ECARGO_VENDOR}/terminal_size-0.4.1"
 alpha-rust_finish_prepare
}
src_configure() { alpha-rust_configure; }
src_compile() { alpha-rust_build --bin difft; }
src_install() {
 dobin "${WORKDIR}/alpha-target/release/difft"
 einstalldocs
}
