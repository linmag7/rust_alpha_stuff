#!/usr/bin/env bash
set -euo pipefail
[[ $(hostname) == ansgar && $(uname -m) == alpha && $(cat /etc/machine-id) == 182a64e422855e1c38a75c516812d25b ]] || exit 2
b=/root/rust-alpha-packages-r4-20261114
exec 9>/root/rust-alpha-overnight-20261111/candidates.lock
flock -n 9 || exit 92
pgrep -x emerge >/dev/null && exit 93
test -d /var/db/pkg/dev-lang/rust-alpha-bin-1.102.0_pre20261111-r4
[[ $(cat /root/rust-alpha-release-r4/run-exit-status) == 0 ]]
mkdir "$b/nushell-started" || exit 94
trap 'echo "$?" > "$b/nushell-exit-status"' EXIT
cd "$b"
mkdir input
tar -xzf overlay-update.tar.gz -C input
cp -a /var/db/repos/rust-alpha/eclass "$b/eclass-before-nushell"
cp -a input/overlay/. /var/db/repos/rust-alpha/
cp input/config/package.accept_keywords/rust-alpha-nushell /etc/portage/package.accept_keywords/
cp input/config/package.unmask/rust-alpha-nushell /etc/portage/package.unmask/
distdir=$(portageq envvar DISTDIR);[[ $distdir = /* ]]
for name in nushell-0.116.0.tar.gz nushell-0.116.0-crates.tar.xz; do
 if [[ -e $distdir/$name ]]; then cmp "$name" "$distdir/$name"; else cp "$name" "$distdir/$name"; fi
done
emerge --ignore-default-opts --color=n --pretend --oneshot --verbose '=app-shells/nushell-0.116.0-r1::rust-alpha' > nushell-plan.log 2>&1
python3 - <<'PY'
rows=[s for s in open('nushell-plan.log').read().splitlines() if s.startswith(('[ebuild','[binary'))]
assert len(rows)==1 and 'app-shells/nushell-0.116.0-r1' in rows[0],rows
PY
printf '%s\n' '{"phase":"nushell_building","sdk_revision":4,"jobs":3,"campaign":"/root/rust-alpha-packages-r4-20261114"}' | tee state.json > /root/rust-alpha-overnight-20261111/state.json
export MAKEOPTS=-j3 FEATURES="$(portageq envvar FEATURES) -test"
set +e
emerge --ignore-default-opts --ask=n --color=n --oneshot --verbose --usepkg=n '=app-shells/nushell-0.116.0-r1::rust-alpha' > nushell-build.log 2>&1
rc=$?
set -e
if [[ $rc != 0 ]]; then
 printf '%s\n' '{"phase":"nushell_build_failed","sdk_revision":4,"campaign":"/root/rust-alpha-packages-r4-20261114"}' | tee state.json > /root/rust-alpha-overnight-20261111/state.json
 exit "$rc"
fi
/usr/bin/nu --version > nushell-version.log
printf '%s\n' '{"phase":"nushell_installed_smoke_pending","sdk_revision":4,"campaign":"/root/rust-alpha-packages-r4-20261114"}' | tee state.json > /root/rust-alpha-overnight-20261111/state.json
