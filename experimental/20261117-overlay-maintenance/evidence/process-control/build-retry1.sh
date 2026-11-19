#!/bin/bash
set -euo pipefail
[[ $(hostname) == ansgar && $(uname -m) == alpha && $(cat /etc/machine-id) == 182a64e422855e1c38a75c516812d25b ]]
b=/root/rust-alpha-packages-r4-20261114
exec 9>/root/rust-alpha-overnight-20261111/candidates.lock
flock -n 9
! pgrep -x emerge
[[ $(cat "$b/nushell-smoke-final-exit-status") == 0 ]]
[[ $(cat "$b/maintenance-regressions-exit-status") == 0 ]]
test -d /var/db/pkg/dev-lang/rust-alpha-bin-1.102.0_pre20261111-r4
[[ $(cat "$b/starship-exit-status") == 1 ]]
[[ $(cat "$b/process-control-validation2-exit-status") == 0 ]]
mkdir "$b/starship-retry1-started"
trap 'echo "$?" > "$b/starship-retry1-exit-status"' EXIT
cd "$b"
cp -a /var/db/repos/rust-alpha/eclass "$b/eclass-before-starship-retry1"
mkdir starship-retry1-input
tar -xzf starship-retry1-overlay.tar.gz -C starship-retry1-input
cp -a starship-retry1-input/overlay/. /var/db/repos/rust-alpha/
cp starship-retry1-input/config/package.accept_keywords/rust-alpha-starship /etc/portage/package.accept_keywords/
cp starship-retry1-input/config/package.unmask/rust-alpha-starship /etc/portage/package.unmask/
distdir=$(portageq envvar DISTDIR); [[ $distdir = /* ]]
for n in starship-1.27.0.tar.gz starship-1.27.0-crates.tar.xz; do
 if [[ -e $distdir/$n ]]; then cmp "$n" "$distdir/$n"; else cp "$n" "$distdir/$n"; fi
done
emerge --ignore-default-opts --color=n --pretend --oneshot --verbose '=app-shells/starship-1.27.0-r1::rust-alpha' > starship-retry1-plan.log 2>&1
python3 - <<'PY'
rows=[l for l in open('starship-retry1-plan.log').read().splitlines() if l.startswith(('[ebuild','[binary'))]
assert len(rows)==1 and 'app-shells/starship-1.27.0-r1' in rows[0],rows
PY
printf '%s\n' '{"phase":"starship_retry1_building","sdk_revision":4,"jobs":3,"campaign":"/root/rust-alpha-packages-r4-20261114"}' | tee state.json > /root/rust-alpha-overnight-20261111/state.json
export MAKEOPTS=-j3 FEATURES="$(portageq envvar FEATURES) -test"
set +e
emerge --ignore-default-opts --ask=n --color=n --oneshot --verbose --usepkg=n '=app-shells/starship-1.27.0-r1::rust-alpha' > starship-retry1-build.log 2>&1
rc=$?
set -e
if [[ $rc != 0 ]]; then
 printf '%s\n' '{"phase":"starship_retry1_build_failed","sdk_revision":4,"campaign":"/root/rust-alpha-packages-r4-20261114"}' | tee state.json > /root/rust-alpha-overnight-20261111/state.json
 exit "$rc"
fi
/usr/bin/starship --version > starship-version.log
printf '%s\n' '{"phase":"starship_installed_smoke_pending","sdk_revision":4,"campaign":"/root/rust-alpha-packages-r4-20261114"}' | tee state.json > /root/rust-alpha-overnight-20261111/state.json
