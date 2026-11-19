#!/usr/bin/env bash
set -euo pipefail
[[ $(hostname) == ansgar && $(uname -m) == alpha && $(cat /etc/machine-id) == 182a64e422855e1c38a75c516812d25b ]] || exit 2
b=/root/rust-alpha-packages-r4-20261114
exec 9>/root/rust-alpha-overnight-20261111/candidates.lock
flock -n 9 || exit 92
pgrep -x emerge >/dev/null && exit 93
test -d /var/db/pkg/dev-lang/rust-alpha-bin-1.102.0_pre20261111-r4
[[ $(cat /root/rust-alpha-release-r4/run-exit-status) == 0 ]]
mkdir "$b/nushell-retry2-started" || exit 94
trap 'echo "$?" > "$b/nushell-retry2-exit-status"' EXIT
cd "$b"
[[ $(cat "$b/nushell-retry1-exit-status") == 1 ]]
[[ $(cat "$b/uucore-validation-exit-status") == 0 ]]
[[ $(cat "$b/thread-replay-exit-status") == 0 ]]
[[ $(cat "$b/thread-runtime-exit-status") == 0 ]]
cp -a /var/db/repos/rust-alpha/eclass "$b/eclass-before-nushell-retry2"
mkdir retry2-input
tar -xzf retry2-overlay.tar.gz -C retry2-input
cp -a retry2-input/overlay/. /var/db/repos/rust-alpha/
emerge --ignore-default-opts --color=n --pretend --oneshot --verbose '=app-shells/nushell-0.116.0-r1::rust-alpha' > nushell-retry2-plan.log 2>&1
python3 - <<'PY'
rows=[s for s in open('nushell-retry2-plan.log').read().splitlines() if s.startswith(('[ebuild','[binary'))]
assert len(rows)==1 and 'app-shells/nushell-0.116.0-r1' in rows[0],rows
PY
printf '%s\n' '{"phase":"nushell_retry2_building","sdk_revision":4,"jobs":3,"campaign":"/root/rust-alpha-packages-r4-20261114"}' | tee state.json > /root/rust-alpha-overnight-20261111/state.json
export MAKEOPTS=-j3 FEATURES="$(portageq envvar FEATURES) -test"
set +e
emerge --ignore-default-opts --ask=n --color=n --oneshot --verbose --usepkg=n '=app-shells/nushell-0.116.0-r1::rust-alpha' > nushell-retry2-build.log 2>&1
rc=$?
set -e
if [[ $rc != 0 ]]; then
 printf '%s\n' '{"phase":"nushell_retry2_build_failed","sdk_revision":4,"campaign":"/root/rust-alpha-packages-r4-20261114"}' | tee state.json > /root/rust-alpha-overnight-20261111/state.json
 exit "$rc"
fi
/usr/bin/nu --version > nushell-version.log
printf '%s\n' '{"phase":"nushell_installed_smoke_pending","sdk_revision":4,"campaign":"/root/rust-alpha-packages-r4-20261114"}' | tee state.json > /root/rust-alpha-overnight-20261111/state.json
