#!/bin/bash
set -euo pipefail
[[ $(hostname) == ansgar && $(uname -m) == alpha && $(cat /etc/machine-id) == 182a64e422855e1c38a75c516812d25b ]]
b=/root/rust-alpha-crossbeam-20261116-retry1
cd "$b"
exec 9>/root/rust-alpha-overnight-20261111/candidates.lock
flock -n 9
! pgrep -x emerge
mkdir campaign-started
trap 'echo "$?" > campaign-exit-status' EXIT
python3 input/validate.py > channel-tests.log 2>&1
test -f channel-results/PASS.json
printf '%s\n' 0 > channel-tests-exit-status
mkdir backup
cp -a /usr/bin/starship backup/starship-r1
cp -a /var/db/repos/rust-alpha/app-shells/starship backup/recipe-r1
cp -a input/candidate-overlay/. /var/db/repos/rust-alpha/
printf '%s\n' '=app-shells/starship-1.27.0-r2::rust-alpha ~alpha' > /etc/portage/package.accept_keywords/rust-alpha-starship-crossbeam
printf '%s\n' '=app-shells/starship-1.27.0-r2::rust-alpha' > /etc/portage/package.unmask/rust-alpha-starship-crossbeam
emerge --ignore-default-opts --color=n --pretend --oneshot --verbose '=app-shells/starship-1.27.0-r2::rust-alpha' > plan.log 2>&1
python3 - <<'PY'
rows=[l for l in open('plan.log') if l.startswith(('[ebuild','[binary'))]
assert len(rows)==1 and 'starship-1.27.0-r2' in rows[0],rows
PY
printf '%s\n' '{"phase":"starship_crossbeam_candidate_building","sdk_revision":4,"campaign":"/root/rust-alpha-crossbeam-20261116-retry1"}' | tee state.json > /root/rust-alpha-overnight-20261111/state.json
export MAKEOPTS=-j3 FEATURES="$(portageq envvar FEATURES) -test"
emerge --ignore-default-opts --ask=n --color=n --oneshot --verbose --usepkg=n '=app-shells/starship-1.27.0-r2::rust-alpha' > build.log 2>&1
printf '%s\n' 0 > build-exit-status
python3 - <<'PY'
from pathlib import Path
s=Path('build.log').read_text()
assert 'Compiling gix v0.89.0' in s
assert 'Compiling crossbeam-channel v0.5.16' in s
assert "reading 24 bytes from a region of size 16" not in s
PY
python3 input/check-starship.py > starship-smoke.log 2>&1
printf '%s\n' 0 > starship-smoke-exit-status
printf '%s\n' '{"phase":"starship_crossbeam_candidate_validated_pending_recipe_promotion","sdk_revision":4,"campaign":"/root/rust-alpha-crossbeam-20261116-retry1"}' | tee state.json > /root/rust-alpha-overnight-20261111/state.json
