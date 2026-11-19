#!/bin/bash
set -euo pipefail
[[ $(hostname) == ansgar && $(uname -m) == alpha && $(cat /etc/machine-id) == 182a64e422855e1c38a75c516812d25b ]]
b=/root/rust-alpha-maintenance-20261117
cd "$b"
exec 9>/root/rust-alpha-overnight-20261111/candidates.lock
flock -n 9
! pgrep -x emerge
mkdir campaign-started
trap 'echo "$?" > campaign-exit-status' EXIT
tar -xzf input.tar.gz
python3 input/validate.py > channel-tests.log 2>&1
echo 0 > channel-tests-exit-status
# Promotion is gated on the new version's channel tests and prior jj smoke.
[[ $(cat /root/rust-alpha-jj-20261116/runtime-exit-status) == 0 ]]
tar -xzf deployment.tar.gz
cp -a /var/db/repos/rust-alpha backup-overlay
cp -a /etc/portage/package.accept_keywords/rust-alpha-jj keywords-before
cp -a /etc/portage/package.unmask/rust-alpha-jj unmask-before
cp -a deployment/overlay/. /var/db/repos/rust-alpha/
cp deployment/config/package.accept_keywords/rust-alpha-jj /etc/portage/package.accept_keywords/
cp deployment/config/package.unmask/rust-alpha-jj /etc/portage/package.unmask/
emerge --ignore-default-opts --color=n --pretend --oneshot --verbose '=dev-vcs/jj-0.46.0-r2::rust-alpha' > plan.log 2>&1
python3 - <<'PY'
rows=[l for l in open('plan.log') if l.startswith(('[ebuild','[binary'))]
assert len(rows)==1 and 'dev-vcs/jj-0.46.0-r2' in rows[0],rows
PY
export MAKEOPTS=-j3 FEATURES="$(portageq envvar FEATURES) -test"
emerge --ignore-default-opts --ask=n --color=n --oneshot --verbose --usepkg=n '=dev-vcs/jj-0.46.0-r2::rust-alpha' > build.log 2>&1
echo 0 > build-exit-status
python3 input/check-runtime.py > runtime.log 2>&1
python3 - <<'PY'
from pathlib import Path
import bz2,json
b=Path('/usr/share/doc/jj-0.46.0-r2/docs/config-schema.json')
f=b if b.exists() else b.with_name(b.name+'.bz2')
assert f.is_file() and not f.is_symlink()
s=f.read_bytes(); s=bz2.decompress(s) if f.suffix=='.bz2' else s
json.loads(s)
Path('doc-check.log').write_text('PASS installed real JSON schema: '+str(f)+'\n')
PY
echo 0 > runtime-exit-status
printf '%s\n' '{"phase":"maintenance_20261117_validated_bundle_pending","sdk_revision":4}' > /root/rust-alpha-overnight-20261111/state.json
