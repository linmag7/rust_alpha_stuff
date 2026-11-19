#!/usr/bin/env bash
set -euo pipefail
[[ $(hostname) == ansgar && $(uname -m) == alpha && $(cat /etc/machine-id) == 182a64e422855e1c38a75c516812d25b ]] || exit 2
b=/root/rust-alpha-packages-r4-20261114
mkdir "$b/starship-retry1-smoke-watcher-started" || exit 75
trap 'echo "$?" > "$b/starship-retry1-smoke-exit-status"' EXIT
for ((i=0;i<2880;i++)); do
 [[ -e $b/starship-retry1-exit-status ]] && break
 sleep 15
done
[[ -e $b/starship-retry1-exit-status && $(cat "$b/starship-retry1-exit-status") == 0 ]] || exit 2
exec 9>/root/rust-alpha-overnight-20261111/candidates.lock
flock 9
test -d /var/db/pkg/app-shells/starship-1.27.0-r1
set +e
python3 "$b/check-starship-runtime.py" > "$b/starship-retry1-runtime-smoke.log" 2>&1
rc=$?
set -e
if [[ $rc == 0 ]]; then
 phase=starship_validated
else
 phase=starship_smoke_failed
fi
printf '{"phase":"%s","sdk_revision":4,"campaign":"/root/rust-alpha-packages-r4-20261114"}\n' "$phase" | tee "$b/state.json" > /root/rust-alpha-overnight-20261111/state.json
exit "$rc"
