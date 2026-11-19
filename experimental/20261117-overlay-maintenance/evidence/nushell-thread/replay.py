from pathlib import Path
import re, shlex, subprocess, os
b=Path('/root/rust-alpha-packages-r4-20261114')
text=(b/'nushell-build.log').read_text()
cmd=re.findall(r'`(/opt/rust-alpha-experimental/bin/rustc --crate-name rustix [^`]+)`',text)[-1]
args=shlex.split(cmd)
out=b/'thread-replay';out.mkdir(exist_ok=False)
args[args.index('--out-dir')+1]=str(out)
# Retain the exact failing feature set and compile all code, to an isolated output.
env=os.environ.copy();env['TMPDIR']=str(out)
(b/'thread-replay-command.txt').write_text(shlex.join(args)+'\n')
with (b/'thread-replay.log').open('w') as log:
 r=subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,env=env)
(b/'thread-replay-exit-status').write_text(str(r.returncode)+'\n')
raise SystemExit(r.returncode)
