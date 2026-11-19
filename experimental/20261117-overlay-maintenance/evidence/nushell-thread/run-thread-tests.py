from pathlib import Path
import shlex,subprocess,os
b=Path('/root/rust-alpha-packages-r4-20261114')
assert (b/'thread-replay-exit-status').read_text().strip()=='0'
args=shlex.split((b/'thread-replay-command.txt').read_text())
lib=next((b/'thread-replay').glob('librustix-*.rlib'))
deps=[]
for i,a in enumerate(args):
 if a=='-L':deps.extend(args[i:i+2])
 if a=='--extern' and '=' in args[i+1]:deps.extend(['-L','dependency='+str(Path(args[i+1].split('=',1)[1]).parent)])
# Cargo's pipelined dependency paths contain both .rmeta and .rlib by this point.
base=['/opt/rust-alpha-experimental/bin/rustc','--edition=2021','-Cpanic=abort','-Clto=off','-Cllvm-args=-mieee','-Clinker=/opt/rust-alpha-experimental/bin/alpha-cc','-Clink-arg=-B/var/tmp/portage/app-shells/nushell-0.116.0-r1/temp/alpha-crt/']
env=os.environ.copy();env['TMPDIR']=str(b/'thread-replay')
for level in (0,2):
 for stem in ['check-uapi','check-thread-runtime']:
  extra=deps+['--extern','rustix='+str(lib)] if stem.endswith('runtime') else []
  cmd=base+[str(b/(stem+'.rs')),'-Copt-level='+str(level),'-o',str(b/(stem+'-O'+str(level)))]+extra
  subprocess.run(cmd,check=True,env=env)
  out=subprocess.check_output([str(b/(stem+'-O'+str(level)))],timeout=30,env=env,text=True)
  (b/(stem+'-O'+str(level)+'.log')).write_text(out)
  if stem=='check-uapi':assert out==(b/'alpha-thread-uapi.txt').read_text(),out
  print('O'+str(level),stem, 'PASS',out if stem.endswith('runtime') else '62 constants, clockid and both capability layouts match native C',flush=True)
