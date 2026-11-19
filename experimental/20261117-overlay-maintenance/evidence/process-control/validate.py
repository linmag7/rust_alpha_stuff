from pathlib import Path
import re,shlex,subprocess,os,shutil
b=Path('/root/rust-alpha-packages-r4-20261114');o=b/'process-control-validation';o.mkdir(exist_ok=False)
text=(b/'starship-build.log').read_text();cmd=re.findall(r'`(/opt/rust-alpha-experimental/bin/rustc --crate-name process_control [^`]+)`',text)[-1];args=shlex.split(cmd);src=next(Path(s) for s in args if s.endswith('/process_control-5.2.0/src/lib.rs'));root=src.parent.parent
shutil.copytree(root,o/'source-before')
subprocess.run(['patch','--batch','--fuzz=0','-p1','-i',str(b/'process_control-5.2.0.patch')],cwd=root,check=True)
args[args.index('--out-dir')+1]=str(o);env=os.environ.copy();env['TMPDIR']=str(o)
(o/'replay-command.txt').write_text(shlex.join(args)+'\n')
with (o/'replay.log').open('w') as log:subprocess.run(args,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
print('Exact process_control native replay PASS',flush=True)
lib=next(o.glob('libprocess_control-*.rlib'));deps=[];libc=None
for i,a in enumerate(args):
 if a=='-L':deps+=args[i:i+2]
 if a=='--extern' and '=' in args[i+1]:
  n,path=args[i+1].split('=',1);deps+=['-L','dependency='+str(Path(path).parent)]
  if n=='libc':libc=Path(path).with_suffix('.rlib')
assert libc and libc.exists()
subprocess.run(['/usr/bin/gcc','-Wall','-Werror',str(b/'process-control-child.c'),'-o',str(o/'child')],check=True)
for level in [0,2]:
 cmd=['/opt/rust-alpha-experimental/bin/rustc','--edition=2021',str(b/'process-control-runtime.rs'),'-Cpanic=abort','-Clto=off','-Copt-level='+str(level),'-Clinker=/opt/rust-alpha-experimental/bin/alpha-cc','-Clink-arg=-B/var/tmp/portage/app-shells/starship-1.27.0-r1/temp/alpha-crt/','--extern','process_control='+str(lib),'--extern','libc='+str(libc),'-o',str(o/f'probe-O{level}')]+deps
 subprocess.run(cmd,env=env,check=True)
 subprocess.run([str(o/f'probe-O{level}'),str(o/'child')],env=env,check=True,timeout=30)
 print('Native O'+str(level)+' PASS',flush=True)
