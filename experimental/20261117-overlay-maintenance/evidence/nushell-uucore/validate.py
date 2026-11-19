from pathlib import Path
import os,re,shlex,subprocess,shutil
b=Path('/root/rust-alpha-packages-r4-20261114');w=b/'uucore-validation';w.mkdir(exist_ok=False)
text=(b/'nushell-retry1-build.log').read_text();cmd=re.findall(r'`(/opt/rust-alpha-experimental/bin/rustc --crate-name uucore [^`]+)`',text)[-1];args=shlex.split(cmd)
src=Path(args[args.index('--edition=2024')+1]);root=src.parent.parent.parent
assert root.name=='uucore-0.12.0',root
shutil.copytree(root,w/'source-before')
subprocess.run(['patch','-p1','--fuzz=0','-i',str(b/'uucore-0.12.0.patch')],cwd=root,check=True)
libarg=next(args[i+1].split('=',1)[1] for i,a in enumerate(args) if a=='--extern' and args[i+1].startswith('libc='))
libpath=Path(libarg).with_suffix('.rlib');assert libpath.exists(),libpath
common=['/opt/rust-alpha-experimental/bin/rustc','--edition=2021','-Cpanic=abort','-Clto=off','-Cllvm-args=-mieee','-Clinker=/opt/rust-alpha-experimental/bin/alpha-cc','-Clink-arg=-B/var/tmp/portage/app-shells/nushell-0.116.0-r1/temp/alpha-crt/','--extern','libc='+str(libpath)]
env=os.environ.copy();env['TMPDIR']=str(w)
r=subprocess.run(common+[str(b/'probe-baseline.rs'),'--emit=metadata','-o',str(w/'baseline.rmeta')],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
(w/'baseline.log').write_text(r.stdout);assert r.returncode!=0 and 'expected `u64`, found `u32`' in r.stdout,r.stdout
print('Baseline E0308 reproduced',flush=True)
for level in (0,2):
 subprocess.run(common+[str(b/'probe.rs'),'-Copt-level='+str(level),'-o',str(w/f'probe-O{level}')],env=env,check=True)
 fixture=w/f'fixture-O{level}';fixture.mkdir()
 subprocess.run([str(w/f'probe-O{level}'),str(fixture)],check=True,timeout=30)
# Exact original crate feature/type check, using its existing generated locale data.
locales=list(Path('/var/tmp/portage/app-shells/nushell-0.116.0-r1/work/alpha-target').rglob('embedded_locales.rs'))
assert len(locales)==1,locales
env.update(OUT_DIR=str(locales[0].parent),CARGO_PKG_VERSION='0.12.0',CARGO_MANIFEST_DIR=str(root))
args[args.index('--out-dir')+1]=str(w)
args=[('--emit=metadata' if a.startswith('--emit=') else a) for a in args]
(w/'replay-command.txt').write_text(shlex.join(args)+'\n')
with (w/'replay.log').open('w') as log:r=subprocess.run(args,env=env,stdout=log,stderr=subprocess.STDOUT)
assert r.returncode==0,(w/'replay.log').read_text()[-8000:]
print('Full uucore failing feature set metadata replay PASS',flush=True)
