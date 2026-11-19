#!/usr/bin/env python3
"""Reusable, offline Alpha libc/thread/link-count regression runner."""
import argparse,fcntl,json,os,pathlib,platform,shutil,subprocess
p=argparse.ArgumentParser();p.add_argument('--sdk',type=pathlib.Path,default=pathlib.Path('/opt/rust-alpha-experimental'));p.add_argument('--vendor',type=pathlib.Path,required=True);p.add_argument('--output',type=pathlib.Path,required=True);p.add_argument('--lock',type=pathlib.Path,required=True);p.add_argument('--jobs',type=int,default=3);a=p.parse_args()
assert platform.machine()=='alpha','native Alpha only'
assert 1<=a.jobs<=3
here=pathlib.Path(__file__).resolve().parent;bank=here.parent/'overlay/eclass/alpha-rust';support=a.sdk/'share/rust-alpha-experimental/support'
a.vendor=a.vendor.resolve();a.output=a.output.resolve();a.sdk=a.sdk.resolve()
lock=a.lock.open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
a.output.mkdir(parents=True,exist_ok=False);o=a.output
os.environ['TMPDIR']=str(o);os.environ['CARGO_HOME']=str(o/'cargo-home');os.environ['CARGO_TARGET_DIR']=str(o/'target');os.environ['CARGO_INCREMENTAL']='0';os.environ['CARGO_PROFILE_DEV_PANIC']='abort';os.environ['CARGO_PROFILE_DEV_DEBUG']='0';os.environ['CARGO_PROFILE_DEV_LTO']='false'
crt=subprocess.check_output(['/usr/bin/gcc','-print-file-name=crtbegin.o'],text=True).strip();assert pathlib.Path(crt).is_absolute()
os.environ['RUSTFLAGS']='-Clink-arg=-B'+str(pathlib.Path(crt).parent)+'/'
def run(cmd,**kw):return subprocess.run([str(x) for x in cmd],check=True,**kw)
for name,source in [('rustix',support/'rustix-compiler'),('uucore',a.vendor/'uucore-0.12.0')]:
 version='1.1.5' if name=='rustix' else '0.12.0';dest=o/f'alpha-{name}-{version}';shutil.copytree(source,dest);run(['patch','--batch','--fuzz=0','-p1','-i',bank/f'{name}-{version}.patch'],cwd=dest)
(o/'src/bin').mkdir(parents=True)
for name,src in [('thread_runtime','thread-runtime.rs'),('uapi','check-uapi.rs')]:shutil.copyfile(here/src,o/'src/bin'/f'{name}.rs')
shutil.copyfile(o/'alpha-rustix-1.1.5/src/backend/libc/thread/alpha_uapi.rs',o/'src/bin/alpha_uapi.rs')
# Build the actual patched uucore method, not a hand-written replacement.
s=(o/'alpha-uucore-0.12.0/src/lib/features/fs.rs').read_text();i=s.index('    pub fn number_of_links(');j=s.index('\n    #[cfg(any(unix, target_os = "wasi"))]',i)
main=(here/'link-count-template.rs').read_text().split('fn main() {',1)[1]
(o/'src/bin/links.rs').write_text('use std::os::unix::fs::MetadataExt;\nstruct FileInformation(libc::stat);\nimpl FileInformation {\n'+s[i:j]+'}\nfn main() {'+main)
(o/'Cargo.toml').write_text('''[package]
name="alpha-compat-regressions"
version="0.0.0"
edition="2021"
autobins=false
[[bin]]
name="thread_runtime"
path="src/bin/thread_runtime.rs"
[[bin]]
name="uapi"
path="src/bin/uapi.rs"
[[bin]]
name="links"
path="src/bin/links.rs"
[dependencies]
libc="0.2"
rustix={version="=1.1.5",features=["thread","process","event","fs","net","param","pipe","stdio","system","termios"]}
''')
(o/'.cargo').mkdir();(o/'.cargo/config.toml').write_text('[source.crates-io]\nreplace-with="vendored"\n[source.vendored]\ndirectory='+json.dumps(str(a.vendor))+'\n')
cargo=[a.sdk/'bin/cargo-alpha','--config','patch.crates-io.rustix.path='+json.dumps(str(o/'alpha-rustix-1.1.5'))]
run(cargo+['generate-lockfile','--offline'],cwd=o)
with (o/'metadata.json').open('w') as f:run(cargo+['metadata','--offline','--locked','--format-version','1','--filter-platform','alphaev6-unknown-linux-gnu'],cwd=o,stdout=f)
run(['python3',bank/'check-dependencies.py',o/'metadata.json',o])
run(['/usr/bin/gcc','-Wall','-Werror',here/'check-uapi.c','-o',o/'check-uapi-c'])
expected=subprocess.check_output([str(o/'check-uapi-c')]);(o/'c-uapi.log').write_bytes(expected)
for level in [0,2]:
 os.environ['CARGO_PROFILE_DEV_OPT_LEVEL']=str(level)
 run(cargo+['build','--offline','--locked','--bins','-j',str(a.jobs)],cwd=o)
 result=subprocess.check_output([str(o/'target/debug/uapi')],timeout=30);assert result==expected,'C/Rust UAPI mismatch';(o/f'uapi-O{level}.log').write_bytes(result)
 run([o/'target/debug/thread_runtime'],timeout=30)
 fixture=o/f'links-O{level}';fixture.mkdir();run([o/'target/debug/links',fixture],timeout=30)
 print(f'PASS native O{level}: threading, UAPI layout/constants, actual uucore link counts',flush=True)
(o/'PASS').write_text('Focused native regressions passed; not full suites.\n')
print('Alpha compatibility regressions: PASS',flush=True)
