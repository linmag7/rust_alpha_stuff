from pathlib import Path
import shutil,difflib,subprocess
w=Path(__file__).resolve().parent
base=w/'rustix-compiler'; out=w/'patched'
if out.exists():shutil.rmtree(out)
shutil.copytree(base,out)
p=Path('rust_alpha_stuff/experimental/20261114-r4/overlay/eclass/alpha-rust/rustix-1.1.5.patch').resolve()
# Keep validated signal fix as the first part of the cumulative patch.
subprocess.run(['patch','-p1','--fuzz=0','-i',str(p)],cwd=out,check=True)
vals=dict(line.split('=') for line in (w/'alpha-thread-uapi.txt').read_text().splitlines())
names=(w/'constants.txt').read_text().splitlines()
module='''//! Minimal Linux UAPI data for the Alpha libc thread backend.
//!
//! Sources: linux/{capability,futex,sched}.h and asm-generic/posix_types.h.
//! Constants and repr(C) layouts are checked by the native check-uapi fixture.
//! This supplies data only: syscalls still use libc, with libc's Alpha numbers
//! and error conversion. It does not enable the linux-raw-sys backend.
#![allow(non_camel_case_types)]
pub(crate) mod general {
'''
for n in names:module+=f'    pub(crate) const {n}: u32 = {vals[n]};\n'
module+='''    pub(crate) type __kernel_clockid_t = i32;
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct __user_cap_header_struct {
        pub version: u32,
        pub pid: i32,
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct __user_cap_data_struct {
        pub effective: u32,
        pub permitted: u32,
        pub inheritable: u32,
    }
}
'''
(out/'src/backend/libc/thread/alpha_uapi.rs').write_text(module)
f=out/'src/backend/libc/thread/mod.rs';f.write_text('#[cfg(all(target_arch = "alpha", linux_kernel))]\npub(crate) mod alpha_uapi;\n'+f.read_text())
for rel in ['thread/setns.rs','thread/prctl.rs','thread/libcap.rs','backend/libc/thread/futex.rs','backend/libc/thread/syscalls.rs']:
 f=out/'src'/rel;s=f.read_text();lines=s.splitlines(keepends=True)
 # Place import after module inner doc comments/attributes, before the first use/cfg item.
 i=next(i for i,l in enumerate(lines) if l.startswith(('use ', '#[cfg')))
 lines.insert(i,'#[cfg(all(target_arch = "alpha", linux_kernel, libc))]\nuse crate::backend::thread::alpha_uapi as linux_raw_sys;\n\n')
 f.write_text(''.join(lines))
patch=''
for f in sorted(out.rglob('*.rs')):
 rel=f.relative_to(out);before=base/rel
 a=before.read_text() if before.exists() else ''
 b=f.read_text()
 if a!=b:patch+=''.join(difflib.unified_diff(a.splitlines(True),b.splitlines(True),fromfile='a/'+str(rel),tofile='b/'+str(rel)))
(w/'rustix-1.1.5.patch').write_text(patch)
# The already patched remote source needs only threading additions for exact replay.
signal=(out/'src/signal.rs').read_text()
# Exclude signal hunk from incremental patch.
parts=patch.split('--- a/')
(w/'thread-only.patch').write_text(''.join('--- a/'+s for s in parts[1:] if not s.startswith('src/signal.rs\n')))
print('constants',len(names),'patch bytes',len(patch))
