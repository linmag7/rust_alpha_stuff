use std::mem::{size_of,align_of,offset_of,MaybeUninit};
unsafe extern "C" {fn c_size()->usize;fn c_align()->usize;fn c_offset(n:u32)->usize;fn c_read(p:*const libc::statfs,a:*mut i64);fn c_query(p:*const libc::c_char,s:*mut libc::statfs)->i32;fn c_signed(p:*mut libc::statfs);}
fn values(s:&libc::statfs)->[i64;9]{[s.f_type as i64,s.f_bsize as i64,s.f_blocks as i64,s.f_bfree as i64,s.f_bavail as i64,s.f_files as i64,s.f_ffree as i64,s.f_namelen as i64,s.f_frsize as i64]}
fn main(){unsafe{
assert_eq!(c_size(),size_of::<libc::statfs>());assert_eq!(c_align(),align_of::<libc::statfs>());
let offsets=[offset_of!(libc::statfs,f_type),offset_of!(libc::statfs,f_bsize),offset_of!(libc::statfs,f_blocks),offset_of!(libc::statfs,f_bfree),offset_of!(libc::statfs,f_bavail),offset_of!(libc::statfs,f_files),offset_of!(libc::statfs,f_ffree),offset_of!(libc::statfs,f_namelen),offset_of!(libc::statfs,f_frsize)];
for (n,v) in offsets.into_iter().enumerate(){assert_eq!(c_offset(n as u32),v);}
for path in [c".",c"/proc",c"/dev"] {for through_c in [false,true]{let mut raw=MaybeUninit::<libc::statfs>::zeroed();let rc=if through_c {c_query(path.as_ptr(),raw.as_mut_ptr())}else{libc::statfs(path.as_ptr(),raw.as_mut_ptr())};assert_eq!(rc,0);let s=raw.assume_init();let mut cv=[0i64;9];c_read(&s,cv.as_mut_ptr());assert_eq!(values(&s),cv);assert!(s.f_bsize>0);}}
let mut raw=MaybeUninit::<libc::statfs>::zeroed();c_signed(raw.as_mut_ptr());let s=raw.assume_init();assert_eq!((s.f_blocks,s.f_bfree,s.f_bavail),(-1,-2,-3));
println!("PASS statfs: C/Rust size/alignment/9 offsets, both syscall paths on 3 filesystems, same-snapshot counters, signed boundary fields");}}
