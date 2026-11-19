use std::os::unix::fs::MetadataExt;
struct FileInformation(libc::stat);
impl FileInformation {
    pub fn number_of_links(&self) -> u64 {
        #[cfg(all(
            unix,
            not(target_vendor = "apple"),
            not(target_os = "aix"),
            not(target_os = "android"),
            not(target_os = "freebsd"),
            not(target_os = "haiku"),
            not(target_os = "netbsd"),
            not(target_os = "openbsd"),
            not(target_os = "illumos"),
            not(target_os = "solaris"),
            not(target_os = "cygwin"),
            not(target_arch = "aarch64"),
            not(target_arch = "riscv64"),
            not(target_arch = "loongarch64"),
            not(target_arch = "sparc64"),
            target_pointer_width = "64"
        ))]
        #[allow(clippy::useless_conversion)]
        return self.0.st_nlink.into();
        #[cfg(target_os = "wasi")]
        return self.0.st_nlink;
        #[cfg(all(
            unix,
            not(target_os = "haiku"),
            any(
                target_vendor = "apple",
                target_os = "android",
                target_os = "netbsd",
                target_os = "openbsd",
                target_os = "illumos",
                target_os = "solaris",
                target_os = "cygwin",
                target_arch = "aarch64",
                target_arch = "riscv64",
                target_arch = "loongarch64",
                target_arch = "sparc64",
                not(target_pointer_width = "64")
            )
        ))]
        return self.0.st_nlink.into();
        #[cfg(target_os = "freebsd")]
        return self.0.st_nlink;
        #[cfg(any(target_os = "aix", target_os = "haiku"))]
        return self.0.st_nlink.try_into().unwrap();
        #[cfg(windows)]
        return self.0.nNumberOfLinks as u64;
    }
}
fn main() {
 let root=std::env::args().nth(1).unwrap();
 let path=std::path::Path::new(&root).join("one");
 std::fs::write(&path,b"link test").unwrap();
 for expected in 1..=3 {
  if expected>1 { std::fs::hard_link(&path,std::path::Path::new(&root).join(format!("link{expected}"))).unwrap(); }
  let c=std::ffi::CString::new(path.to_str().unwrap()).unwrap();
  let mut stat=std::mem::MaybeUninit::<libc::stat>::uninit();
  assert_eq!(unsafe {libc::stat(c.as_ptr(),stat.as_mut_ptr())},0);
  let mut info=FileInformation(unsafe {stat.assume_init()});
  assert_eq!(std::mem::size_of_val(&info.0.st_nlink),4);
  assert_eq!(info.number_of_links(),expected);
  assert_eq!(info.number_of_links(),std::fs::metadata(&path).unwrap().nlink());
  for n in [0u32,1,0x80000000,u32::MAX] { info.0.st_nlink=n; assert_eq!(info.number_of_links(),u64::from(n)); }
 }
 println!("PASS: actual uucore method; native stat hard-link counts 1/2/3 and unsigned 32-bit boundaries");
}
