use process_control::{ChildExt,Control};
use std::process::{Command,Stdio};
use std::time::Duration;
fn limits()->(libc::rlim_t,libc::rlim_t) {
 let mut r=std::mem::MaybeUninit::<libc::rlimit>::uninit();
 assert_eq!(unsafe{libc::getrlimit(libc::RLIMIT_AS as _,r.as_mut_ptr())},0);
 let r=unsafe{r.assume_init()};(r.rlim_cur,r.rlim_max)
}
fn main() {
 assert!(libc::RLIMIT_AS>=0);
 let before=limits();
 let child=Command::new(std::env::args().nth(1).unwrap()).stdout(Stdio::piped()).spawn().unwrap();
 let out=child.controlled_with_output().memory_limit(268435456).time_limit(Duration::from_secs(10)).terminate_for_timeout().wait().unwrap().expect("child timed out");
 assert!(out.status.success(),"{out:?}");
 assert_eq!(String::from_utf8(out.stdout).unwrap(),format!("{} 268435456 268435456\n",libc::RLIMIT_AS));
 assert_eq!(limits(),before,"parent limits changed");
 let child=Command::new("/bin/sleep").arg("2").stdout(Stdio::piped()).spawn().unwrap();
 assert!(child.controlled_with_output().time_limit(Duration::from_millis(100)).terminate_for_timeout().wait().unwrap().is_none());
 println!("PASS: crate sets child-only RLIMIT_AS checked by native C; parent unchanged; timeout/reap works");
}
