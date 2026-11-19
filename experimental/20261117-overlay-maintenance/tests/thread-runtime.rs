use rustix::{thread as rt, io::Errno};
use std::sync::atomic::AtomicU32;
fn main() {
    let tid = rt::gettid();
    assert_eq!(tid.as_raw_nonzero().get() as u32, std::process::id());
    std::thread::spawn(move || assert_ne!(rt::gettid(),tid)).join().unwrap();
    let caps = rt::capabilities(None).unwrap();
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    for (name,bits) in [("CapEff:",caps.effective.bits()),("CapPrm:",caps.permitted.bits()),("CapInh:",caps.inheritable.bits())] {
        let field=status.lines().find(|s|s.starts_with(name)).unwrap().split_whitespace().nth(1).unwrap();
        assert_eq!(bits,u64::from_str_radix(field,16).unwrap());
    }
    rt::set_capabilities(None,caps).unwrap(); // same bits, disposable process only
    let old=rt::name().unwrap();
    rt::set_name(c"alpha-rustix").unwrap();
    assert_eq!(rt::name().unwrap().to_bytes(),b"alpha-rustix");
    rt::set_name(&old).unwrap();
    let cell=AtomicU32::new(0);
    assert_eq!(rt::futex::wait(&cell,rt::futex::Flags::PRIVATE,1,None),Err(Errno::AGAIN));
    let zero=rt::Timespec { tv_sec:0,tv_nsec:0 };
    assert_eq!(rt::futex::wait(&cell,rt::futex::Flags::PRIVATE,0,Some(&zero)),Err(Errno::TIMEDOUT));
    assert_eq!(rt::futex::wake(&cell,rt::futex::Flags::PRIVATE,1),Ok(0));
    let r=rt::futex::waitv(&[],rt::futex::WaitvFlags::empty(),None,rt::ClockId::Monotonic);
    assert!(r==Err(Errno::INVAL)||r==Err(Errno::NOSYS),"empty waitv: {r:?}");
    assert!(matches!(rt::nanosleep(&zero),rt::NanosleepRelativeResult::Ok));
    let bad=rt::Timespec {tv_sec:0,tv_nsec:1_000_000_000};
    assert!(matches!(rt::nanosleep(&bad),rt::NanosleepRelativeResult::Err(Errno::INVAL)));
    // A regular file cannot name a namespace. Never enter or unshare a namespace.
    use std::os::fd::AsFd;
    let file=std::fs::File::open("/dev/null").unwrap();
    assert!(rt::move_into_thread_name_spaces(file.as_fd(),rt::ThreadNameSpaceType::empty()).is_err());
    println!("PASS: tid/child, capability ABI, prctl name, futex errors/wake/waitv, nanosleep, invalid namespace");
}
