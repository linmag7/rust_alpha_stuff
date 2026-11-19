use crossbeam_channel::{bounded,unbounded,after,at,tick,never,select,RecvTimeoutError,TryRecvError};
use std::time::{Duration,Instant};
fn main() {
 for cap in [0,1,8] {
  let (s,r)=bounded(cap);
  let h=std::thread::spawn(move||{for i in 0..100u64 {s.send([i,!i,i*3]).unwrap();}});
  for i in 0..100 {assert_eq!(r.recv().unwrap(),[i,!i,i*3]);} h.join().unwrap();assert!(r.recv().is_err());
 }
 let (s,r)=unbounded();s.send(vec![7u8;128]).unwrap();assert_eq!(r.try_recv().unwrap(),vec![7;128]);
 assert_eq!(r.recv_timeout(Duration::from_millis(1)),Err(RecvTimeoutError::Timeout));
 s.send(vec![3;24]).unwrap();select!{recv(r)->msg=>assert_eq!(msg.unwrap(),vec![3;24])};drop(s);assert_eq!(r.try_recv(),Err(TryRecvError::Disconnected));
 for r in [after(Duration::from_millis(1)),at(Instant::now()),tick(Duration::from_millis(1))] {
  let value=r.recv_timeout(Duration::from_secs(10)).unwrap();assert!(value<=Instant::now());
 }
 let r=tick(Duration::from_millis(1));select!{recv(r)->v=>{v.unwrap();},default(Duration::from_secs(10))=>panic!("timer selection")};
 assert_eq!(never::<[u64;3]>().recv_timeout(Duration::from_millis(1)),Err(RecvTimeoutError::Timeout));
 println!("PASS large bounded/rendezvous/unbounded messages, disconnect, timer, timeout, selection");
}
