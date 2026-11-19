from pathlib import Path
p=Path(__file__).resolve().parent
# Ordinary repr(C) structures: scalar, floating, mixed and indirect returns.
cases=[('Byte',[('a','i8')]),('Half',[('a','u16')]),('Word',[('a','u32')]),('Wide',[('a','u64')]),('Float',[('a','f32')]),('Double',[('a','f64')]),('Ints12',[('a','u32'),('b','u32'),('c','u32')]),('Pair',[('a','i64'),('b','f64')]),('Reverse',[('a','f64'),('b','i64')]),('Floats',[('a','f32'),('b','f64')]),('Triple',[('a','u64'),('b','u64'),('c','u64')]),('Quad',[('a','f64'),('b','i64'),('c','f64'),('d','u64')])]
ct={'i8':'int8_t','u16':'uint16_t','u32':'uint32_t','u64':'uint64_t','i64':'int64_t','f32':'float','f64':'double'}
c=['#include <stdint.h>','#include <stddef.h>','#include <assert.h>','#include <stdio.h>']
r=['#![allow(non_snake_case)]']
checks=[];c_checks=[]
for name,fields in cases:
 c += ['struct '+name+' { '+' '.join(ct[t]+' '+f+';' for f,t in fields)+' };']
 r += ['#[repr(C)] #[derive(Clone,Copy,Debug,PartialEq)] struct '+name+' { '+', '.join(f+':'+t for f,t in fields)+' }']
 for prefix in ['c','r']:
  body=' '.join('x.'+f+(' += 0.5;' if t.startswith('f') else ' ^= 3;') for f,t in fields)
  if prefix=='c':c+=['struct '+name+' c_'+name+'(struct '+name+' x) { '+body+' return x; }']
  else:r+=['extern "C" fn r_'+name+'(mut x:'+name+')->'+name+' { '+body+' x }']
 c+=['int check_'+name+'(struct '+name+' x, struct '+name+' (*cb)(struct '+name+')) { struct '+name+' a=c_'+name+'(x), b=cb(x); return '+' && '.join('a.'+f+' == b.'+f for f,t in fields)+'; }']
 c+=['size_t layout_'+name+'(int n) { switch(n) { case 0: return sizeof(struct '+name+'); case 1: return _Alignof(struct '+name+'); '+''.join('case '+str(i+2)+': return offsetof(struct '+name+','+f+');' for i,(f,t) in enumerate(fields))+' default: return (size_t)-1; }}']
 r+=['unsafe extern "C" { fn c_'+name+'(x:'+name+')->'+name+'; fn check_'+name+'(x:'+name+', cb:extern "C" fn('+name+')->'+name+')->i32; fn layout_'+name+'(n:i32)->usize; }']
 checks+=['assert_eq!(layout_'+name+'(0),size_of::<'+name+'>()); assert_eq!(layout_'+name+'(1),align_of::<'+name+'>());']
 for i,(f,t) in enumerate(fields):checks+=['assert_eq!(layout_'+name+'('+str(i+2)+'),offset_of!('+name+','+f+'));']
 for k in range(4):
  values={t:({'i8':[-128,-1,0,127],'u16':[0,32768,65535,1],'u32':[0,2147483648,4294967295,1],'u64':[0,9223372036854775808,18446744073709551615,1],'i64':[-9223372036854775808,-1,9223372036854775807,1],'f32':[-8.25,0.0,16.5,1024.25],'f64':[-8.25,0.0,16.5,1024.25]}[t][k]) for f,t in fields}
  rv=', '.join(f+':'+str(values[t])+t for f,t in fields)
  checks+=['let x='+name+'{'+rv+'}; assert_eq!(c_'+name+'(x),r_'+name+'(x)); assert_eq!(check_'+name+'(x,r_'+name+'),1);']
 c_checks+=['{struct '+name+' x={0}; assert(check_'+name+'(x,c_'+name+'));}']
# Twelve interleaved arguments exercise integer/float registers and stack slots.
args=[('a','i8'),('b','f64'),('c','u32'),('d','f32'),('e','i64'),('f','f64'),('g','u16'),('h','f64'),('i','i64'),('j','f32'),('k','u64'),('l','f64')]
cs=', '.join(ct[t]+' '+n for n,t in args);rs=', '.join(n+':'+t for n,t in args);ns=', '.join(n for n,t in args)
ce=' + '.join('(double)'+n for n,t in args);re=' + '.join(n+' as f64' for n,t in args)
c+=['double c_mixed('+cs+') { return '+ce+'; }','double call_mixed(double (*cb)('+cs+'), '+cs+') {return cb('+ns+');}']
r+=['extern "C" fn r_mixed('+rs+')->f64 { '+re+' }','unsafe extern "C" { fn c_mixed('+rs+')->f64; fn call_mixed(cb:extern "C" fn('+','.join(t for n,t in args)+')->f64,'+rs+')->f64; }']
vals='-128,2.5,2147483648,4.25,-12345,6.5,65535,8.5,-999,10.25,123456,12.5'
checks+=['assert_eq!(c_mixed('+vals+'),r_mixed('+vals+')); assert_eq!(call_mixed(r_mixed,'+vals+'),r_mixed('+vals+'));']
c+=['#ifdef REFERENCE_MAIN','int main(void) { '+''.join(c_checks)+' puts("PASS C reference: 12 aggregate families"); return 0; }','#endif']
r+=['fn main(){ use std::mem::{size_of,align_of,offset_of}; unsafe { '+ '\n'.join(checks)+' } println!("PASS Rust/C: 12 layouts, 48 aggregate cases in both directions, mixed register/stack arguments"); }']
(p/'abi.c').write_text('\n'.join(c)+'\n');(p/'abi.rs').write_text('\n'.join(r)+'\n')
