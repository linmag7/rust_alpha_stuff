#![allow(non_snake_case)]
#[repr(C)] #[derive(Clone,Copy,Debug,PartialEq)] struct Byte { a:i8 }
extern "C" fn r_Byte(mut x:Byte)->Byte { x.a ^= 3; x }
unsafe extern "C" { fn c_Byte(x:Byte)->Byte; fn check_Byte(x:Byte, cb:extern "C" fn(Byte)->Byte)->i32; fn layout_Byte(n:i32)->usize; }
#[repr(C)] #[derive(Clone,Copy,Debug,PartialEq)] struct Half { a:u16 }
extern "C" fn r_Half(mut x:Half)->Half { x.a ^= 3; x }
unsafe extern "C" { fn c_Half(x:Half)->Half; fn check_Half(x:Half, cb:extern "C" fn(Half)->Half)->i32; fn layout_Half(n:i32)->usize; }
#[repr(C)] #[derive(Clone,Copy,Debug,PartialEq)] struct Word { a:u32 }
extern "C" fn r_Word(mut x:Word)->Word { x.a ^= 3; x }
unsafe extern "C" { fn c_Word(x:Word)->Word; fn check_Word(x:Word, cb:extern "C" fn(Word)->Word)->i32; fn layout_Word(n:i32)->usize; }
#[repr(C)] #[derive(Clone,Copy,Debug,PartialEq)] struct Wide { a:u64 }
extern "C" fn r_Wide(mut x:Wide)->Wide { x.a ^= 3; x }
unsafe extern "C" { fn c_Wide(x:Wide)->Wide; fn check_Wide(x:Wide, cb:extern "C" fn(Wide)->Wide)->i32; fn layout_Wide(n:i32)->usize; }
#[repr(C)] #[derive(Clone,Copy,Debug,PartialEq)] struct Float { a:f32 }
extern "C" fn r_Float(mut x:Float)->Float { x.a += 0.5; x }
unsafe extern "C" { fn c_Float(x:Float)->Float; fn check_Float(x:Float, cb:extern "C" fn(Float)->Float)->i32; fn layout_Float(n:i32)->usize; }
#[repr(C)] #[derive(Clone,Copy,Debug,PartialEq)] struct Double { a:f64 }
extern "C" fn r_Double(mut x:Double)->Double { x.a += 0.5; x }
unsafe extern "C" { fn c_Double(x:Double)->Double; fn check_Double(x:Double, cb:extern "C" fn(Double)->Double)->i32; fn layout_Double(n:i32)->usize; }
#[repr(C)] #[derive(Clone,Copy,Debug,PartialEq)] struct Ints12 { a:u32, b:u32, c:u32 }
extern "C" fn r_Ints12(mut x:Ints12)->Ints12 { x.a ^= 3; x.b ^= 3; x.c ^= 3; x }
unsafe extern "C" { fn c_Ints12(x:Ints12)->Ints12; fn check_Ints12(x:Ints12, cb:extern "C" fn(Ints12)->Ints12)->i32; fn layout_Ints12(n:i32)->usize; }
#[repr(C)] #[derive(Clone,Copy,Debug,PartialEq)] struct Pair { a:i64, b:f64 }
extern "C" fn r_Pair(mut x:Pair)->Pair { x.a ^= 3; x.b += 0.5; x }
unsafe extern "C" { fn c_Pair(x:Pair)->Pair; fn check_Pair(x:Pair, cb:extern "C" fn(Pair)->Pair)->i32; fn layout_Pair(n:i32)->usize; }
#[repr(C)] #[derive(Clone,Copy,Debug,PartialEq)] struct Reverse { a:f64, b:i64 }
extern "C" fn r_Reverse(mut x:Reverse)->Reverse { x.a += 0.5; x.b ^= 3; x }
unsafe extern "C" { fn c_Reverse(x:Reverse)->Reverse; fn check_Reverse(x:Reverse, cb:extern "C" fn(Reverse)->Reverse)->i32; fn layout_Reverse(n:i32)->usize; }
#[repr(C)] #[derive(Clone,Copy,Debug,PartialEq)] struct Floats { a:f32, b:f64 }
extern "C" fn r_Floats(mut x:Floats)->Floats { x.a += 0.5; x.b += 0.5; x }
unsafe extern "C" { fn c_Floats(x:Floats)->Floats; fn check_Floats(x:Floats, cb:extern "C" fn(Floats)->Floats)->i32; fn layout_Floats(n:i32)->usize; }
#[repr(C)] #[derive(Clone,Copy,Debug,PartialEq)] struct Triple { a:u64, b:u64, c:u64 }
extern "C" fn r_Triple(mut x:Triple)->Triple { x.a ^= 3; x.b ^= 3; x.c ^= 3; x }
unsafe extern "C" { fn c_Triple(x:Triple)->Triple; fn check_Triple(x:Triple, cb:extern "C" fn(Triple)->Triple)->i32; fn layout_Triple(n:i32)->usize; }
#[repr(C)] #[derive(Clone,Copy,Debug,PartialEq)] struct Quad { a:f64, b:i64, c:f64, d:u64 }
extern "C" fn r_Quad(mut x:Quad)->Quad { x.a += 0.5; x.b ^= 3; x.c += 0.5; x.d ^= 3; x }
unsafe extern "C" { fn c_Quad(x:Quad)->Quad; fn check_Quad(x:Quad, cb:extern "C" fn(Quad)->Quad)->i32; fn layout_Quad(n:i32)->usize; }
extern "C" fn r_mixed(a:i8, b:f64, c:u32, d:f32, e:i64, f:f64, g:u16, h:f64, i:i64, j:f32, k:u64, l:f64)->f64 { a as f64 + b as f64 + c as f64 + d as f64 + e as f64 + f as f64 + g as f64 + h as f64 + i as f64 + j as f64 + k as f64 + l as f64 }
unsafe extern "C" { fn c_mixed(a:i8, b:f64, c:u32, d:f32, e:i64, f:f64, g:u16, h:f64, i:i64, j:f32, k:u64, l:f64)->f64; fn call_mixed(cb:extern "C" fn(i8,f64,u32,f32,i64,f64,u16,f64,i64,f32,u64,f64)->f64,a:i8, b:f64, c:u32, d:f32, e:i64, f:f64, g:u16, h:f64, i:i64, j:f32, k:u64, l:f64)->f64; }
fn main(){ use std::mem::{size_of,align_of,offset_of}; unsafe { assert_eq!(layout_Byte(0),size_of::<Byte>()); assert_eq!(layout_Byte(1),align_of::<Byte>());
assert_eq!(layout_Byte(2),offset_of!(Byte,a));
let x=Byte{a:-128i8}; assert_eq!(c_Byte(x),r_Byte(x)); assert_eq!(check_Byte(x,r_Byte),1);
let x=Byte{a:-1i8}; assert_eq!(c_Byte(x),r_Byte(x)); assert_eq!(check_Byte(x,r_Byte),1);
let x=Byte{a:0i8}; assert_eq!(c_Byte(x),r_Byte(x)); assert_eq!(check_Byte(x,r_Byte),1);
let x=Byte{a:127i8}; assert_eq!(c_Byte(x),r_Byte(x)); assert_eq!(check_Byte(x,r_Byte),1);
assert_eq!(layout_Half(0),size_of::<Half>()); assert_eq!(layout_Half(1),align_of::<Half>());
assert_eq!(layout_Half(2),offset_of!(Half,a));
let x=Half{a:0u16}; assert_eq!(c_Half(x),r_Half(x)); assert_eq!(check_Half(x,r_Half),1);
let x=Half{a:32768u16}; assert_eq!(c_Half(x),r_Half(x)); assert_eq!(check_Half(x,r_Half),1);
let x=Half{a:65535u16}; assert_eq!(c_Half(x),r_Half(x)); assert_eq!(check_Half(x,r_Half),1);
let x=Half{a:1u16}; assert_eq!(c_Half(x),r_Half(x)); assert_eq!(check_Half(x,r_Half),1);
assert_eq!(layout_Word(0),size_of::<Word>()); assert_eq!(layout_Word(1),align_of::<Word>());
assert_eq!(layout_Word(2),offset_of!(Word,a));
let x=Word{a:0u32}; assert_eq!(c_Word(x),r_Word(x)); assert_eq!(check_Word(x,r_Word),1);
let x=Word{a:2147483648u32}; assert_eq!(c_Word(x),r_Word(x)); assert_eq!(check_Word(x,r_Word),1);
let x=Word{a:4294967295u32}; assert_eq!(c_Word(x),r_Word(x)); assert_eq!(check_Word(x,r_Word),1);
let x=Word{a:1u32}; assert_eq!(c_Word(x),r_Word(x)); assert_eq!(check_Word(x,r_Word),1);
assert_eq!(layout_Wide(0),size_of::<Wide>()); assert_eq!(layout_Wide(1),align_of::<Wide>());
assert_eq!(layout_Wide(2),offset_of!(Wide,a));
let x=Wide{a:0u64}; assert_eq!(c_Wide(x),r_Wide(x)); assert_eq!(check_Wide(x,r_Wide),1);
let x=Wide{a:9223372036854775808u64}; assert_eq!(c_Wide(x),r_Wide(x)); assert_eq!(check_Wide(x,r_Wide),1);
let x=Wide{a:18446744073709551615u64}; assert_eq!(c_Wide(x),r_Wide(x)); assert_eq!(check_Wide(x,r_Wide),1);
let x=Wide{a:1u64}; assert_eq!(c_Wide(x),r_Wide(x)); assert_eq!(check_Wide(x,r_Wide),1);
assert_eq!(layout_Float(0),size_of::<Float>()); assert_eq!(layout_Float(1),align_of::<Float>());
assert_eq!(layout_Float(2),offset_of!(Float,a));
let x=Float{a:-8.25f32}; assert_eq!(c_Float(x),r_Float(x)); assert_eq!(check_Float(x,r_Float),1);
let x=Float{a:0.0f32}; assert_eq!(c_Float(x),r_Float(x)); assert_eq!(check_Float(x,r_Float),1);
let x=Float{a:16.5f32}; assert_eq!(c_Float(x),r_Float(x)); assert_eq!(check_Float(x,r_Float),1);
let x=Float{a:1024.25f32}; assert_eq!(c_Float(x),r_Float(x)); assert_eq!(check_Float(x,r_Float),1);
assert_eq!(layout_Double(0),size_of::<Double>()); assert_eq!(layout_Double(1),align_of::<Double>());
assert_eq!(layout_Double(2),offset_of!(Double,a));
let x=Double{a:-8.25f64}; assert_eq!(c_Double(x),r_Double(x)); assert_eq!(check_Double(x,r_Double),1);
let x=Double{a:0.0f64}; assert_eq!(c_Double(x),r_Double(x)); assert_eq!(check_Double(x,r_Double),1);
let x=Double{a:16.5f64}; assert_eq!(c_Double(x),r_Double(x)); assert_eq!(check_Double(x,r_Double),1);
let x=Double{a:1024.25f64}; assert_eq!(c_Double(x),r_Double(x)); assert_eq!(check_Double(x,r_Double),1);
assert_eq!(layout_Ints12(0),size_of::<Ints12>()); assert_eq!(layout_Ints12(1),align_of::<Ints12>());
assert_eq!(layout_Ints12(2),offset_of!(Ints12,a));
assert_eq!(layout_Ints12(3),offset_of!(Ints12,b));
assert_eq!(layout_Ints12(4),offset_of!(Ints12,c));
let x=Ints12{a:0u32, b:0u32, c:0u32}; assert_eq!(c_Ints12(x),r_Ints12(x)); assert_eq!(check_Ints12(x,r_Ints12),1);
let x=Ints12{a:2147483648u32, b:2147483648u32, c:2147483648u32}; assert_eq!(c_Ints12(x),r_Ints12(x)); assert_eq!(check_Ints12(x,r_Ints12),1);
let x=Ints12{a:4294967295u32, b:4294967295u32, c:4294967295u32}; assert_eq!(c_Ints12(x),r_Ints12(x)); assert_eq!(check_Ints12(x,r_Ints12),1);
let x=Ints12{a:1u32, b:1u32, c:1u32}; assert_eq!(c_Ints12(x),r_Ints12(x)); assert_eq!(check_Ints12(x,r_Ints12),1);
assert_eq!(layout_Pair(0),size_of::<Pair>()); assert_eq!(layout_Pair(1),align_of::<Pair>());
assert_eq!(layout_Pair(2),offset_of!(Pair,a));
assert_eq!(layout_Pair(3),offset_of!(Pair,b));
let x=Pair{a:-9223372036854775808i64, b:-8.25f64}; assert_eq!(c_Pair(x),r_Pair(x)); assert_eq!(check_Pair(x,r_Pair),1);
let x=Pair{a:-1i64, b:0.0f64}; assert_eq!(c_Pair(x),r_Pair(x)); assert_eq!(check_Pair(x,r_Pair),1);
let x=Pair{a:9223372036854775807i64, b:16.5f64}; assert_eq!(c_Pair(x),r_Pair(x)); assert_eq!(check_Pair(x,r_Pair),1);
let x=Pair{a:1i64, b:1024.25f64}; assert_eq!(c_Pair(x),r_Pair(x)); assert_eq!(check_Pair(x,r_Pair),1);
assert_eq!(layout_Reverse(0),size_of::<Reverse>()); assert_eq!(layout_Reverse(1),align_of::<Reverse>());
assert_eq!(layout_Reverse(2),offset_of!(Reverse,a));
assert_eq!(layout_Reverse(3),offset_of!(Reverse,b));
let x=Reverse{a:-8.25f64, b:-9223372036854775808i64}; assert_eq!(c_Reverse(x),r_Reverse(x)); assert_eq!(check_Reverse(x,r_Reverse),1);
let x=Reverse{a:0.0f64, b:-1i64}; assert_eq!(c_Reverse(x),r_Reverse(x)); assert_eq!(check_Reverse(x,r_Reverse),1);
let x=Reverse{a:16.5f64, b:9223372036854775807i64}; assert_eq!(c_Reverse(x),r_Reverse(x)); assert_eq!(check_Reverse(x,r_Reverse),1);
let x=Reverse{a:1024.25f64, b:1i64}; assert_eq!(c_Reverse(x),r_Reverse(x)); assert_eq!(check_Reverse(x,r_Reverse),1);
assert_eq!(layout_Floats(0),size_of::<Floats>()); assert_eq!(layout_Floats(1),align_of::<Floats>());
assert_eq!(layout_Floats(2),offset_of!(Floats,a));
assert_eq!(layout_Floats(3),offset_of!(Floats,b));
let x=Floats{a:-8.25f32, b:-8.25f64}; assert_eq!(c_Floats(x),r_Floats(x)); assert_eq!(check_Floats(x,r_Floats),1);
let x=Floats{a:0.0f32, b:0.0f64}; assert_eq!(c_Floats(x),r_Floats(x)); assert_eq!(check_Floats(x,r_Floats),1);
let x=Floats{a:16.5f32, b:16.5f64}; assert_eq!(c_Floats(x),r_Floats(x)); assert_eq!(check_Floats(x,r_Floats),1);
let x=Floats{a:1024.25f32, b:1024.25f64}; assert_eq!(c_Floats(x),r_Floats(x)); assert_eq!(check_Floats(x,r_Floats),1);
assert_eq!(layout_Triple(0),size_of::<Triple>()); assert_eq!(layout_Triple(1),align_of::<Triple>());
assert_eq!(layout_Triple(2),offset_of!(Triple,a));
assert_eq!(layout_Triple(3),offset_of!(Triple,b));
assert_eq!(layout_Triple(4),offset_of!(Triple,c));
let x=Triple{a:0u64, b:0u64, c:0u64}; assert_eq!(c_Triple(x),r_Triple(x)); assert_eq!(check_Triple(x,r_Triple),1);
let x=Triple{a:9223372036854775808u64, b:9223372036854775808u64, c:9223372036854775808u64}; assert_eq!(c_Triple(x),r_Triple(x)); assert_eq!(check_Triple(x,r_Triple),1);
let x=Triple{a:18446744073709551615u64, b:18446744073709551615u64, c:18446744073709551615u64}; assert_eq!(c_Triple(x),r_Triple(x)); assert_eq!(check_Triple(x,r_Triple),1);
let x=Triple{a:1u64, b:1u64, c:1u64}; assert_eq!(c_Triple(x),r_Triple(x)); assert_eq!(check_Triple(x,r_Triple),1);
assert_eq!(layout_Quad(0),size_of::<Quad>()); assert_eq!(layout_Quad(1),align_of::<Quad>());
assert_eq!(layout_Quad(2),offset_of!(Quad,a));
assert_eq!(layout_Quad(3),offset_of!(Quad,b));
assert_eq!(layout_Quad(4),offset_of!(Quad,c));
assert_eq!(layout_Quad(5),offset_of!(Quad,d));
let x=Quad{a:-8.25f64, b:-9223372036854775808i64, c:-8.25f64, d:0u64}; assert_eq!(c_Quad(x),r_Quad(x)); assert_eq!(check_Quad(x,r_Quad),1);
let x=Quad{a:0.0f64, b:-1i64, c:0.0f64, d:9223372036854775808u64}; assert_eq!(c_Quad(x),r_Quad(x)); assert_eq!(check_Quad(x,r_Quad),1);
let x=Quad{a:16.5f64, b:9223372036854775807i64, c:16.5f64, d:18446744073709551615u64}; assert_eq!(c_Quad(x),r_Quad(x)); assert_eq!(check_Quad(x,r_Quad),1);
let x=Quad{a:1024.25f64, b:1i64, c:1024.25f64, d:1u64}; assert_eq!(c_Quad(x),r_Quad(x)); assert_eq!(check_Quad(x,r_Quad),1);
assert_eq!(c_mixed(-128,2.5,2147483648,4.25,-12345,6.5,65535,8.5,-999,10.25,123456,12.5),r_mixed(-128,2.5,2147483648,4.25,-12345,6.5,65535,8.5,-999,10.25,123456,12.5)); assert_eq!(call_mixed(r_mixed,-128,2.5,2147483648,4.25,-12345,6.5,65535,8.5,-999,10.25,123456,12.5),r_mixed(-128,2.5,2147483648,4.25,-12345,6.5,65535,8.5,-999,10.25,123456,12.5)); } println!("PASS Rust/C: 12 layouts, 48 aggregate cases in both directions, mixed register/stack arguments"); }
