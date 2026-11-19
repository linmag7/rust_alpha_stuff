from pathlib import Path
w=Path(__file__).resolve().parent
s='#![allow(dead_code)]\n#[path="alpha_uapi.rs"] mod alpha_uapi;\nuse alpha_uapi::general::*;\nuse std::mem::{size_of,align_of,offset_of};\nfn main() {\n'
for n in (w/'constants.txt').read_text().splitlines():s+=f'println!("{n}={{}}",{n});\n'
for t,fields in [('__user_cap_header_struct',['version','pid']),('__user_cap_data_struct',['effective','permitted','inheritable'])]:
 s+=f'println!("sizeof_{t}={{}}\\nalignof_{t}={{}}",size_of::<{t}>(),align_of::<{t}>());\n'
 for f in fields:s+=f'println!("offset_{t}_{f}={{}}",offset_of!({t},{f}));\n'
s+='println!("sizeof_clockid={}",size_of::<__kernel_clockid_t>());\n}\n'
(w/'check-uapi.rs').write_text(s)
