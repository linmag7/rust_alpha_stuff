use std::{env,process::Command,path::PathBuf};
fn main(){let o=PathBuf::from(env::var_os("OUT_DIR").unwrap());
assert!(Command::new("/usr/bin/gcc").env_remove("GCC_EXEC_PREFIX").env_remove("COMPILER_PATH").env_remove("LIBRARY_PATH").args(["-std=c11","-O2","-Wall","-Wextra","-c","probe.c","-o"]).arg(o.join("probe.o")).status().unwrap().success());
assert!(Command::new("/usr/bin/ar").arg("crs").arg(o.join("libprobe.a")).arg(o.join("probe.o")).status().unwrap().success());
println!("cargo:rustc-link-search=native={}",o.display());println!("cargo:rustc-link-lib=static=probe");println!("cargo:rerun-if-changed=probe.c");}
