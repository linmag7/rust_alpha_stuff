#![no_std]

extern "Rust" {
    fn visit(buf: &mut [u8; 256], tag: u8);
}

struct Guard<'a>(&'a mut [u8; 256]);

impl Drop for Guard<'_> {
    fn drop(&mut self) {
        unsafe { self.0.as_ptr().read_volatile(); }
    }
}

fn inner(buf: &mut [u8; 256], tag: u8) {
    let g = Guard(buf);
    unsafe { visit(g.0, tag) }
}

fn outer(buf: &mut [u8; 256], tag: u8) {
    let g = Guard(buf);
    inner(g.0, tag);
}

#[no_mangle]
pub fn example(tag: u8) {
    match tag {
        0 => outer(&mut [0; 256], 0),
        1 => outer(&mut [0; 256], 1),
        2 => outer(&mut [0; 256], 2),
        _ => outer(&mut [0; 256], 3),
    }
}
