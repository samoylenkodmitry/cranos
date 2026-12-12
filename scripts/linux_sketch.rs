//! A small Linux application for the CranOS guest window. The guest compiles
//! this file with rustc and links it as a static Linux executable.
#![no_std]
#![no_main]

use core::arch::{asm, global_asm};

global_asm!(".global _start", "_start:", "call sketch", "ud2");
const W: usize = 384;
const H: usize = 224;
const COLORS: [u32; 8] = [
    0xff302317, 0xffbada41, 0xfffaad63, 0xfffa91bb, 0xff8076fc, 0xff4eb4fd, 0xff83e0ac, 0xfff8f6f2,
];

fn exit(code: usize) -> ! {
    unsafe { asm!("syscall", in("rax") 60usize, in("rdi") code, options(noreturn)) }
}

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    exit(1)
}

fn call(op: u64, ptr: usize, dims: u64, stride: usize) -> u64 {
    let mut result = op;
    unsafe {
        asm!("xchg rbx, rsi", "vmmcall", "xchg rbx, rsi",
            inout("rax") result, in("rsi") ptr, in("rcx") dims, in("rdx") stride);
    }
    result
}

#[unsafe(no_mangle)]
pub extern "C" fn sketch() -> ! {
    let mut grid = [0usize; 24 * 12];
    // The numbers are palette indices. Every tile of this landscape is editable.
    for (y, row) in [
        b"000000000000000000000000",
        b"000000000000000005500000",
        b"000000000000000055550000",
        b"000000070000000055550000",
        b"000000777000070005500000",
        b"000002272200777000000000",
        b"000022222202272200000000",
        b"000222222112222220001000",
        b"001111111111122111111100",
        b"011111661111111116661110",
        b"111116666111111666666111",
        b"000000000000000000000000",
    ]
    .iter()
    .enumerate()
    {
        for (x, &color) in row.iter().enumerate() {
            grid[24 * y + x] = (color - b'0') as usize;
        }
    }
    let (mut x, mut y, mut color) = (3usize, 4usize, 5usize);
    let mut pressed = false;
    let mut draw = true;
    let mut frame = core::mem::MaybeUninit::<[u32; W * H]>::uninit();
    loop {
        if draw {
            for py in 0..H {
                for px in 0..W {
                    let (tx, ty) = (px / 16, py / 16);
                    let pixel = if py >= 192 {
                        if py < 197 && px / 48 == color {
                            0xffffffff
                        } else if py < 200 || py >= 221 || px % 48 < 3 {
                            0xff1b100b
                        } else {
                            COLORS[px / 48]
                        }
                    } else if tx == x
                        && ty == y
                        && (px % 16 < 2 || py % 16 < 2 || px % 16 >= 14 || py % 16 >= 14)
                    {
                        0xffffffff
                    } else if px % 16 == 0 || py % 16 == 0 {
                        0xff473425
                    } else {
                        COLORS[grid[ty * 24 + tx]]
                    };
                    unsafe {
                        frame
                            .as_mut_ptr()
                            .cast::<u32>()
                            .add(py * W + px)
                            .write(pixel)
                    };
                }
            }
            if call(
                0xc4a00004,
                frame.as_ptr() as usize,
                ((W as u64) << 32) | H as u64,
                W * 4,
            ) != 0
            {
                exit(2);
            }
            draw = false;
        }
        let ev = call(0xc4a00002, 0, 0, 0);
        let a = ((ev >> 24) & 0xffffff) as usize;
        let b = (ev & 0xffffff) as usize;
        match ev >> 48 {
            1 => {
                x = a.min(W - 1) / 16;
                y = b.min(H - 1) / 16;
            }
            2 if a == 272 => pressed = b != 0,
            3 if b != 0 => match a {
                1 => exit(0),
                2..=9 => color = a - 2,
                103 => y = y.saturating_sub(1),
                108 => y = (y + 1).min(11),
                105 => x = x.saturating_sub(1),
                106 => x = (x + 1).min(23),
                57 | 28 if y < 12 => grid[y * 24 + x] = color,
                _ => continue,
            },
            6 if a == 0 => pressed = false,
            _ => continue,
        }
        if pressed {
            if y < 12 {
                grid[y * 24 + x] = color;
            } else {
                color = x / 3;
            }
        }
        draw = true;
    }
}

// This minimal guest has no C runtime.
#[unsafe(no_mangle)]
unsafe extern "C" fn memset(dst: *mut u8, value: i32, n: usize) -> *mut u8 {
    for i in 0..n {
        unsafe { dst.add(i).write_volatile(value as u8) };
    }
    dst
}
