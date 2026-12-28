use core::arch::asm;
use core::sync::atomic::{AtomicBool, Ordering};

pub(super) static USE_XSAVE: AtomicBool = AtomicBool::new(false);

/// Call on the desktop core after enabling SIMD. The standard save area
/// covers the x87, SSE and AVX components enabled by this kernel.
pub fn init_simd() {
    let caps = core::arch::x86_64::__cpuid(1);
    if caps.ecx & (1 << 27) != 0 {
        let bits: u32;
        unsafe {
            asm!("xgetbv",in("ecx") 0u32,out("eax") bits,out("edx") _,options(nostack,nomem));
        }
        USE_XSAVE.store(bits & 7 == 7, Ordering::Release);
    }
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub(super) struct FxState([u8; 832]);

pub(super) const CLEAN: FxState = {
    let mut state = [0u8; 832];
    state[0] = 0x7f;
    state[1] = 0x03;
    state[24] = 0x80;
    state[25] = 0x1f;
    FxState(state)
};

pub(super) static KERNEL_FX: FxState = CLEAN;

// Preserve the interrupted SIMD state before the first Rust instruction.
// XSAVE requires a zeroed header. Clear the full allocation so FXSAVE on an
// older CPU cannot leave uninitialized bytes in the copied context.
macro_rules! save_fx {
    () => {
        "
    cld
    sub rsp, 832
    and rsp, -64
    mov rdi, rsp
    mov ecx, 104
    xor eax, eax
    rep stosq
    cmp byte ptr [rip + {xsave}], 0
    je 5f
    mov eax, 7
    xor edx, edx
    xsave64 [rsp]
    jmp 6f
5:
    fxsave64 [rsp]
6:
"
    };
}

macro_rules! restore_fx {
    () => {
        "
    cmp byte ptr [rip + {xsave}], 0
    je 7f
    mov eax, 7
    xor edx, edx
    xrstor64 [rsp]
    jmp 8f
7:
    fxrstor64 [rsp]
8:
"
    };
}

pub(super) use {restore_fx, save_fx};
