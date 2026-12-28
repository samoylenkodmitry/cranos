use alloc::string::String;
use core::arch::asm;
use core::sync::atomic::{AtomicU64, Ordering};

use cranos_runtime::wifi::crypto::hmac_sha1;
use cranos_runtime::wifi::profile::{WifiCredentials, WifiProfile};

use crate::cpu;

static NONCE_COUNTER: AtomicU64 = AtomicU64::new(1);

fn cpu_has_rdrand() -> bool {
    let ecx: u32;
    unsafe {
        asm!(
            "push rbx",
            "mov eax, 1",
            "cpuid",
            "pop rbx",
            out("ecx") ecx,
            out("eax") _,
            out("edx") _,
            options(nomem)
        );
    }
    (ecx & (1 << 30)) != 0
}

fn cpu_has_rdseed() -> bool {
    let max_leaf: u32;
    unsafe {
        asm!(
            "push rbx",
            "xor eax, eax",
            "cpuid",
            "pop rbx",
            out("eax") max_leaf,
            out("ecx") _,
            out("edx") _,
            options(nomem)
        );
    }
    if max_leaf < 7 {
        return false;
    }
    let ebx: u32;
    unsafe {
        asm!(
            "push rbx",
            "mov eax, 7",
            "xor ecx, ecx",
            "cpuid",
            "mov {ebx_out:e}, ebx",
            "pop rbx",
            ebx_out = out(reg) ebx,
            out("eax") _,
            out("ecx") _,
            out("edx") _,
            options(nomem)
        );
    }
    (ebx & (1 << 18)) != 0
}

fn read_rdseed64() -> Option<u64> {
    if !cpu_has_rdseed() {
        return None;
    }
    for _ in 0..32 {
        let mut val: u64;
        let ok: u8;
        unsafe {
            asm!(
                "rdseed {val}",
                "setc {ok}",
                val = out(reg) val,
                ok = out(reg_byte) ok,
                options(nomem, nostack)
            );
        }
        if ok != 0 {
            return Some(val);
        }
        core::hint::spin_loop();
    }
    None
}

fn read_rdrand64() -> Option<u64> {
    if !cpu_has_rdrand() {
        return None;
    }
    for _ in 0..32 {
        let mut val: u64;
        let ok: u8;
        unsafe {
            asm!(
                "rdrand {val}",
                "setc {ok}",
                val = out(reg) val,
                ok = out(reg_byte) ok,
                options(nomem, nostack)
            );
        }
        if ok != 0 {
            return Some(val);
        }
        core::hint::spin_loop();
    }
    None
}

fn read_hw_rng64() -> Option<u64> {
    read_rdseed64().or_else(read_rdrand64)
}

pub(super) fn generate_snonce(sta_mac: [u8; 6]) -> Result<[u8; 32], String> {
    let mut seed = [0u8; 64];
    for chunk in seed[..32].as_chunks_mut::<8>().0 {
        let v = read_hw_rng64().ok_or_else(|| {
            String::from("hardware RNG (RDSEED/RDRAND) unavailable for WPA2 SNonce")
        })?;
        *chunk = v.to_le_bytes();
    }
    seed[32..40].copy_from_slice(&cpu::now_nanos().to_le_bytes());
    seed[40..48].copy_from_slice(&NONCE_COUNTER.fetch_add(1, Ordering::Relaxed).to_le_bytes());
    seed[48..54].copy_from_slice(&sta_mac);
    let d1 = hmac_sha1(&seed[..32], &seed[32..]);
    let d2 = hmac_sha1(&seed[32..], &d1);
    let mut out = [0u8; 32];
    out[..20].copy_from_slice(&d1);
    out[20..32].copy_from_slice(&d2[..12]);
    Ok(out)
}

pub(super) fn snonce_for_profile(
    profile: &WifiProfile,
    sta_mac: [u8; 6],
) -> Result<[u8; 32], String> {
    match profile.credentials {
        WifiCredentials::Open => Ok([0u8; 32]),
        WifiCredentials::Wpa2Psk(_) => generate_snonce(sta_mac),
    }
}
