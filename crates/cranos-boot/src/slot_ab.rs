//! A/B UEFI kernel slot loader with SHA-256 verification and automatic rollback.
//!
//! Slot A is the immutable embedded kernel inside `cranos.efi`. Slot B lives on
//! the FAT32 ESP at `\EFI\cranos\CRANOS_B.ELF` accompanied by `\EFI\cranos\SLOTB.MET`:
//! ```text
//! tries=1
//! promoted=0
//! size=12345678
//! sha256=<64 hex chars>
//! ```
//! When `promoted == 0` and `tries > 0`, `cranos-boot` decrements `tries` and writes
//! `SLOTB.MET` back to the ESP *before* jumping into Slot B, so any crash, triple
//! fault, or watchdog reset automatically rolls back to Slot A on the next boot.

use core::ffi::c_void;

use crate::uefi::{
    ALLOCATE_ANY_PAGES, BY_PROTOCOL, BootServices, EFI_LOADER_DATA, EFI_SUCCESS, FILE_INFO_ID,
    FILE_MODE_READ, FILE_MODE_WRITE, FileInfoHeader, FileProtocol, Handle,
    SIMPLE_FILE_SYSTEM_PROTOCOL_GUID, SimpleFileSystemProtocol, SystemTable, print_ascii,
    print_u64,
};
use crate::ascii_to_utf16;

const META_PATH: &str = "\\EFI\\cranos\\SLOTB.MET";
const BIN_PATH: &str = "\\EFI\\cranos\\CRANOS_B.ELF";
const MIN_SLOT_BYTES: u64 = 256 * 1024;
const MAX_SLOT_BYTES: u64 = 128 * 1024 * 1024;

pub struct SlotBMeta {
    pub tries: u32,
    pub promoted: bool,
    pub size: u64,
    pub sha256: [u8; 32],
}

pub struct LoadedSlotB {
    pub phys_addr: u64,
    pub pages: usize,
    pub size: usize,
    pub trial_boot: bool,
}

impl LoadedSlotB {
    pub fn as_slice(&self) -> &[u8] {
        unsafe { core::slice::from_raw_parts(self.phys_addr as *const u8, self.size) }
    }
}

fn parse_u64_dec(s: &str) -> Option<u64> {
    let t = s.trim();
    if t.is_empty() {
        return None;
    }
    let mut v = 0u64;
    for b in t.bytes() {
        if !b.is_ascii_digit() {
            return None;
        }
        v = v.checked_mul(10)?.checked_add((b - b'0') as u64)?;
    }
    Some(v)
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn parse_sha256_hex(s: &str) -> Option<[u8; 32]> {
    let t = s.trim().as_bytes();
    if t.len() != 64 {
        return None;
    }
    let mut out = [0u8; 32];
    for i in 0..32 {
        out[i] = (hex_nibble(t[i * 2])? << 4) | hex_nibble(t[i * 2 + 1])?;
    }
    Some(out)
}

fn parse_meta(raw: &[u8]) -> Option<SlotBMeta> {
    let text = core::str::from_utf8(raw).ok()?;
    let mut tries = 0u32;
    let mut promoted = false;
    let mut size = 0u64;
    let mut sha256: Option<[u8; 32]> = None;
    for line in text.lines() {
        let trimmed = line.trim();
        let Some((k, v)) = trimmed.split_once('=') else {
            continue;
        };
        match k.trim() {
            "tries" => tries = parse_u64_dec(v)? as u32,
            "promoted" => promoted = parse_u64_dec(v)? != 0,
            "size" => size = parse_u64_dec(v)?,
            "sha256" => sha256 = Some(parse_sha256_hex(v)?),
            _ => {}
        }
    }
    let sha256 = sha256?;
    if !(MIN_SLOT_BYTES..=MAX_SLOT_BYTES).contains(&size) {
        return None;
    }
    Some(SlotBMeta {
        tries,
        promoted,
        size,
        sha256,
    })
}

fn fmt_u64(mut v: u64, buf: &mut [u8], pos: &mut usize) {
    let mut tmp = [0u8; 20];
    let mut n = 0usize;
    if v == 0 {
        tmp[0] = b'0';
        n = 1;
    } else {
        while v > 0 {
            tmp[n] = b'0' + (v % 10) as u8;
            v /= 10;
            n += 1;
        }
    }
    for i in (0..n).rev() {
        if *pos < buf.len() {
            buf[*pos] = tmp[i];
            *pos += 1;
        }
    }
}

fn fmt_bytes(s: &[u8], buf: &mut [u8], pos: &mut usize) {
    for &b in s {
        if *pos < buf.len() {
            buf[*pos] = b;
            *pos += 1;
        }
    }
}

fn encode_meta(meta: &SlotBMeta, out: &mut [u8; 160]) -> usize {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut p = 0usize;
    fmt_bytes(b"tries=", out, &mut p);
    fmt_u64(meta.tries as u64, out, &mut p);
    fmt_bytes(b"\npromoted=", out, &mut p);
    fmt_u64(u64::from(meta.promoted), out, &mut p);
    fmt_bytes(b"\nsize=", out, &mut p);
    fmt_u64(meta.size, out, &mut p);
    fmt_bytes(b"\nsha256=", out, &mut p);
    for &b in &meta.sha256 {
        out[p] = HEX[(b >> 4) as usize];
        out[p + 1] = HEX[(b & 0xF) as usize];
        p += 2;
    }
    fmt_bytes(b"\n", out, &mut p);
    p
}

/// Compact FIPS 180-4 SHA-256 for zero-dependency `no_std` UEFI kernel verification.
fn sha256(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let compress = |st: &mut [u32; 8], blk: &[u8; 64]| {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([blk[i * 4], blk[i * 4 + 1], blk[i * 4 + 2], blk[i * 4 + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *st;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (slot, delta) in st.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *slot = slot.wrapping_add(delta);
        }
    };

    let full_chunks = data.len() / 64;
    for i in 0..full_chunks {
        let blk: &[u8; 64] = data[i * 64..i * 64 + 64].try_into().unwrap();
        compress(&mut h, blk);
    }
    let rem = &data[full_chunks * 64..];
    let mut tail = [0u8; 64];
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;
    if rem.len() >= 56 {
        compress(&mut h, &tail);
        tail = [0u8; 64];
    }
    let bit_len = (data.len() as u64) * 8;
    tail[56..64].copy_from_slice(&bit_len.to_be_bytes());
    compress(&mut h, &tail);

    let mut out = [0u8; 32];
    for i in 0..8 {
        out[i * 4..i * 4 + 4].copy_from_slice(&h[i].to_be_bytes());
    }
    out
}

/// Checks mounted UEFI FAT32 volumes for an armed or promoted Slot B kernel ELF.
/// Returns `None` on any error or rollback so the caller boots immutable Slot A.
pub fn try_load_slot_b(bs: &BootServices, st: &SystemTable) -> Option<LoadedSlotB> {
    let mut handle_count = 0usize;
    let mut handles: *mut Handle = core::ptr::null_mut();
    let status = (bs.locate_handle_buffer)(
        BY_PROTOCOL,
        &SIMPLE_FILE_SYSTEM_PROTOCOL_GUID,
        core::ptr::null(),
        &mut handle_count,
        &mut handles,
    );
    if status != EFI_SUCCESS || handles.is_null() || handle_count == 0 {
        return None;
    }

    let mut result: Option<LoadedSlotB> = None;
    let slice = unsafe { core::slice::from_raw_parts(handles, handle_count) };
    for &h in slice {
        let mut sfs_ptr: *mut c_void = core::ptr::null_mut();
        if (bs.handle_protocol)(h, &SIMPLE_FILE_SYSTEM_PROTOCOL_GUID, &mut sfs_ptr) != EFI_SUCCESS {
            continue;
        }
        let sfs = sfs_ptr as *mut SimpleFileSystemProtocol;
        let mut root: *mut FileProtocol = core::ptr::null_mut();
        if unsafe { ((*sfs).open_volume)(sfs, &mut root) } != EFI_SUCCESS || root.is_null() {
            continue;
        }

        let mut meta_u16 = [0u16; 64];
        let mut mfile: *mut FileProtocol = core::ptr::null_mut();
        let mst = unsafe {
            ((*root).open)(
                root,
                &mut mfile,
                ascii_to_utf16(META_PATH, &mut meta_u16),
                FILE_MODE_READ | FILE_MODE_WRITE,
                0,
            )
        };
        if mst != EFI_SUCCESS || mfile.is_null() {
            unsafe { ((*root).close)(root) };
            continue;
        }

        let mut mbuf = [0u8; 256];
        let mut mn = mbuf.len();
        let rdst = unsafe { ((*mfile).read)(mfile, &mut mn, mbuf.as_mut_ptr() as *mut c_void) };
        if rdst != EFI_SUCCESS || mn == 0 {
            unsafe {
                ((*mfile).close)(mfile);
                ((*root).close)(root);
            }
            continue;
        }

        let Some(mut meta) = parse_meta(&mbuf[..mn]) else {
            print_ascii(st, "[cranos-boot] Slot B metadata invalid; using Slot A\n");
            unsafe {
                ((*mfile).close)(mfile);
                ((*root).close)(root);
            }
            break;
        };

        if !meta.promoted && meta.tries == 0 {
            unsafe {
                ((*mfile).close)(mfile);
                ((*root).close)(root);
            }
            break;
        }

        let trial_boot = !meta.promoted;
        if trial_boot {
            // Decrement remaining tries on ESP *before* jumping into Slot B.
            meta.tries = meta.tries.saturating_sub(1);
            let mut wbuf = [0u8; 160];
            let mut wn = encode_meta(&meta, &mut wbuf);
            // Pad with spaces up to prior file length so trailing digits never linger.
            while wn < mn && wn < wbuf.len() {
                wbuf[wn] = b' ';
                wn += 1;
            }
            unsafe {
                let _ = ((*mfile).set_position)(mfile, 0);
                let _ = ((*mfile).write)(mfile, &mut wn, wbuf.as_ptr() as *const c_void);
            }
        }
        unsafe { ((*mfile).close)(mfile) };

        let mut bin_u16 = [0u16; 64];
        let mut bfile: *mut FileProtocol = core::ptr::null_mut();
        let bst = unsafe {
            ((*root).open)(
                root,
                &mut bfile,
                ascii_to_utf16(BIN_PATH, &mut bin_u16),
                FILE_MODE_READ,
                0,
            )
        };
        if bst != EFI_SUCCESS || bfile.is_null() {
            print_ascii(st, "[cranos-boot] Slot B ELF missing; rolling back to Slot A\n");
            unsafe { ((*root).close)(root) };
            break;
        }

        let mut info_buf = [0u8; 256];
        let mut info_sz = info_buf.len();
        let ist = unsafe {
            ((*bfile).get_info)(
                bfile,
                &FILE_INFO_ID,
                &mut info_sz,
                info_buf.as_mut_ptr() as *mut c_void,
            )
        };
        let fsize = if ist == EFI_SUCCESS && info_sz >= core::mem::size_of::<FileInfoHeader>() {
            unsafe { (*(info_buf.as_ptr() as *const FileInfoHeader)).file_size }
        } else {
            0
        };
        if fsize != meta.size {
            print_ascii(st, "[cranos-boot] Slot B size mismatch; rolling back to Slot A\n");
            unsafe {
                ((*bfile).close)(bfile);
                ((*root).close)(root);
            }
            break;
        }

        let pages = (fsize as usize).div_ceil(4096);
        let mut phys = 0u64;
        if (bs.allocate_pages)(ALLOCATE_ANY_PAGES, EFI_LOADER_DATA, pages, &mut phys) != EFI_SUCCESS
        {
            print_ascii(st, "[cranos-boot] Slot B alloc failed; rolling back to Slot A\n");
            unsafe {
                ((*bfile).close)(bfile);
                ((*root).close)(root);
            }
            break;
        }

        let mut got = 0usize;
        let want = fsize as usize;
        let mut ok = true;
        while got < want {
            let mut chunk = (want - got).min(4 * 1024 * 1024);
            let rs = unsafe {
                ((*bfile).read)(bfile, &mut chunk, (phys as *mut u8).add(got) as *mut c_void)
            };
            if rs != EFI_SUCCESS || chunk == 0 {
                ok = false;
                break;
            }
            got += chunk;
        }
        unsafe {
            ((*bfile).close)(bfile);
            ((*root).close)(root);
        }

        if !ok || got != want {
            print_ascii(st, "[cranos-boot] Slot B read truncated; rolling back to Slot A\n");
            let _ = (bs.free_pages)(phys, pages);
            break;
        }

        let bytes = unsafe { core::slice::from_raw_parts(phys as *const u8, want) };
        let digest = sha256(bytes);
        if digest != meta.sha256 {
            print_ascii(st, "[cranos-boot] Slot B SHA-256 mismatch; rolling back to Slot A\n");
            let _ = (bs.free_pages)(phys, pages);
            break;
        }

        print_ascii(st, "[cranos-boot] Booting verified Slot B (");
        print_u64(st, want as u64);
        print_ascii(st, if trial_boot { " B, trial)\n" } else { " B, promoted)\n" });
        result = Some(LoadedSlotB {
            phys_addr: phys,
            pages,
            size: want,
            trial_boot,
        });
        break;
    }

    let _ = (bs.free_pool)(handles as *mut c_void);
    result
}
