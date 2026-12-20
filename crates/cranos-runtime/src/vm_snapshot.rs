//! Portable, SHA-256-verified `CRANSNP1` hypervisor VM snapshot format for sub-100 ms
//! CoW-fork isolated VM restores over AMD SVM NPT + 2 MiB `FramePool` sparse frames.

use alloc::string::String;
use alloc::vec::Vec;
use sha2::{Digest, Sha256};

pub const SNAPSHOT_MAGIC: &[u8; 8] = b"CRANSNP1";
pub const SNAPSHOT_VERSION: u32 = 1;
pub const HC_SNAPSHOT_READY: u64 = 0xC4A0_001B;
pub const MAX_SNAPSHOT_VCPUS: usize = 16;
pub const MAX_SNAPSHOT_CHUNKS: usize = 8192; // up to 16 GiB sparse RAM
pub const MAX_XSAVE_BYTES: usize = 4096;

/// Computes the SHA-256 digest of a guest memory chunk for `CRANSNP1` integrity verification.
pub fn sha256_chunk(bytes: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(bytes);
    let digest = h.finalize();
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    out
}

/// Architectural x86-64 segment descriptor captured from AMD SVM VMCB save area.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SegmentSnapshot {
    pub selector: u16,
    pub attrib: u16,
    pub limit: u32,
    pub base: u64,
}

/// Complete architectural state of one AMD SVM vCPU at a `CRANSNP1` checkpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VcpuSnapshot {
    pub vcpu_id: u8,
    pub rax: u64,
    pub rbx: u64,
    pub rcx: u64,
    pub rdx: u64,
    pub rsi: u64,
    pub rdi: u64,
    pub rbp: u64,
    pub rsp: u64,
    pub r8: u64,
    pub r9: u64,
    pub r10: u64,
    pub r11: u64,
    pub r12: u64,
    pub r13: u64,
    pub r14: u64,
    pub r15: u64,
    pub rip: u64,
    pub rflags: u64,
    pub cr0: u64,
    pub cr2: u64,
    pub cr3: u64,
    pub cr4: u64,
    pub efer: u64,
    pub g_pat: u64,
    pub star: u64,
    pub lstar: u64,
    pub cstar: u64,
    pub sfmask: u64,
    pub kernel_gs_base: u64,
    pub dr6: u64,
    pub dr7: u64,
    pub es: SegmentSnapshot,
    pub cs: SegmentSnapshot,
    pub ss: SegmentSnapshot,
    pub ds: SegmentSnapshot,
    pub fs: SegmentSnapshot,
    pub gs: SegmentSnapshot,
    pub gdtr: SegmentSnapshot,
    pub idtr: SegmentSnapshot,
    pub ldtr: SegmentSnapshot,
    pub tr: SegmentSnapshot,
    pub xcr0: u64,
    pub xsave: Vec<u8>,
}

impl Default for VcpuSnapshot {
    fn default() -> Self {
        Self {
            vcpu_id: 0,
            rax: 0,
            rbx: 0,
            rcx: 0,
            rdx: 0,
            rsi: 0,
            rdi: 0,
            rbp: 0,
            rsp: 0,
            r8: 0,
            r9: 0,
            r10: 0,
            r11: 0,
            r12: 0,
            r13: 0,
            r14: 0,
            r15: 0,
            rip: 0,
            rflags: 0x2,
            cr0: 0,
            cr2: 0,
            cr3: 0,
            cr4: 0,
            efer: 0,
            g_pat: 0,
            star: 0,
            lstar: 0,
            cstar: 0,
            sfmask: 0,
            kernel_gs_base: 0,
            dr6: 0,
            dr7: 0,
            es: SegmentSnapshot::default(),
            cs: SegmentSnapshot::default(),
            ss: SegmentSnapshot::default(),
            ds: SegmentSnapshot::default(),
            fs: SegmentSnapshot::default(),
            gs: SegmentSnapshot::default(),
            gdtr: SegmentSnapshot::default(),
            idtr: SegmentSnapshot::default(),
            ldtr: SegmentSnapshot::default(),
            tr: SegmentSnapshot::default(),
            xcr0: 1,
            xsave: Vec::new(),
        }
    }
}

/// Virtual platform device state captured alongside vCPU registers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DeviceSnapshot {
    pub pic_master_imr: u8,
    pub pic_slave_imr: u8,
    pub pic_master_vec: u8,
    pub pic_slave_vec: u8,
    pub uart_ier: u8,
    pub uart_lcr: u8,
}

/// Descriptor for one populated 2 MiB sparse RAM chunk in a `CRANSNP1` snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SnapshotChunkDesc {
    pub chunk_idx: u32,
    pub gpa: u64,
    pub byte_len: u32,
    pub sha256: [u8; 32],
}

/// Portable, integrity-checked `CRANSNP1` VM snapshot manifest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SnapshotManifest {
    pub name: String,
    pub mem_mib: u32,
    pub tsc_hz: u64,
    pub vcpus: Vec<VcpuSnapshot>,
    pub device: DeviceSnapshot,
    pub chunks: Vec<SnapshotChunkDesc>,
}

fn push_u16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn push_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn push_seg(out: &mut Vec<u8>, s: SegmentSnapshot) {
    push_u16(out, s.selector);
    push_u16(out, s.attrib);
    push_u32(out, s.limit);
    push_u64(out, s.base);
}

fn rd_u16(b: &[u8], pos: &mut usize) -> Result<u16, &'static str> {
    if *pos + 2 > b.len() {
        return Err("truncated snapshot u16");
    }
    let v = u16::from_le_bytes([b[*pos], b[*pos + 1]]);
    *pos += 2;
    Ok(v)
}
fn rd_u32(b: &[u8], pos: &mut usize) -> Result<u32, &'static str> {
    if *pos + 4 > b.len() {
        return Err("truncated snapshot u32");
    }
    let v = u32::from_le_bytes([b[*pos], b[*pos + 1], b[*pos + 2], b[*pos + 3]]);
    *pos += 4;
    Ok(v)
}
fn rd_u64(b: &[u8], pos: &mut usize) -> Result<u64, &'static str> {
    if *pos + 8 > b.len() {
        return Err("truncated snapshot u64");
    }
    let mut arr = [0u8; 8];
    arr.copy_from_slice(&b[*pos..*pos + 8]);
    *pos += 8;
    Ok(u64::from_le_bytes(arr))
}
fn rd_seg(b: &[u8], pos: &mut usize) -> Result<SegmentSnapshot, &'static str> {
    Ok(SegmentSnapshot {
        selector: rd_u16(b, pos)?,
        attrib: rd_u16(b, pos)?,
        limit: rd_u32(b, pos)?,
        base: rd_u64(b, pos)?,
    })
}

/// Validates and serializes a [`SnapshotManifest`] into `CRANSNP1` wire format with a trailing SHA-256 digest.
pub fn encode_manifest(m: &SnapshotManifest) -> Result<Vec<u8>, &'static str> {
    if m.name.is_empty() || m.name.len() > 64 {
        return Err("invalid snapshot name length");
    }
    if m.vcpus.is_empty() || m.vcpus.len() > MAX_SNAPSHOT_VCPUS {
        return Err("invalid snapshot vcpu count");
    }
    if m.chunks.len() > MAX_SNAPSHOT_CHUNKS {
        return Err("too many snapshot chunks");
    }
    let mut out = Vec::with_capacity(512 + m.vcpus.len() * 512 + m.chunks.len() * 48);
    out.extend_from_slice(SNAPSHOT_MAGIC);
    push_u32(&mut out, SNAPSHOT_VERSION);
    push_u32(&mut out, m.mem_mib);
    push_u64(&mut out, m.tsc_hz);
    push_u16(&mut out, m.name.len() as u16);
    out.extend_from_slice(m.name.as_bytes());
    out.push(m.device.pic_master_imr);
    out.push(m.device.pic_slave_imr);
    out.push(m.device.pic_master_vec);
    out.push(m.device.pic_slave_vec);
    out.push(m.device.uart_ier);
    out.push(m.device.uart_lcr);
    push_u16(&mut out, m.vcpus.len() as u16);
    for vc in &m.vcpus {
        if vc.xsave.len() > MAX_XSAVE_BYTES {
            return Err("snapshot xsave payload too large");
        }
        out.push(vc.vcpu_id);
        for reg in [
            vc.rax,
            vc.rbx,
            vc.rcx,
            vc.rdx,
            vc.rsi,
            vc.rdi,
            vc.rbp,
            vc.rsp,
            vc.r8,
            vc.r9,
            vc.r10,
            vc.r11,
            vc.r12,
            vc.r13,
            vc.r14,
            vc.r15,
            vc.rip,
            vc.rflags,
            vc.cr0,
            vc.cr2,
            vc.cr3,
            vc.cr4,
            vc.efer,
            vc.g_pat,
            vc.star,
            vc.lstar,
            vc.cstar,
            vc.sfmask,
            vc.kernel_gs_base,
            vc.dr6,
            vc.dr7,
            vc.xcr0,
        ] {
            push_u64(&mut out, reg);
        }
        for seg in [
            vc.es, vc.cs, vc.ss, vc.ds, vc.fs, vc.gs, vc.gdtr, vc.idtr, vc.ldtr, vc.tr,
        ] {
            push_seg(&mut out, seg);
        }
        push_u16(&mut out, vc.xsave.len() as u16);
        out.extend_from_slice(&vc.xsave);
    }
    push_u32(&mut out, m.chunks.len() as u32);
    for c in &m.chunks {
        push_u32(&mut out, c.chunk_idx);
        push_u64(&mut out, c.gpa);
        push_u32(&mut out, c.byte_len);
        out.extend_from_slice(&c.sha256);
    }
    let digest = Sha256::digest(&out);
    out.extend_from_slice(&digest);
    Ok(out)
}

/// Verifies the `CRANSNP1` magic, version, and trailing SHA-256 checksum, returning the decoded manifest.
pub fn decode_manifest(bytes: &[u8]) -> Result<SnapshotManifest, &'static str> {
    if bytes.len() < 8 + 4 + 32 {
        return Err("snapshot manifest too short");
    }
    let (body, stored_hash) = bytes.split_at(bytes.len() - 32);
    let computed = Sha256::digest(body);
    if computed.as_slice() != stored_hash {
        return Err("snapshot manifest SHA-256 mismatch");
    }
    if &body[0..8] != SNAPSHOT_MAGIC {
        return Err("bad snapshot magic");
    }
    let mut pos = 8usize;
    let ver = rd_u32(body, &mut pos)?;
    if ver != SNAPSHOT_VERSION {
        return Err("unsupported snapshot version");
    }
    let mem_mib = rd_u32(body, &mut pos)?;
    let tsc_hz = rd_u64(body, &mut pos)?;
    let nlen = rd_u16(body, &mut pos)? as usize;
    if nlen == 0 || nlen > 64 || pos + nlen + 6 > body.len() {
        return Err("invalid snapshot name");
    }
    let name = String::from(
        core::str::from_utf8(&body[pos..pos + nlen]).map_err(|_| "non-utf8 snapshot name")?,
    );
    pos += nlen;
    let device = DeviceSnapshot {
        pic_master_imr: body[pos],
        pic_slave_imr: body[pos + 1],
        pic_master_vec: body[pos + 2],
        pic_slave_vec: body[pos + 3],
        uart_ier: body[pos + 4],
        uart_lcr: body[pos + 5],
    };
    pos += 6;
    let vc_count = rd_u16(body, &mut pos)? as usize;
    if vc_count == 0 || vc_count > MAX_SNAPSHOT_VCPUS {
        return Err("invalid snapshot vcpu count");
    }
    let mut vcpus = Vec::with_capacity(vc_count);
    for _ in 0..vc_count {
        if pos >= body.len() {
            return Err("truncated vcpu snapshot");
        }
        let vcpu_id = body[pos];
        pos += 1;
        let rax = rd_u64(body, &mut pos)?;
        let rbx = rd_u64(body, &mut pos)?;
        let rcx = rd_u64(body, &mut pos)?;
        let rdx = rd_u64(body, &mut pos)?;
        let rsi = rd_u64(body, &mut pos)?;
        let rdi = rd_u64(body, &mut pos)?;
        let rbp = rd_u64(body, &mut pos)?;
        let rsp = rd_u64(body, &mut pos)?;
        let r8 = rd_u64(body, &mut pos)?;
        let r9 = rd_u64(body, &mut pos)?;
        let r10 = rd_u64(body, &mut pos)?;
        let r11 = rd_u64(body, &mut pos)?;
        let r12 = rd_u64(body, &mut pos)?;
        let r13 = rd_u64(body, &mut pos)?;
        let r14 = rd_u64(body, &mut pos)?;
        let r15 = rd_u64(body, &mut pos)?;
        let rip = rd_u64(body, &mut pos)?;
        let rflags = rd_u64(body, &mut pos)?;
        let cr0 = rd_u64(body, &mut pos)?;
        let cr2 = rd_u64(body, &mut pos)?;
        let cr3 = rd_u64(body, &mut pos)?;
        let cr4 = rd_u64(body, &mut pos)?;
        let efer = rd_u64(body, &mut pos)?;
        let g_pat = rd_u64(body, &mut pos)?;
        let star = rd_u64(body, &mut pos)?;
        let lstar = rd_u64(body, &mut pos)?;
        let cstar = rd_u64(body, &mut pos)?;
        let sfmask = rd_u64(body, &mut pos)?;
        let kernel_gs_base = rd_u64(body, &mut pos)?;
        let dr6 = rd_u64(body, &mut pos)?;
        let dr7 = rd_u64(body, &mut pos)?;
        let xcr0 = rd_u64(body, &mut pos)?;
        let es = rd_seg(body, &mut pos)?;
        let cs = rd_seg(body, &mut pos)?;
        let ss = rd_seg(body, &mut pos)?;
        let ds = rd_seg(body, &mut pos)?;
        let fs = rd_seg(body, &mut pos)?;
        let gs = rd_seg(body, &mut pos)?;
        let gdtr = rd_seg(body, &mut pos)?;
        let idtr = rd_seg(body, &mut pos)?;
        let ldtr = rd_seg(body, &mut pos)?;
        let tr = rd_seg(body, &mut pos)?;
        let xlen = rd_u16(body, &mut pos)? as usize;
        if xlen > MAX_XSAVE_BYTES || pos + xlen > body.len() {
            return Err("invalid snapshot xsave length");
        }
        let xsave = body[pos..pos + xlen].to_vec();
        pos += xlen;
        vcpus.push(VcpuSnapshot {
            vcpu_id,
            rax,
            rbx,
            rcx,
            rdx,
            rsi,
            rdi,
            rbp,
            rsp,
            r8,
            r9,
            r10,
            r11,
            r12,
            r13,
            r14,
            r15,
            rip,
            rflags,
            cr0,
            cr2,
            cr3,
            cr4,
            efer,
            g_pat,
            star,
            lstar,
            cstar,
            sfmask,
            kernel_gs_base,
            dr6,
            dr7,
            es,
            cs,
            ss,
            ds,
            fs,
            gs,
            gdtr,
            idtr,
            ldtr,
            tr,
            xcr0,
            xsave,
        });
    }
    let chunk_count = rd_u32(body, &mut pos)? as usize;
    if chunk_count > MAX_SNAPSHOT_CHUNKS {
        return Err("too many snapshot chunks");
    }
    let mut chunks = Vec::with_capacity(chunk_count);
    for _ in 0..chunk_count {
        let chunk_idx = rd_u32(body, &mut pos)?;
        let gpa = rd_u64(body, &mut pos)?;
        let byte_len = rd_u32(body, &mut pos)?;
        if pos + 32 > body.len() {
            return Err("truncated snapshot chunk sha256");
        }
        let mut sha256 = [0u8; 32];
        sha256.copy_from_slice(&body[pos..pos + 32]);
        pos += 32;
        chunks.push(SnapshotChunkDesc {
            chunk_idx,
            gpa,
            byte_len,
            sha256,
        });
    }
    if pos != body.len() {
        return Err("trailing bytes in snapshot manifest");
    }
    Ok(SnapshotManifest {
        name,
        mem_mib,
        tsc_hz,
        vcpus,
        device,
        chunks,
    })
}
