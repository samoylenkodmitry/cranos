use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, Ordering};

use crate::storage_bridge::Service;
use cranos_runtime::close_wait::{Order, SaveOrder};
use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::guest_user::{self, CopyError, PageFault};
use cranos_runtime::kernel_svm_smp_uefi_hotpath::bgra_to_rgba_in_place;
use cranos_runtime::vfs_bridge::{HEADER_BYTES, MAX_VFS_BULK_BUF_BYTES};

use super::hw::*;

pub(crate) const MSR_EFER: u32 = 0xC000_0080;
pub(super) const MSR_VM_CR: u32 = 0xC001_0114;
pub(crate) const MSR_VM_HSAVE_PA: u32 = 0xC001_0117;
pub(crate) const EFER_LME: u64 = 1 << 8;
pub(crate) const EFER_LMA: u64 = 1 << 10;
pub(crate) const EFER_NXE: u64 = 1 << 11;
pub(crate) const EFER_SVME: u64 = 1 << 12;
pub(super) const VM_CR_SVMDIS: u64 = 1 << 4;
pub(super) const MAX_INITRD_BYTES: usize = 64 * 1024 * 1024;
pub(crate) const HC_WINDOW_PRESENT: u64 = 0xC4A0_0001;
pub(crate) const HC_WINDOW_POLL_EVENT: u64 = 0xC4A0_0002;
pub(crate) const HC_SHUTDOWN: u64 = 0xC4A0_0003;
pub(crate) const HC_WINDOW_PRESENT_GVA: u64 = 0xC4A0_0004;
pub(crate) const HC_CLOCK: u64 = 0xC4A0_0005;
pub(crate) const HC_NET_SEND: u64 = 0xC4A0_0006;
pub(crate) const HC_NET_RECV: u64 = 0xC4A0_0007;
pub(crate) const HC_WINDOW_XRGB_GVA: u64 = 0xC4A0_0008;
pub(crate) const HC_VENUS_PRESENT: u64 = 0xC4A0_000D;
pub(crate) const HC_WINDOW_MARK: u64 = 0xC4A0_0009;
pub(crate) const HC_USB_NET_SEND: u64 = 0xC4A0_000A;
pub(crate) const HC_USB_NET_RECV: u64 = 0xC4A0_000B;
pub(crate) const HC_CANCEL_ON_UNMAP: u64 = 0xC4A0_000C;
pub(crate) const HC_CANCEL_ON_DISPLAY: u64 = 0xC4A0_000E;
pub(crate) const HC_GPU_SVC_SEND: u64 = 0xC4A0_000F;
pub(crate) const HC_GPU_SVC_RECV: u64 = 0xC4A0_0010;
pub(crate) const HC_AUDIO_SEND: u64 = 0xC4A0_0011;
pub(crate) const HC_AUDIO_RECV: u64 = 0xC4A0_0020;
pub(crate) const HC_VFS_RO: u64 = cranos_runtime::vfs_bridge::HC_VFS_RO;
pub(crate) const HC_OPEN_INBOX_POLL: u64 = 0xC4A0_0013;
pub(crate) const HC_OPEN_INBOX_READ: u64 = 0xC4A0_0014;
pub(crate) const HC_CLIPBOARD_PUT: u64 = 0xC4A0_001C;
pub(crate) const HC_CLIPBOARD_POLL: u64 = 0xC4A0_001D;
pub(crate) const HC_CLIPBOARD_GET: u64 = 0xC4A0_001E;
pub(crate) const HC_SURFACE_META: u64 = 0xC4A0_0021;
pub(crate) const HC_WINDOW_META_V2: u64 = cranos_runtime::window_protocol_v2::HC_WINDOW_META_V2;
pub(crate) const HC_WINDOW_POLL_V2: u64 = cranos_runtime::window_protocol_v2::HC_WINDOW_POLL_V2;
pub(crate) const HC_WINDOW_PRESENT_V2: u64 =
    cranos_runtime::window_protocol_v2::HC_WINDOW_PRESENT_V2;
pub(crate) use cranos_runtime::surface::{
    MAX_SURFACE_H as MAX_VM_WINDOW_H, MAX_SURFACE_W as MAX_VM_WINDOW_W,
};

// VMCB Control Area offsets (AMD APM Vol 2, Table B-1).
pub(crate) const VMCB_INTERCEPT_EXCEPTIONS: usize = 0x008;
pub(crate) const VMCB_INTERCEPT_MISC1: usize = 0x00C;
pub(crate) const VMCB_INTERCEPT_MISC2: usize = 0x010;
pub(crate) const VMCB_IOPM_BASE_PA: usize = 0x040;
pub(crate) const VMCB_MSRPM_BASE_PA: usize = 0x048;
pub(crate) const VMCB_TSC_OFFSET: usize = 0x050;
pub(crate) const VMCB_GUEST_ASID: usize = 0x058;
pub(crate) const VMCB_TLB_CONTROL: usize = 0x05C;
pub(crate) const VMCB_INT_CTL: usize = 0x060;
pub(crate) const V_INTR_MASKING: u32 = 1 << 24;
pub(crate) const VMCB_INT_SHADOW: usize = 0x068;
pub(crate) const VMCB_EXITCODE: usize = 0x070;
pub(crate) const VMCB_EXITINFO1: usize = 0x078;
pub(crate) const VMCB_EXITINFO2: usize = 0x080;
pub(crate) const VMCB_EXITINTINFO: usize = 0x088;
pub(crate) const VMCB_NP_ENABLE: usize = 0x090;
pub(crate) const VMCB_EVENTINJ: usize = 0x0A8;
pub(crate) const VMCB_N_CR3: usize = 0x0B0;
pub(crate) const VMCB_CLEAN: usize = 0x0C0;
pub(crate) const VMCB_NEXT_RIP: usize = 0x0C8;

// AMD APM Vol 2, Table 15-8 VMCB Clean Bit masks.
pub(crate) const VMCB_CLEAN_INTERCEPTS: u32 = 1 << 0;
pub(crate) const VMCB_CLEAN_TPR_IRQ: u32 = 1 << 3;
pub(crate) const VMCB_CLEAN_NP: u32 = 1 << 4;
pub(crate) const VMCB_CLEAN_CRX: u32 = 1 << 5;
pub(crate) const VMCB_CLEAN_CR2: u32 = 1 << 9;
pub(crate) const VMCB_CLEAN_ALL: u32 = 0x0FFF;

// VMCB State Save Area base and offsets (AMD APM Vol 2, Table B-2).
pub(super) const SAVE: usize = 0x400;
pub(crate) const SAVE_ES: usize = SAVE;
pub(crate) const SAVE_CS: usize = SAVE + 0x010;
pub(crate) const SAVE_SS: usize = SAVE + 0x020;
pub(crate) const SAVE_DS: usize = SAVE + 0x030;
pub(crate) const SAVE_FS: usize = SAVE + 0x040;
pub(crate) const SAVE_FS_BASE: usize = SAVE + 0x048;
pub(crate) const SAVE_GS: usize = SAVE + 0x050;
pub(crate) const SAVE_GS_BASE: usize = SAVE + 0x058;
pub(crate) const SAVE_GDTR: usize = SAVE + 0x060;
pub(crate) const SAVE_LDTR: usize = SAVE + 0x070;
pub(crate) const SAVE_IDTR: usize = SAVE + 0x080;
pub(crate) const SAVE_TR: usize = SAVE + 0x090;
pub(crate) const SAVE_CPL: usize = SAVE + 0x0CB;
pub(crate) const SAVE_EFER: usize = SAVE + 0x0D0;
pub(crate) const SAVE_CR4: usize = SAVE + 0x148;
pub(crate) const SAVE_CR3: usize = SAVE + 0x150;
pub(crate) const SAVE_CR0: usize = SAVE + 0x158;
pub(crate) const SAVE_DR7: usize = SAVE + 0x160;
pub(crate) const SAVE_DR6: usize = SAVE + 0x168;
pub(crate) const SAVE_RFLAGS: usize = SAVE + 0x170;
pub(crate) const SAVE_RIP: usize = SAVE + 0x178;
pub(crate) const SAVE_RSP: usize = SAVE + 0x1D8;
pub(crate) const SAVE_RAX: usize = SAVE + 0x1F8;
pub(crate) const SAVE_STAR: usize = SAVE + 0x200;
pub(crate) const SAVE_LSTAR: usize = SAVE + 0x208;
pub(crate) const SAVE_CSTAR: usize = SAVE + 0x210;
pub(crate) const SAVE_SFMASK: usize = SAVE + 0x218;
pub(crate) const SAVE_KERNEL_GS_BASE: usize = SAVE + 0x220;
pub(crate) const SAVE_CR2: usize = SAVE + 0x240;
pub(crate) const SAVE_G_PAT: usize = SAVE + 0x268;
pub(crate) const SAVE_SPEC_CTRL: usize = SAVE + 0x2E0;

pub(crate) const VMEXIT_INTR: u64 = 0x60;
pub(crate) const VMEXIT_NMI: u64 = 0x61;
pub(crate) const VMEXIT_CPUID: u64 = 0x72;
pub(crate) const VMEXIT_PAUSE: u64 = 0x77;
pub(crate) const VMEXIT_HLT: u64 = 0x78;
pub(crate) const VMEXIT_IOIO: u64 = 0x7B;
pub(crate) const VMEXIT_MSR: u64 = 0x7C;
pub(crate) const VMEXIT_VMMCALL: u64 = 0x81;
pub(crate) const VMEXIT_XSETBV: u64 = 0x8D;
pub(crate) const INTERCEPT_XSETBV: u32 = 1 << 13;
pub(crate) const VMEXIT_NPF: u64 = 0x400;
pub(super) static SINGLE_VCPU_SNAP_SURFACE: AtomicU64 = AtomicU64::new(0);
pub(super) static SINGLE_VCPU_SAVE_ORDER: SaveOrder = SaveOrder::new();

pub(crate) fn give_order(surface_id: u64, order: Order) -> bool {
    save_order(surface_id)
        .inspect(|save| save.give(order))
        .is_some()
}

pub(crate) fn save_order(surface_id: u64) -> Option<&'static SaveOrder> {
    (active_single_vcpu_surface() == Some(surface_id)).then_some(&SINGLE_VCPU_SAVE_ORDER)
}

pub(crate) fn active_single_vcpu_surface() -> Option<u64> {
    Some(SINGLE_VCPU_SNAP_SURFACE.load(Ordering::Acquire)).filter(|sid| *sid != 0)
}

pub(super) struct SingleVcpuSnapGuard(pub(super) u64);

impl Drop for SingleVcpuSnapGuard {
    fn drop(&mut self) {
        if self.0 != 0
            && SINGLE_VCPU_SNAP_SURFACE
                .compare_exchange(self.0, 0, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
        {
            SINGLE_VCPU_SAVE_ORDER.clear();
        }
    }
}

pub(super) const SHARED_FB_GPA: u64 = 0x0010_0000;
pub(super) const MAX_SERIAL_BYTES: usize = 64 * 1024;
pub(super) const MAX_NPT_PD_PAGES: usize = 4; // Up to 4 GiB via 2 MiB NPT huge pages
pub(super) const MAX_BZIMAGE_BYTES: usize = 64 * 1024 * 1024;
pub(super) const MAX_GUEST_TSC_CYCLES: u64 = 120_000_000_000;
pub(super) const VIRTIO_BLK_PIC_IRQ: u8 = 5;
pub(super) const VIRTIO_BLK_RW_PIC_IRQ: u8 = 6;
pub(super) const WORKSPACE_LINUX_CMDLINE: &str = "earlyprintk=serial,ttyS0,115200 console=ttyS0,115200 nokaslr acpi=off noapic nolapic pci=off io_delay=none reboot=t lpj=2000000 tsc=reliable no_timer_check panic=-1 printk.devkmsg=on";

pub(crate) unsafe fn handle_gpu_svc_send(
    mem: &GuestMemTable,
    cr3: u64,
    gva: u64,
    len: usize,
) -> Option<u64> {
    const MAX_MSG: usize =
        cranos_runtime::gpu_protocol::HEADER_BYTES + cranos_runtime::gpu_protocol::MAX_PAYLOAD;
    if len == 0 || len > MAX_MSG || gva.checked_add(len as u64)? >= (1u64 << 47) {
        return None;
    }
    let mut segs = [(0usize, 0usize); 260];
    let mut count = 0usize;
    let mut off = 0usize;
    while off < len {
        let va = gva + off as u64;
        let page_rem = 4096usize - ((va as usize) & 4095);
        let take = (len - off).min(page_rem);
        let gpa = unsafe { crate::svm_mmio::user_read_gpa(mem, cr3, va)? };
        let (host_u64, avail) = mem.translate_chunk(gpa, take)?;
        if avail < take {
            return None;
        }
        let host = host_u64 as usize;
        if count > 0 && segs[count - 1].0 + segs[count - 1].1 == host {
            segs[count - 1].1 += take;
        } else {
            if count >= segs.len() {
                return None;
            }
            segs[count] = (host, take);
            count += 1;
        }
        off += take;
    }
    crate::gpu_bridge::enable_service_hypercall();
    let was_ready = crate::gpu_bridge::is_service_ready();
    if let Err(err) = unsafe { crate::gpu_bridge::push_service_rx_raw(&segs[..count]) } {
        crate::kprintln!("[gpu-service] hypercall rx decode error: {err}");
    } else if !was_ready && crate::gpu_bridge::is_service_ready() {
        crate::kprintln!("[gpu-service] OP_HELLO ready on direct hypercall");
    }
    while let Some(err) = crate::gpu_bridge::take_last_error() {
        crate::kprintln!("[venus-bridge] {err}");
    }
    Some(len as u64)
}

pub(crate) unsafe fn handle_gpu_svc_recv(
    mem: &GuestMemTable,
    cr3: u64,
    gva: u64,
    cap: usize,
    flags: u64,
) -> Option<u64> {
    crate::gpu_bridge::enable_service_hypercall();
    if flags == 1 && cap == 0 {
        return Some(if crate::gpu_bridge::arm_service_hypercall_wake() {
            0
        } else {
            1
        });
    }
    if flags != 0 {
        return None;
    }
    if cap == 0 {
        return Some(0);
    }
    let cap = cap.min(65_536);
    if gva.checked_add(cap as u64)? >= (1u64 << 47) {
        return None;
    }
    let mut segs = [(0usize, 0usize); 17];
    let mut count = 0usize;
    let mut off = 0usize;
    while off < cap {
        let va = gva + off as u64;
        let page_rem = 4096usize - ((va as usize) & 4095);
        let take = (cap - off).min(page_rem);
        let gpa = unsafe { crate::svm_mmio::user_write_gpa(mem, cr3, va)? };
        let (host_u64, avail) = mem.translate_for_write(gpa, take)?;
        if avail < take {
            return None;
        }
        let host = host_u64 as usize;
        if count > 0 && segs[count - 1].0 + segs[count - 1].1 == host {
            segs[count - 1].1 += take;
        } else {
            if count >= segs.len() {
                return None;
            }
            segs[count] = (host, take);
            count += 1;
        }
        off += take;
    }
    let copied = unsafe { crate::gpu_bridge::drain_service_tx_into_raw(&segs[..count]) };
    Some(copied as u64)
}

pub(crate) fn fill_alpha_opaque_swar(pixels: &mut [u8]) {
    const ALPHA_MASK_2PX: u64 = 0xFF00_0000_FF00_0000;
    let (chunks, rem) = pixels.as_chunks_mut::<8>();
    for chunk in chunks {
        let word = u64::from_ne_bytes(*chunk) | ALPHA_MASK_2PX;
        *chunk = word.to_ne_bytes();
    }
    for px in rem.as_chunks_mut::<4>().0 {
        px[3] = 255;
    }
}

pub(super) unsafe fn read_guest_user_bytes(
    mem: &GuestMemTable,
    cr3: u64,
    gva: u64,
    dst: &mut [u8],
) -> Option<()> {
    unsafe { guest_user::read(mem, cr3, gva, dst) }.ok()
}

pub(super) unsafe fn write_guest_user_bytes(
    mem: &GuestMemTable,
    cr3: u64,
    gva: u64,
    src: &[u8],
) -> Option<()> {
    unsafe { guest_user::write(mem, cr3, gva, src) }.ok()
}

pub(crate) unsafe fn inject_user_page_fault(vmcb_pa: u64, fault: PageFault) -> bool {
    const VALID: u64 = 1 << 31;
    let from_program = unsafe { rd_u8(vmcb_pa, SAVE_CPL) } == 3;
    if !from_program || unsafe { rd_u64(vmcb_pa, VMCB_EVENTINJ) } & VALID != 0 {
        return false;
    }
    // Valid | ErrorCodeValid | Exception (3) | Vector 14.
    let event = VALID | (1 << 11) | (3 << 8) | 14 | u64::from(fault.error_code) << 32;
    unsafe {
        wr_u64(vmcb_pa, SAVE_CR2, fault.address);
        wr_u64(vmcb_pa, VMCB_EVENTINJ, event);
    }
    true
}

pub(crate) struct DecodedVfsHypercall {
    pub(crate) max_payload: usize,
    pub(crate) reply_magic: u32,
    pub(crate) decoded: Result<(u32, cranos_runtime::vfs_bridge::Vfs2Request), i16>,
}

pub(crate) unsafe fn decode_vfs_ro_hypercall(
    id: cranos_runtime::surface::Binding,
    mem: &GuestMemTable,
    cr3: u64,
    gva: u64,
    len: usize,
) -> Option<DecodedVfsHypercall> {
    if !crate::vfs_ro::is_authorized(id) {
        return None;
    }
    if !(cranos_runtime::vfs_bridge::HEADER_BYTES
        ..=cranos_runtime::vfs_bridge::MAX_VFS_BULK_BUF_BYTES)
        .contains(&len)
    {
        return None;
    }
    let max_payload = len - cranos_runtime::vfs_bridge::HEADER_BYTES;
    let mut hdr_in = [0u8; cranos_runtime::vfs_bridge::HEADER_BYTES];
    unsafe {
        read_guest_user_bytes(mem, cr3, gva, &mut hdr_in)?;
    }
    let magic_in = u32::from_le_bytes([hdr_in[0], hdr_in[1], hdr_in[2], hdr_in[3]]);
    let reply_magic = if magic_in == cranos_runtime::vfs_bridge::VFS2_MAGIC {
        cranos_runtime::vfs_bridge::VFS2_MAGIC
    } else {
        cranos_runtime::vfs_bridge::VFS_MAGIC
    };
    let req_payload_len =
        u32::from_le_bytes([hdr_in[20], hdr_in[21], hdr_in[22], hdr_in[23]]) as usize;
    let req_total = cranos_runtime::vfs_bridge::HEADER_BYTES.saturating_add(req_payload_len);

    let decoded =
        if req_payload_len <= cranos_runtime::vfs_bridge::MAX_VFS_PATH_BYTES && req_total <= len {
            let mut stack_buf = [0u8; cranos_runtime::vfs_bridge::HEADER_BYTES
                + cranos_runtime::vfs_bridge::MAX_VFS_PATH_BYTES];
            stack_buf[..cranos_runtime::vfs_bridge::HEADER_BYTES].copy_from_slice(&hdr_in);
            if req_payload_len > 0 {
                unsafe {
                    read_guest_user_bytes(
                        mem,
                        cr3,
                        gva + cranos_runtime::vfs_bridge::HEADER_BYTES as u64,
                        &mut stack_buf[cranos_runtime::vfs_bridge::HEADER_BYTES..req_total],
                    )?;
                }
            }
            cranos_runtime::vfs_bridge::decode_request_v2(&stack_buf[..req_total], max_payload)
        } else if req_payload_len <= max_payload && req_total <= len {
            let mut heap_buf = alloc::vec![0u8; req_total];
            heap_buf[..cranos_runtime::vfs_bridge::HEADER_BYTES].copy_from_slice(&hdr_in);
            unsafe {
                read_guest_user_bytes(
                    mem,
                    cr3,
                    gva + cranos_runtime::vfs_bridge::HEADER_BYTES as u64,
                    &mut heap_buf[cranos_runtime::vfs_bridge::HEADER_BYTES..req_total],
                )?;
            }
            cranos_runtime::vfs_bridge::decode_request_v2(&heap_buf, max_payload)
        } else {
            Err(cranos_runtime::vfs_bridge::STATUS_EINVAL)
        };
    Some(DecodedVfsHypercall {
        max_payload,
        reply_magic,
        decoded,
    })
}

pub(crate) unsafe fn write_vfs_ro_reply(
    mem: &GuestMemTable,
    cr3: u64,
    gva: u64,
    max_payload: usize,
    out_magic: u32,
    reply: &crate::vfs_ro::VfsReply,
) -> Option<u64> {
    let take = reply.payload.len().min(max_payload);
    let hdr = cranos_runtime::vfs_bridge::encode_reply_header_v2(
        cranos_runtime::vfs_bridge::VfsReplyHeader {
            magic: out_magic,
            op: reply.op,
            status: reply.status,
            arg0: reply.arg0,
            arg1: reply.arg1,
            payload_len: take,
            aux0: reply.aux0,
            aux1: reply.aux1,
        },
    );
    unsafe {
        write_guest_user_bytes(mem, cr3, gva, &hdr)?;
        if take > 0 {
            write_guest_user_bytes(
                mem,
                cr3,
                gva + cranos_runtime::vfs_bridge::HEADER_BYTES as u64,
                &reply.payload[..take],
            )?;
        }
    }
    Some(0)
}

pub(crate) unsafe fn handle_vfs_ro_hypercall(
    id: cranos_runtime::surface::Binding,
    mem: &GuestMemTable,
    cr3: u64,
    gva: u64,
    len: usize,
) -> Option<u64> {
    let DecodedVfsHypercall {
        max_payload,
        reply_magic,
        decoded,
    } = unsafe { decode_vfs_ro_hypercall(id, mem, cr3, gva, len)? };
    let (out_magic, reply) = match decoded {
        Ok((m, req)) => (m, crate::vfs_ro::handle_rpc_v2(id, req, max_payload)),
        Err(status) => (
            reply_magic,
            crate::vfs_ro::VfsReply {
                op: 0,
                status,
                arg0: 0,
                arg1: 0,
                aux0: 0,
                aux1: 0,
                payload: alloc::vec::Vec::new(),
            },
        ),
    };
    unsafe { write_vfs_ro_reply(mem, cr3, gva, max_payload, out_magic, &reply) }
}

pub(crate) unsafe fn handle_storage_svc_hello(
    service: &Service,
    mem: &GuestMemTable,
    cr3: u64,
    gva: u64,
    len: usize,
) -> Result<u64, CopyError> {
    if len > 4096 {
        return Err(CopyError::Address);
    }
    let mut stack = [0u8; 512];
    let mut heap = Vec::new();
    let buf: &mut [u8] = if len <= stack.len() {
        &mut stack[..len]
    } else {
        heap.resize(len, 0);
        &mut heap
    };
    unsafe { guest_user::read(mem, cr3, gva, buf)? };
    Ok(service.handle_hello(buf))
}

pub(crate) unsafe fn handle_storage_svc_recv(
    service: &Service,
    mem: &GuestMemTable,
    cr3: u64,
    gva: u64,
    cap: usize,
) -> Result<u64, CopyError> {
    if cap == 0 {
        return Ok(u64::from(!service.may_sleep()));
    }
    if !(HEADER_BYTES..=MAX_VFS_BULK_BUF_BYTES).contains(&cap) {
        return Err(CopyError::Address);
    }
    let len = service.handle_recv(cap, |hdr, payload| unsafe {
        guest_user::write(mem, cr3, gva, hdr)?;
        guest_user::write(mem, cr3, gva + HEADER_BYTES as u64, payload)
    })?;
    Ok(len as u64)
}

pub(crate) unsafe fn handle_storage_svc_send(
    service: &Service,
    mem: &GuestMemTable,
    cr3: u64,
    gva: u64,
    len: usize,
) -> Result<u64, CopyError> {
    let reply = match unsafe { read_storage_svc_reply(mem, cr3, gva, len) } {
        // The program sends the same reply again, so the request stays open.
        Err(fault @ CopyError::Page(_)) => return Err(fault),
        Err(CopyError::Address) => None,
        Ok(reply) => Some(reply),
    };
    if service.handle_send(reply) {
        Ok(0)
    } else {
        Err(CopyError::Address)
    }
}

pub(super) unsafe fn read_storage_svc_reply(
    mem: &GuestMemTable,
    cr3: u64,
    gva: u64,
    len: usize,
) -> Result<([u8; HEADER_BYTES], Vec<u8>), CopyError> {
    if !(HEADER_BYTES..=MAX_VFS_BULK_BUF_BYTES).contains(&len) {
        return Err(CopyError::Address);
    }
    let mut hdr = [0u8; HEADER_BYTES];
    unsafe { guest_user::read(mem, cr3, gva, &mut hdr)? };
    let pay_len = u32::from_le_bytes([hdr[20], hdr[21], hdr[22], hdr[23]]) as usize;
    if pay_len > len - HEADER_BYTES {
        return Err(CopyError::Address);
    }
    let mut payload = alloc::vec![0u8; pay_len];
    unsafe { guest_user::read(mem, cr3, gva + HEADER_BYTES as u64, &mut payload)? };
    Ok((hdr, payload))
}

pub(crate) fn handle_zygote_hello(binding: cranos_runtime::surface::Binding, caps: u32) -> u64 {
    crate::zygote_bridge::handle_hello(binding, caps)
}

pub(crate) unsafe fn handle_zygote_recv(
    binding: cranos_runtime::surface::Binding,
    mem: &GuestMemTable,
    cr3: u64,
    gva: u64,
    cap: usize,
) -> Option<u64> {
    if !(cranos_runtime::zygote::ZYGOTE_HEADER_BYTES..=cranos_runtime::zygote::MAX_ZYGOTE_MSG_BYTES)
        .contains(&cap)
    {
        return None;
    }
    let Some(bytes) = crate::zygote_bridge::handle_recv(binding, cap) else {
        return Some(0);
    };
    unsafe { write_guest_user_bytes(mem, cr3, gva, &bytes)? };
    Some(bytes.len() as u64)
}

pub(crate) unsafe fn handle_zygote_event(
    binding: cranos_runtime::surface::Binding,
    mem: &GuestMemTable,
    cr3: u64,
    gva: u64,
    len: usize,
) -> Option<u64> {
    if !(cranos_runtime::zygote::ZYGOTE_HEADER_BYTES..=cranos_runtime::zygote::MAX_ZYGOTE_MSG_BYTES)
        .contains(&len)
    {
        return None;
    }
    let mut stack = [0u8; 512];
    let mut heap = Vec::new();
    let buf: &mut [u8] = if len <= stack.len() {
        &mut stack[..len]
    } else {
        heap.resize(len, 0);
        &mut heap
    };
    unsafe { read_guest_user_bytes(mem, cr3, gva, buf)? };
    Some(crate::zygote_bridge::handle_event(binding, buf))
}

pub(crate) unsafe fn handle_open_inbox_poll(
    id: cranos_runtime::surface::Binding,
    mem: &GuestMemTable,
    cr3: u64,
    gva: u64,
    cap: usize,
    caps: u64,
) -> Option<u64> {
    let Some((name, total_len)) = crate::live_window::poll_open_inbox_meta(id, caps) else {
        return Some(0);
    };
    let name_bytes = name.as_bytes();
    if name_bytes.is_empty() || name_bytes.len() > 255 || name_bytes.len() >= cap {
        return None;
    }
    let mut buf = [0u8; 256];
    buf[..name_bytes.len()].copy_from_slice(name_bytes);
    buf[name_bytes.len()] = 0;
    unsafe {
        write_guest_user_bytes(mem, cr3, gva, &buf[..=name_bytes.len()])?;
    }
    Some(((total_len as u64) << 32) | (name_bytes.len() as u64))
}

pub(crate) unsafe fn handle_open_inbox_read(
    id: cranos_runtime::surface::Binding,
    mem: &GuestMemTable,
    cr3: u64,
    gva: u64,
    offset: u64,
    want: u64,
) -> Option<u64> {
    if offset == u64::MAX {
        let _ = crate::live_window::read_open_inbox_chunk(id, usize::MAX, 0);
        return Some(0);
    }
    let max_len = (want as usize).min(65_536);
    if max_len == 0 {
        return Some(0);
    }
    let (chunk, _) = crate::live_window::read_open_inbox_chunk(id, offset as usize, max_len)?;
    unsafe {
        write_guest_user_bytes(mem, cr3, gva, &chunk)?;
    }
    Some(chunk.len() as u64)
}

pub(crate) unsafe fn handle_clipboard_put(
    id: cranos_runtime::surface::Binding,
    mem: &GuestMemTable,
    cr3: u64,
    gva: u64,
    len: usize,
) -> Option<u64> {
    if len == 0 || len > cranos_runtime::clipboard::MAX_ENTRY_BYTES {
        return None;
    }
    let mut stack = [0u8; 512];
    let mut heap = Vec::new();
    let buf: &mut [u8] = if len <= stack.len() {
        &mut stack[..len]
    } else {
        heap.resize(len, 0);
        &mut heap
    };
    unsafe {
        read_guest_user_bytes(mem, cr3, gva, buf)?;
    }
    if cranos_runtime::guest_request::is_frame(buf) {
        return Some(crate::guest_requests::receive(id, buf));
    }
    crate::clipboard::guest_put_bundle(id, buf).ok()
}

pub(crate) fn handle_window_meta_v2(
    id: cranos_runtime::surface::Binding,
    mem: &GuestMemTable,
    cr3: u64,
    gva: u64,
    len: usize,
) -> u64 {
    if len != cranos_runtime::window_protocol_v2::WindowMetaV2::WIRE_BYTES {
        return u64::MAX;
    }
    let mut raw = [0u8; cranos_runtime::window_protocol_v2::WindowMetaV2::WIRE_BYTES];
    if unsafe { read_guest_user_bytes(mem, cr3, gva, &mut raw) }.is_none() {
        return u64::MAX;
    }
    crate::live_window::handle_meta_v2(id, &raw)
}

pub(crate) fn handle_window_present_v2(
    id: cranos_runtime::surface::Binding,
    mem: &GuestMemTable,
    cr3: u64,
    gva: u64,
    len: usize,
) -> u64 {
    use cranos_runtime::window_protocol_v2::{PixelFormatV2, PresentV2};
    if len != PresentV2::WIRE_BYTES {
        return u64::MAX;
    }
    let mut raw = [0u8; PresentV2::WIRE_BYTES];
    if unsafe { read_guest_user_bytes(mem, cr3, gva, &mut raw) }.is_none() {
        return u64::MAX;
    }
    let Some(desc) = PresentV2::from_bytes(&raw) else {
        return u64::MAX;
    };
    let Some(fmt) = PixelFormatV2::from_u32(desc.pixel_format) else {
        return u64::MAX;
    };
    let pixels = if fmt == PixelFormatV2::VenusResId {
        Vec::new()
    } else {
        let Some(total_bytes) = desc.tight_pixel_bytes() else {
            return u64::MAX;
        };
        let row_bytes = (desc.raster_w as usize).saturating_mul(4);
        let stride = desc.stride_bytes as usize;
        let mut buf = alloc::vec![0u8; total_bytes];
        for y in 0..desc.raster_h as usize {
            let Some(row_gva) = desc.pixels_gva.checked_add((y * stride) as u64) else {
                return u64::MAX;
            };
            if unsafe {
                read_guest_user_bytes(
                    mem,
                    cr3,
                    row_gva,
                    &mut buf[y * row_bytes..(y + 1) * row_bytes],
                )
            }
            .is_none()
            {
                return u64::MAX;
            }
        }
        match fmt {
            PixelFormatV2::Xrgb8888 => cranos_runtime::surface::convert_xrgb(&mut buf),
            PixelFormatV2::Argb8888Premul => {
                // Convert BGRA premultiplied (Wayland WL_SHM_FORMAT_ARGB8888) -> RGBA premultiplied
                // while preserving alpha for CSD drop shadows.
                bgra_to_rgba_in_place(&mut buf);
            }
            PixelFormatV2::VenusResId => {}
        }
        buf
    };
    crate::live_window::present_v2(id, &desc, pixels)
}

pub(crate) fn handle_clipboard_poll(id: cranos_runtime::surface::Binding) -> u64 {
    match crate::clipboard::guest_poll(id) {
        Some((generation, len)) => ((len as u64) << 32) | (generation & 0xFFFF_FFFF),
        None => 0,
    }
}

pub(crate) unsafe fn handle_clipboard_get(
    id: cranos_runtime::surface::Binding,
    mem: &GuestMemTable,
    cr3: u64,
    gva: u64,
    offset: u64,
    want: u64,
) -> Option<u64> {
    if offset == u64::MAX {
        let _ = crate::clipboard::guest_read_chunk(id, usize::MAX, 0);
        return Some(0);
    }
    let max_len = (want as usize).min(65_536);
    if max_len == 0 {
        return Some(0);
    }
    let chunk = crate::clipboard::guest_read_chunk(id, offset as usize, max_len)?;
    if !chunk.is_empty() {
        unsafe {
            write_guest_user_bytes(mem, cr3, gva, &chunk)?;
        }
    }
    Some(chunk.len() as u64)
}

pub(crate) fn pending_device_irq(
    bus: &crate::svm_mmio::MmioBus<'_>,
    pic_imr: u8,
    next: &mut usize,
) -> Option<u8> {
    let lines = [
        (VIRTIO_BLK_PIC_IRQ, bus.blk_irq_pending()),
        (VIRTIO_BLK_RW_PIC_IRQ, bus.blk_rw_irq_pending()),
        (7, bus.render_irq_pending()),
        (
            3,
            bus.volume_irq_pending() || bus.gpu_ctrl_irq_pending() || bus.balloon_irq_pending(),
        ),
    ];
    for _ in 0..lines.len() {
        let (line, pending) = lines[*next];
        *next = (*next + 1) % lines.len();
        if pending && pic_imr & (1 << line) == 0 {
            return Some(line);
        }
    }
    None
}
