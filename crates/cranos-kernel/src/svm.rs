//! Minimal bare-metal AMD `SVM` (`VMRUN` + `NPT`) Type-1 hypervisor scaffold (Track D).
//!
//! Enables on-demand disposable legacy micro-VMs with zero always-on Linux daemon:
//! - Probes `CPUID 0x8000_0001` (`SVM`) and `0x8000_000A` (`NASID`, `NPT`, `NRIPS`).
//! - Checks `MSR_VM_CR` (`0xC001_0114` `SVMDIS`) without touching AMD-only MSRs on Intel.
//! - Builds a 4-level AMD `NPT` nested page table and 4 KiB `VMCB` (AMD APM Vol 2 App B).
//! - Executes a verified opt-in `VMRUN` guest (`mov eax, 19; add eax, 23; vmmcall`)
//!   inside `clgi; vmrun; stgi` and restores `EFER.SVME` cleanly afterward.

use alloc::boxed::Box;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::arch::asm;
use core::ptr::write_volatile;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::mem;
use crate::read_later::read_later;
use crate::ring0;
use crate::storage_bridge::{Service, main_service, stick_service};
use cranos_runtime::close_wait::{Order, SaveOrder};
use cranos_runtime::frame_pool::{ContiguousLease, SparseVmId};
pub(crate) use cranos_runtime::guest::Window;
use cranos_runtime::guest::{Budget, Exhausted};
use cranos_runtime::guest_kernel;
use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::guest_memory::{GuestRamLayout, SLOTS};
use cranos_runtime::guest_room;
use cranos_runtime::guest_user::{self, CopyError, PageFault};
use cranos_runtime::home_mark::Folder;
use cranos_runtime::kernel_svm_smp_uefi_hotpath::{
    BootLinuxJsonView, SerialChunkBuf, ServiceExitStatsSnap, ServiceExitsSnap,
    SnapshotCaptureJsonView, SnapshotRestoreJsonView, SvmProbeJsonView, SvmStatusView,
    bgra_to_rgba_in_place, write_boot_linux_json_into, write_snapshot_capture_json_into,
    write_snapshot_restore_json_into, write_svm_probe_json_into, write_svm_status_json_into,
};
use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::{
    LongModeProbeJsonView, PciProbeJsonView, VenusProbeJsonView, VirtioProbeJsonView,
    WindowProbeJsonView, build_guest_launch_scripts, build_linux_workspace_cmdline,
    format_candidate_failure_reason, format_fs_read_err, format_joined_3, format_joined_5,
    format_mib_limit_err, format_mib_opt_stack, format_snapshot_missing_err,
    format_svm_missing_caps_err, format_svm_tls_corrupt_err, format_svm_unsupported_vendor_err,
    format_vol_rel_path, format_workspace_decode_err, with_app_snap_key,
    with_gpu_service_cmdline_bytes, write_long_mode_probe_json_into,
    write_pci_passthrough_probe_json_into, write_snapshot_capture_cmdline_into,
    write_storage_service_cmdline_into, write_venus_probe_json_into, write_virtio_probe_json_into,
    write_vol_rel_path_into, write_window_probe_json_into,
};
use cranos_runtime::vfs_bridge::{HEADER_BYTES, MAX_VFS_BULK_BUF_BYTES};
use cranos_runtime::win_platform::VirtualRtc;

pub(crate) mod linux_base;

pub(crate) const MSR_EFER: u32 = 0xC000_0080;
const MSR_VM_CR: u32 = 0xC001_0114;
pub(crate) const MSR_VM_HSAVE_PA: u32 = 0xC001_0117;
pub(crate) const EFER_LME: u64 = 1 << 8;
pub(crate) const EFER_LMA: u64 = 1 << 10;
pub(crate) const EFER_NXE: u64 = 1 << 11;
pub(crate) const EFER_SVME: u64 = 1 << 12;
const VM_CR_SVMDIS: u64 = 1 << 4;
const MAX_INITRD_BYTES: usize = 64 * 1024 * 1024;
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
const SAVE: usize = 0x400;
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
static SINGLE_VCPU_SNAP_SURFACE: AtomicU64 = AtomicU64::new(0);
static SINGLE_VCPU_SAVE_ORDER: SaveOrder = SaveOrder::new();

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

struct SingleVcpuSnapGuard(u64);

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

const SHARED_FB_GPA: u64 = 0x0010_0000;
const MAX_SERIAL_BYTES: usize = 64 * 1024;
const MAX_NPT_PD_PAGES: usize = 4; // Up to 4 GiB via 2 MiB NPT huge pages
const MAX_BZIMAGE_BYTES: usize = 64 * 1024 * 1024;
const MAX_GUEST_TSC_CYCLES: u64 = 120_000_000_000;
const VIRTIO_BLK_PIC_IRQ: u8 = 5;
const VIRTIO_BLK_RW_PIC_IRQ: u8 = 6;
const WORKSPACE_LINUX_CMDLINE: &str = "earlyprintk=serial,ttyS0,115200 console=ttyS0,115200 nokaslr acpi=off noapic nolapic pci=off io_delay=none reboot=t lpj=2000000 tsc=reliable no_timer_check panic=-1 printk.devkmsg=on";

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

unsafe fn read_guest_user_bytes(
    mem: &GuestMemTable,
    cr3: u64,
    gva: u64,
    dst: &mut [u8],
) -> Option<()> {
    unsafe { guest_user::read(mem, cr3, gva, dst) }.ok()
}

unsafe fn write_guest_user_bytes(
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

unsafe fn read_storage_svc_reply(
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

/// Output produced by executing a workspace script inside a disposable AMD SVM Linux micro-VM.
pub struct VmExecOutput {
    pub exit_code: u64,
    pub total_exits: u32,
    pub blk_reads: u32,
    pub arena_bytes_after: usize,
    pub serial_out: Vec<u8>,
    pub out_files: Vec<(String, Vec<u8>)>,
}
const DEFAULT_LINUX_CMDLINE: &str = "earlyprintk=serial,ttyS0,115200 console=ttyS0,115200 nokaslr acpi=off noapic nolapic pci=off io_delay=none reboot=t lpj=2000000 tsc=reliable no_timer_check panic=-1";
pub(crate) const GPU_SERVICE_LINUX_CMDLINE: &str = "console=ttyS0,115200 loglevel=5 nokaslr acpi=off noapic pci=conf1 io_delay=none reboot=t lpj=2000000 tsc=reliable no_timer_check panic=-1 printk.devkmsg=on";
const PROGRAM_LINUX_CMDLINE: &str = "console=ttyS0,115200 quiet loglevel=1 noreplace-smp nokaslr acpi=off noapic pci=off io_delay=none reboot=t tsc=reliable no_timer_check rcupdate.rcu_expedited=1 panic=-1 printk.devkmsg=on";
const PROGRAM_LINUX_CMDLINE_ONE_CPU: &str = "console=ttyS0,115200 quiet loglevel=1 noreplace-smp nokaslr acpi=off noapic nolapic pci=off io_delay=none reboot=t tsc=reliable no_timer_check rcupdate.rcu_expedited=1 panic=-1 printk.devkmsg=on";

/// Guest general-purpose registers not stored automatically inside the AMD VMCB.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct GuestRegs {
    pub rbx: u64,
    pub rcx: u64,
    pub rdx: u64,
    pub rsi: u64,
    pub rdi: u64,
    pub rbp: u64,
    pub r8: u64,
    pub r9: u64,
    pub r10: u64,
    pub r11: u64,
    pub r12: u64,
    pub r13: u64,
    pub r14: u64,
    pub r15: u64,
}

/// One disjoint reservation. The matching control slot stays pinned across polls.
pub struct DisposableGuestRam {
    lease: ContiguousLease,
    pub phys_base: u64,
    pub size_bytes: usize,
}

impl DisposableGuestRam {
    pub fn allocate(size_bytes: usize) -> Result<Self, String> {
        let (phys_base, lease) = mem::acquire_vm_arena(size_bytes).map_err(String::from)?;
        Ok(Self {
            phys_base,
            size_bytes: lease.bytes(),
            lease,
        })
    }
}

impl Drop for DisposableGuestRam {
    fn drop(&mut self) {
        // Do not touch quarantined pages. Every new guest scrubs all its pages
        // before the first VMRUN, including after a cancelled partial scrub.
        mem::release_vm_arena(self.lease);
    }
}

enum GuestRamBacking {
    Contiguous(DisposableGuestRam),
    Sparse {
        vm_id: SparseVmId,
        size_bytes: usize,
    },
}

impl GuestRamBacking {
    fn size_bytes(&self) -> usize {
        match self {
            Self::Contiguous(ram) => ram.size_bytes,
            Self::Sparse { size_bytes, .. } => *size_bytes,
        }
    }

    fn contiguous_lease(&self) -> Option<(u64, ContiguousLease)> {
        match self {
            Self::Contiguous(ram) => Some((ram.phys_base, ram.lease)),
            Self::Sparse { .. } => None,
        }
    }

    fn sparse_vm_id(&self) -> Option<SparseVmId> {
        match self {
            Self::Contiguous(_) => None,
            Self::Sparse { vm_id, .. } => Some(*vm_id),
        }
    }
}

impl Drop for GuestRamBacking {
    fn drop(&mut self) {
        if let Self::Sparse { vm_id, .. } = self {
            let _ = mem::release_all_sparse_guest_frames(*vm_id);
        }
    }
}

/// Summary returned when a 64-bit direct-boot micro-VM guest yields or halts.
pub struct GuestRunResult {
    shutdown: Option<u64>,
    exhausted: Option<Exhausted>,
    pub exit_code: u64,
    pub exit_info1: u64,
    pub exit_info2: u64,
    pub guest_rax: u64,
    pub guest_rip: u64,
    pub guest_cr2: u64,
    pub guest_cr3: u64,
    pub guest_cr4: u64,
    pub total_exits: u32,
    pub io_exits: u32,
    pub msr_exits: u32,
    pub cpuid_exits: u32,
    pub pause_exits: u32,
    pub intr_exits: u32,
    pub mmio_exits: u32,
    pub pci_npt_syncs: u32,
    pub pci_msix_traps: u32,
    pub pci_msix_vector0: Option<u8>,
    pub iommu_summary: Option<cranos_runtime::iommu_domain::IsolationSummary>,
    pub virtio_status: u32,
    pub virtio_console_out: Vec<u8>,
    pub virtio_blk_reads: u32,
    pub virtio_blk_writes_rejected: u32,
    pub virtio_notifies: u32,
    pub window_presents: u32,
    pub window_rejected: u32,
    pub window_w: u32,
    pub window_h: u32,
    pub window_rgba: Vec<u8>,
    pub guest_r8: u64,
    pub guest_r9: u64,
    pub guest_r10: u64,
    pub guest_r11: u64,
    pub guest_r12: u64,
    pub serial_out: Vec<u8>,
    pub shared_px: [u8; 4],
    pub arena_bytes_during: usize,
    pub timed_out: bool,
    pub cow_faults: u64,
    pub demand_faults: u64,
    pub fork_us: u64,
    pub captured_snapshot_us: u64,
}

pub(crate) static LAST_WINDOW_W: AtomicU64 = AtomicU64::new(0);
pub(crate) static LAST_WINDOW_H: AtomicU64 = AtomicU64::new(0);
pub(crate) static LAST_WINDOW_PRESENTS: AtomicU64 = AtomicU64::new(0);

static PROBE_RUNS: AtomicU64 = AtomicU64::new(0);
static LAST_EXIT_CODE: AtomicU64 = AtomicU64::new(0);
static LAST_GUEST_RAX: AtomicU64 = AtomicU64::new(0);

static ACTIVE_VR_GUESTS: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);

/// Returns `true` while any VR-bus (`vrbus`) container guest is actively running.
pub fn has_active_vr_guest() -> bool {
    ACTIVE_VR_GUESTS.load(Ordering::Acquire) > 0
}

struct ActiveVrGuestGuard(bool);

impl ActiveVrGuestGuard {
    fn new(vrbus: bool) -> Self {
        if vrbus {
            ACTIVE_VR_GUESTS.fetch_add(1, Ordering::AcqRel);
        }
        Self(vrbus)
    }
}

impl Drop for ActiveVrGuestGuard {
    fn drop(&mut self) {
        if self.0 {
            ACTIVE_VR_GUESTS.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

pub(crate) static AP_GPU_BLK_CHANNEL: crate::svm_mmio::ApBlkChannel =
    crate::svm_mmio::ApBlkChannel::new();
static AP_GPU_STOP: AtomicBool = AtomicBool::new(false);

const SERVICE_HALT_POLL_START_US: u64 = 4;
const SERVICE_HALT_POLL_MAX_US: u64 = 30;

#[derive(Clone, Copy)]
#[repr(usize)]
enum ServiceExitStat {
    Intr = 0,
    Hlt = 1,
    HaltPollHit = 2,
    Io = 3,
    Msr = 4,
    NpfPci = 5,
    NpfMmio = 6,
    Cpuid = 7,
}

const SERVICE_EXIT_STAT_COUNT: usize = 8;

struct AtomicServiceExitStats([AtomicU64; SERVICE_EXIT_STAT_COUNT]);

impl AtomicServiceExitStats {
    const fn new() -> Self {
        Self([const { AtomicU64::new(0) }; SERVICE_EXIT_STAT_COUNT])
    }

    fn reset(&self) {
        for slot in &self.0 {
            slot.store(0, Ordering::Relaxed);
        }
    }

    fn flush_from(&self, local: &mut [u64; SERVICE_EXIT_STAT_COUNT]) {
        for (dst, src) in self.0.iter().zip(local.iter_mut()) {
            if *src != 0 {
                dst.fetch_add(*src, Ordering::Relaxed);
                *src = 0;
            }
        }
    }

    fn load(&self, kind: ServiceExitStat) -> u64 {
        self.0[kind as usize].load(Ordering::Relaxed)
    }
}

static SERVICE_EXIT_STATS: AtomicServiceExitStats = AtomicServiceExitStats::new();

fn service_exit_stats_snap() -> ServiceExitsSnap {
    if let Some(smp_snap) = crate::svm_smp::smp_service_exit_stats_snap() {
        return ServiceExitsSnap::Smp(smp_snap);
    }
    ServiceExitsSnap::Single(ServiceExitStatsSnap {
        intr: SERVICE_EXIT_STATS.load(ServiceExitStat::Intr),
        hlt: SERVICE_EXIT_STATS.load(ServiceExitStat::Hlt),
        halt_poll_hit: SERVICE_EXIT_STATS.load(ServiceExitStat::HaltPollHit),
        ipi_skipped: crate::gpu_bridge::service_ipi_skipped(),
        io: SERVICE_EXIT_STATS.load(ServiceExitStat::Io),
        msr: SERVICE_EXIT_STATS.load(ServiceExitStat::Msr),
        npf_pci: SERVICE_EXIT_STATS.load(ServiceExitStat::NpfPci),
        npf_mmio: SERVICE_EXIT_STATS.load(ServiceExitStat::NpfMmio),
        cpuid: SERVICE_EXIT_STATS.load(ServiceExitStat::Cpuid),
    })
}

/// Returns `true` when the dedicated AP `gpu_service` micro-VM has a pending
/// block read, deferred BAR1 update, shutdown acknowledgement, or stop transition for BSP.
pub fn gpu_service_ap_needs_bsp_tick() -> bool {
    let ap_done = if crate::svm_smp::is_smp_service_active() {
        crate::svm_smp::is_smp_service_done()
    } else {
        crate::smp::is_dedicated_ap_done()
    };
    AP_GPU_BLK_CHANNEL.has_pending()
        || ap_done
        || crate::gpu_bridge::has_pending_fb_updates()
        || crate::gpu_bridge::is_service_stopping()
}

unsafe fn write_mp_tables_to_guest(mem: &GuestMemTable, mp: &cranos_runtime::mp_table::MpTables) {
    unsafe {
        let _ = mem.write_bytes(cranos_runtime::mp_table::MP_FP_GPA, &mp.floating_pointer);
        let _ = mem.write_bytes(cranos_runtime::mp_table::MP_CFG_GPA, &mp.config_table);
    }
}

#[derive(Clone, Debug)]
pub struct SvmCaps {
    pub vendor: [u8; 12],
    pub is_amd: bool,
    pub svm_supported: bool,
    pub svmdis: bool,
    pub svm_lock: bool,
    pub rev: u8,
    pub nasid: u32,
    pub npt: bool,
    pub lbr_virt: bool,
    pub nrips: bool,
    pub vmcb_clean: bool,
    pub flush_by_asid: bool,
    pub decode_assists: bool,
}

#[inline]
pub(crate) unsafe fn rdmsr(msr: u32) -> u64 {
    let lo: u32;
    let hi: u32;
    unsafe {
        asm!("rdmsr", in("ecx") msr, out("eax") lo, out("edx") hi, options(nostack, preserves_flags));
    }
    ((hi as u64) << 32) | (lo as u64)
}

#[inline]
pub(crate) unsafe fn wrmsr(msr: u32, val: u64) {
    unsafe {
        asm!(
            "wrmsr",
            in("ecx") msr,
            in("eax") (val as u32),
            in("edx") ((val >> 32) as u32),
            options(nostack, preserves_flags)
        );
    }
}

/// Probes CPUID and AMD `VM_CR` safely across AMD, Intel, and QEMU virtual CPUs.
pub fn probe() -> SvmCaps {
    let (_, ebx, ecx, edx) = ring0::cpuid_read(0, 0);
    let mut vendor = [0u8; 12];
    vendor[0..4].copy_from_slice(&ebx.to_le_bytes());
    vendor[4..8].copy_from_slice(&edx.to_le_bytes());
    vendor[8..12].copy_from_slice(&ecx.to_le_bytes());
    let is_amd = &vendor == b"AuthenticAMD";

    let (max_ext, _, _, _) = ring0::cpuid_read(0x8000_0000, 0);
    let svm_supported = if is_amd && max_ext >= 0x8000_0001 {
        let (_, _, ext_ecx, _) = ring0::cpuid_read(0x8000_0001, 0);
        (ext_ecx & (1 << 2)) != 0
    } else {
        false
    };

    let mut caps = SvmCaps {
        vendor,
        is_amd,
        svm_supported,
        svmdis: false,
        svm_lock: false,
        rev: 0,
        nasid: 0,
        npt: false,
        lbr_virt: false,
        nrips: false,
        vmcb_clean: false,
        flush_by_asid: false,
        decode_assists: false,
    };

    if svm_supported {
        if max_ext >= 0x8000_000A {
            let (eax, ebx, _, edx) = ring0::cpuid_read(0x8000_000A, 0);
            caps.rev = (eax & 0xFF) as u8;
            caps.nasid = ebx;
            caps.npt = (edx & (1 << 0)) != 0;
            caps.lbr_virt = (edx & (1 << 1)) != 0;
            caps.nrips = (edx & (1 << 3)) != 0;
            caps.vmcb_clean = (edx & (1 << 5)) != 0;
            caps.flush_by_asid = (edx & (1 << 6)) != 0;
            caps.decode_assists = (edx & (1 << 7)) != 0;
        }
        let vm_cr = unsafe { rdmsr(MSR_VM_CR) };
        caps.svm_lock = (vm_cr & (1 << 3)) != 0;
        caps.svmdis = (vm_cr & VM_CR_SVMDIS) != 0;
    }

    caps
}

/// Clears `EFER.SVME` and zeroes `MSR_VM_HSAVE_PA` on the current CPU core before warm kernel
/// handoff whenever AMD SVM is supported. Safe to call on Intel and non-SVM hypervisors.
pub fn quiesce_for_warm_handoff() {
    let max_ext = core::arch::x86_64::__cpuid(0x8000_0000).eax;
    if max_ext < 0x8000_0001 {
        return;
    }
    let ext1 = core::arch::x86_64::__cpuid(0x8000_0001);
    if (ext1.ecx & (1 << 2)) == 0 {
        return;
    }
    if let Some(efer) = crate::idt::safe_rdmsr_local(MSR_EFER)
        && (efer & EFER_SVME) != 0
    {
        let _ = ring0::safe_wrmsr(MSR_EFER, efer & !EFER_SVME);
    }
    let _ = ring0::safe_wrmsr(MSR_VM_HSAVE_PA, 0);
}

#[inline]
pub(crate) unsafe fn wr_u8(base: u64, off: usize, v: u8) {
    unsafe { write_volatile((base as *mut u8).add(off), v) };
}
#[inline]
pub(crate) unsafe fn wr_u16(base: u64, off: usize, v: u16) {
    unsafe { write_volatile((base as *mut u8).add(off) as *mut u16, v) };
}
#[inline]
pub(crate) unsafe fn wr_u32(base: u64, off: usize, v: u32) {
    unsafe { write_volatile((base as *mut u8).add(off) as *mut u32, v) };
}
#[inline]
pub(crate) unsafe fn wr_u64(base: u64, off: usize, v: u64) {
    unsafe { write_volatile((base as *mut u8).add(off) as *mut u64, v) };
}
struct DisplayBar1OuterGuard {
    generation: Option<u64>,
    func0: cranos_runtime::iommu_domain::PciFuncInfo,
    expected_bar1_base: u64,
    saved_bar1_block: Option<u32>,
    finished: bool,
}

impl DisplayBar1OuterGuard {
    fn acquire_if_overlapping(
        func0: cranos_runtime::iommu_domain::PciFuncInfo,
        gpu_service_ctrl: bool,
    ) -> Result<Option<Self>, String> {
        let Some(console) = crate::fb::console_geometry() else {
            return Ok(None);
        };
        let Some((bar1_base, max_bar1_size)) =
            crate::pci_passthrough::read_func0_bar1_base_and_max_size(func0)
        else {
            return Ok(None);
        };
        if cranos_runtime::bar1_console::classify_bar1_console_overlap(
            console,
            bar1_base,
            max_bar1_size,
        ) == cranos_runtime::bar1_console::Bar1ConsoleOverlap::Disjoint
        {
            return Ok(None);
        }
        let Some(generation) = crate::fb::begin_service_bar1_probe() else {
            return Err(String::from(
                "display BAR1 unavailable (previous teardown still suspended)",
            ));
        };
        if gpu_service_ctrl && !crate::gpu_bridge::record_active_service_bar1_generation(generation)
        {
            crate::fb::cancel_disjoint_bar1_probe(generation);
            return Err(String::from("GPU-service cancelled before BAR1 attach"));
        }
        let saved_bar1_block = crate::pci_passthrough::snapshot_host_bar1_block(func0);
        Ok(Some(Self {
            generation: Some(generation),
            func0,
            expected_bar1_base: bar1_base,
            saved_bar1_block,
            finished: false,
        }))
    }

    fn release_disjoint(mut self) {
        if let Some(generation) = self.generation {
            crate::fb::cancel_disjoint_bar1_probe(generation);
        }
        self.finished = true;
    }

    fn finish(mut self, flr_ok: bool) {
        self.restore(flr_ok);
        self.finished = true;
    }

    fn restore(&self, flr_ok: bool) {
        let quarantined = crate::iommu::is_quarantined();
        let (aperture_ok, bar1_blk, restored_from) = if !flr_ok || quarantined {
            (false, None, None)
        } else {
            crate::pci_passthrough::verify_and_restore_host_bar1_aperture(
                self.func0,
                self.expected_bar1_base,
                self.saved_bar1_block,
            )
        };
        crate::fb::restore_host_bar1_and_redraw(
            flr_ok,
            quarantined,
            aperture_ok,
            bar1_blk,
            restored_from,
        );
    }
}

impl Drop for DisplayBar1OuterGuard {
    fn drop(&mut self) {
        if !self.finished {
            self.restore(true);
        }
    }
}

struct DisplayBar1InnerGuard {
    generation: Option<u64>,
}

impl Drop for DisplayBar1InnerGuard {
    fn drop(&mut self) {
        if let Some(generation) = self.generation {
            crate::fb::suspend_bar1_for_teardown_generation(generation);
        } else {
            crate::fb::suspend_bar1_for_teardown();
        }
    }
}

unsafe fn configure_gpu_service_screen_info(
    mem: &GuestMemTable,
    boot_params_gpa: u64,
    generation: u64,
    bar1_spec: (u64, u64, u64),
) {
    let Some(console) = crate::fb::console_geometry() else {
        return;
    };
    let (guest_bar1_base, host_bar1_base, bar1_size) = bar1_spec;
    let Some(plan) = cranos_runtime::bar1_console::ScreenInfoPlan::from_console_and_bar1(
        console,
        guest_bar1_base,
        host_bar1_base,
        bar1_size,
    ) else {
        crate::kprintln!(
            "[gpu-service] EFI screen_info skipped (gop={:#x} bar1={:#x} size={:#x})",
            console.phys_base,
            host_bar1_base,
            bar1_size,
        );
        return;
    };
    let Some(gbase) = mem.linear_base() else {
        return;
    };
    let ram_bytes = mem.ram_bytes();
    if boot_params_gpa == 0 || (boot_params_gpa as usize).saturating_add(4096) > ram_bytes {
        return;
    }
    let bp = unsafe { core::slice::from_raw_parts_mut((gbase + boot_params_gpa) as *mut u8, 4096) };
    if let Err(err) = plan.write_into_boot_params(bp) {
        crate::kprintln!("[gpu-service] EFI screen_info write skipped: {}", err);
        return;
    }
    let cmdline_gpa = u64::from(u32::from_le_bytes([
        bp[0x228], bp[0x229], bp[0x22A], bp[0x22B],
    ]));
    if cmdline_gpa != 0 && (cmdline_gpa as usize).saturating_add(1024) <= ram_bytes {
        let cmd_buf =
            unsafe { core::slice::from_raw_parts_mut((gbase + cmdline_gpa) as *mut u8, 1024) };
        let len = cmd_buf
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(cmd_buf.len());
        let arg = cranos_runtime::bar1_console::SYSFB_BLACKLIST_ARG.as_bytes();
        let existing = core::str::from_utf8(&cmd_buf[..len]).unwrap_or("");
        if !existing.contains(cranos_runtime::bar1_console::SYSFB_BLACKLIST_ARG)
            && len.saturating_add(1 + arg.len()) < cmd_buf.len()
        {
            cmd_buf[len] = b' ';
            cmd_buf[len + 1..len + 1 + arg.len()].copy_from_slice(arg);
            cmd_buf[len + 1 + arg.len()] = 0;
        }
    }
    crate::fb::record_advertised_screen_info(generation, plan.guest_bar1_base, plan.reserved_bytes);
    crate::kprintln!(
        "[gpu-service] advertised EFI screen_info ({}x{} stride={} lfb={:#x} size={}B reserved={}B, sysfb_init blacklisted)",
        console.width,
        console.height,
        console.stride_pixels,
        plan.guest_bar1_base,
        plan.framebuffer_bytes,
        plan.reserved_bytes,
    );
}

#[inline]
pub(crate) unsafe fn rd_u8(base: u64, off: usize) -> u8 {
    unsafe { ((base as usize + off) as *const u8).read_volatile() }
}

#[inline]
pub(crate) unsafe fn rd_u16(base: u64, off: usize) -> u16 {
    unsafe { core::ptr::read_volatile((base as *const u8).add(off) as *const u16) }
}

#[inline]
pub(crate) unsafe fn rd_u32(base: u64, off: usize) -> u32 {
    unsafe { core::ptr::read_volatile((base as *const u8).add(off) as *const u32) }
}

#[inline]
pub(crate) unsafe fn rd_u64(base: u64, off: usize) -> u64 {
    unsafe { core::ptr::read_volatile((base as *const u8).add(off) as *const u64) }
}

pub(crate) unsafe fn read_seg(
    vmcb: u64,
    off: usize,
) -> cranos_runtime::vm_snapshot::SegmentSnapshot {
    unsafe {
        cranos_runtime::vm_snapshot::SegmentSnapshot {
            selector: rd_u16(vmcb, off),
            attrib: rd_u16(vmcb, off + 2),
            limit: rd_u32(vmcb, off + 4),
            base: rd_u64(vmcb, off + 8),
        }
    }
}

pub(crate) unsafe fn write_seg(
    vmcb: u64,
    off: usize,
    selector: u16,
    attrib: u16,
    limit: u32,
    base: u64,
) {
    unsafe {
        wr_u16(vmcb, off, selector);
        wr_u16(vmcb, off + 2, attrib);
        wr_u32(vmcb, off + 4, limit);
        wr_u64(vmcb, off + 8, base);
    }
}

#[repr(C, align(64))]
pub(crate) struct XsaveState([u8; 832]);

impl XsaveState {
    pub(crate) fn reset_default() -> Self {
        let mut s = Self([0u8; 832]);
        s.0[0..2].copy_from_slice(&0x037Fu16.to_le_bytes());
        s.0[24..28].copy_from_slice(&0x1F80u32.to_le_bytes());
        // XSTATE_BV = x87 | SSE so XRSTOR64 loads FCW/MXCSR and initializes YMM_Hi128 to zero.
        s.0[512..520].copy_from_slice(&0x3u64.to_le_bytes());
        s
    }

    pub(crate) fn as_bytes(&self) -> &[u8] {
        &self.0
    }

    pub(crate) fn load_bytes(&mut self, src: &[u8]) {
        let take = src.len().min(self.0.len());
        self.0[..take].copy_from_slice(&src[..take]);
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct HostXsaveCaps {
    pub(crate) host_xcr0: u64,
    pub(crate) host_sub1_eax: u32,
}

#[repr(C)]
struct Xcr0Pair {
    host: u64,
    guest: u64,
}

pub(crate) fn probe_host_xsave_avx() -> Option<HostXsaveCaps> {
    let (_, _, c1, _) = ring0::cpuid_read(1, 0);
    let required = (1u32 << 26) | (1u32 << 27) | (1u32 << 28); // XSAVE | OSXSAVE | AVX
    if (c1 & required) != required {
        return None;
    }
    let (a0, _, _, _) = ring0::cpuid_read(0xD, 0);
    if (a0 & 0x7) != 0x7 {
        return None;
    }
    let (a2, b2, _, _) = ring0::cpuid_read(0xD, 2);
    if a2 != cranos_runtime::svm_xstate::YMM_HI_SIZE
        || b2 != cranos_runtime::svm_xstate::YMM_HI_OFFSET
    {
        return None;
    }
    let (lo, hi): (u32, u32);
    unsafe {
        asm!(
            "xgetbv",
            in("ecx") 0u32,
            out("eax") lo,
            out("edx") hi,
            options(nomem, nostack)
        );
    }
    let host_xcr0 = (lo as u64) | ((hi as u64) << 32);
    if (host_xcr0 & 0x7) != 0x7 {
        return None;
    }
    let (host_sub1_eax, _, _, _) = ring0::cpuid_read(0xD, 1);
    Some(HostXsaveCaps {
        host_xcr0,
        host_sub1_eax,
    })
}

pub(crate) unsafe fn handle_guest_xsetbv(
    vmcb_pa: u64,
    regs: &GuestRegs,
    host_xsave: Option<HostXsaveCaps>,
    guest_xcr0: &mut u64,
) {
    let cpl = unsafe { rd_u8(vmcb_pa, SAVE_CPL) };
    let cr4 = unsafe { rd_u64(vmcb_pa, SAVE_CR4) };
    let eax = unsafe { rd_u64(vmcb_pa, SAVE_RAX) } as u32;
    let valid = host_xsave.and_then(|caps| {
        if cpl != 0 || (cr4 & (1 << 18)) == 0 {
            return None;
        }
        cranos_runtime::svm_xstate::validate_guest_xsetbv(
            regs.rcx as u32,
            eax,
            regs.rdx as u32,
            caps.host_xcr0,
        )
    });
    if let Some(new_xcr0) = valid {
        *guest_xcr0 = new_xcr0;
        let nrip = unsafe { rd_u64(vmcb_pa, VMCB_NEXT_RIP) };
        let next = if nrip != 0 {
            nrip
        } else {
            unsafe { rd_u64(vmcb_pa, SAVE_RIP) }.wrapping_add(3)
        };
        unsafe { wr_u64(vmcb_pa, SAVE_RIP, next) };
    } else {
        // Inject #GP(0): Valid | ErrorCodeValid | Exception (3) | Vector 13.
        unsafe {
            wr_u64(
                vmcb_pa,
                VMCB_EVENTINJ,
                (1u64 << 31) | (1u64 << 11) | (3u64 << 8) | 13,
            )
        };
    }
}

#[inline(never)]
pub(crate) unsafe fn execute_vmrun_regs(
    vmcb_pa: u64,
    host_vmcb_pa: u64,
    regs: *mut GuestRegs,
    host_fx: *mut XsaveState,
    guest_fx: *mut XsaveState,
) {
    unsafe {
        asm!(
            "push rbx",
            "push rbp",
            "push r12",
            "push r13",
            "push r14",
            "push r15",
            "pushfq",
            "cli",
            "clgi",
            // With V_INTR_MASKING the saved host IF controls physical IRQs
            // during VMRUN. GIF stays clear throughout the host state swap.
            "test dword ptr [rax + {int_ctl}], {mask}",
            "jz 2f",
            "sti",
            "2:",
            "fxsave64 [r10]",
            "fxrstor64 [r11]",
            "mov r9, rax",
            "mov rax, r8",
            "vmsave rax",
            "mov rax, r9",
            "vmload rax",
            "push r10",
            "push r11",
            "push r8",
            "push rdi",
            "mov rbx, [rdi + 0]",
            "mov rcx, [rdi + 8]",
            "mov rdx, [rdi + 16]",
            "mov rsi, [rdi + 24]",
            "mov rbp, [rdi + 40]",
            "mov r8,  [rdi + 48]",
            "mov r9,  [rdi + 56]",
            "mov r10, [rdi + 64]",
            "mov r11, [rdi + 72]",
            "mov r12, [rdi + 80]",
            "mov r13, [rdi + 88]",
            "mov r14, [rdi + 96]",
            "mov r15, [rdi + 104]",
            "mov rdi, [rdi + 32]",
            "vmrun rax",
            "cli",
            "xchg rdi, [rsp]",
            "mov [rdi + 0],   rbx",
            "mov [rdi + 8],   rcx",
            "mov [rdi + 16],  rdx",
            "mov [rdi + 24],  rsi",
            "mov [rdi + 40],  rbp",
            "mov [rdi + 48],  r8",
            "mov [rdi + 56],  r9",
            "mov [rdi + 64],  r10",
            "mov [rdi + 72],  r11",
            "mov [rdi + 80],  r12",
            "mov [rdi + 88],  r13",
            "mov [rdi + 96],  r14",
            "mov [rdi + 104], r15",
            "pop rcx",
            "mov [rdi + 32],  rcx",
            "vmsave rax",
            "pop rax",
            "vmload rax",
            "pop r11",
            "fxsave64 [r11]",
            "pop r10",
            "fxrstor64 [r10]",
            "stgi",
            "popfq",
            "pop r15",
            "pop r14",
            "pop r13",
            "pop r12",
            "pop rbp",
            "pop rbx",
            int_ctl = const VMCB_INT_CTL,
            mask = const V_INTR_MASKING,
            inout("rax") vmcb_pa => _,
            inout("r8") host_vmcb_pa => _,
            inout("rdi") regs => _,
            inout("r10") host_fx => _,
            inout("r11") guest_fx => _,
            out("rcx") _,
            out("rdx") _,
            out("rsi") _,
            out("r9") _,
            options(preserves_flags)
        );
    }
}

macro_rules! define_vmrun_xsave_fn {
    ($name:ident, $save_insn:literal) => {
        #[inline(never)]
        pub(crate) unsafe fn $name(
            vmcb_pa: u64,
            host_vmcb_pa: u64,
            regs: *mut GuestRegs,
            host_xs: *mut XsaveState,
            guest_xs: *mut XsaveState,
            host_xcr0: u64,
            guest_xcr0: u64,
        ) {
            let xcr0 = Xcr0Pair {
                host: host_xcr0,
                guest: guest_xcr0,
            };
            let xcr0_ptr = &xcr0 as *const Xcr0Pair;
            unsafe {
                asm!(
                    "push rbx",
                    "push rbp",
                    "push r12",
                    "push r13",
                    "push r14",
                    "push r15",
                    "pushfq",
                    "cli",
                    "clgi",
                    "test dword ptr [rax + {int_ctl}], {mask}",
                    "jz 2f",
                    "sti",
                    "2:",
                    "mov r9, rax",
                    "mov eax, 7",
                    "xor edx, edx",
                    concat!($save_insn, " [r10]"),
                    "mov eax, 7",
                    "xor edx, edx",
                    "xrstor64 [r11]",
                    "mov rax, [rsi + 8]",
                    "cmp rax, [rsi + 0]",
                    "je 3f",
                    "mov rdx, rax",
                    "shr rdx, 32",
                    "xor ecx, ecx",
                    "xsetbv",
                    "3:",
                    "mov rax, r8",
                    "vmsave rax",
                    "mov rax, r9",
                    "vmload rax",
                    "push rsi",
                    "push r10",
                    "push r11",
                    "push r8",
                    "push rdi",
                    "mov rbx, [rdi + 0]",
                    "mov rcx, [rdi + 8]",
                    "mov rdx, [rdi + 16]",
                    "mov rsi, [rdi + 24]",
                    "mov rbp, [rdi + 40]",
                    "mov r8,  [rdi + 48]",
                    "mov r9,  [rdi + 56]",
                    "mov r10, [rdi + 64]",
                    "mov r11, [rdi + 72]",
                    "mov r12, [rdi + 80]",
                    "mov r13, [rdi + 88]",
                    "mov r14, [rdi + 96]",
                    "mov r15, [rdi + 104]",
                    "mov rdi, [rdi + 32]",
                    "vmrun rax",
                    "cli",
                    "xchg rdi, [rsp]",
                    "mov [rdi + 0],   rbx",
                    "mov [rdi + 8],   rcx",
                    "mov [rdi + 16],  rdx",
                    "mov [rdi + 24],  rsi",
                    "mov [rdi + 40],  rbp",
                    "mov [rdi + 48],  r8",
                    "mov [rdi + 56],  r9",
                    "mov [rdi + 64],  r10",
                    "mov [rdi + 72],  r11",
                    "mov [rdi + 80],  r12",
                    "mov [rdi + 88],  r13",
                    "mov [rdi + 96],  r14",
                    "mov [rdi + 104], r15",
                    "pop rcx",
                    "mov [rdi + 32],  rcx",
                    "vmsave rax",
                    "pop rax",
                    "vmload rax",
                    "pop r11",
                    "pop r10",
                    "pop rsi",
                    "mov rax, [rsi + 0]",
                    "cmp rax, [rsi + 8]",
                    "je 4f",
                    "mov rdx, rax",
                    "shr rdx, 32",
                    "xor ecx, ecx",
                    "xsetbv",
                    "4:",
                    "mov eax, 7",
                    "xor edx, edx",
                    concat!($save_insn, " [r11]"),
                    "mov eax, 7",
                    "xor edx, edx",
                    "xrstor64 [r10]",
                    "stgi",
                    "popfq",
                    "pop r15",
                    "pop r14",
                    "pop r13",
                    "pop r12",
                    "pop rbp",
                    "pop rbx",
                    int_ctl = const VMCB_INT_CTL,
                    mask = const V_INTR_MASKING,
                    inout("rax") vmcb_pa => _,
                    inout("r8") host_vmcb_pa => _,
                    inout("rdi") regs => _,
                    inout("r10") host_xs => _,
                    inout("r11") guest_xs => _,
                    inout("rsi") xcr0_ptr => _,
                    out("rcx") _,
                    out("rdx") _,
                    out("r9") _,
                    options(preserves_flags)
                );
            }
        }
    };
}

define_vmrun_xsave_fn!(execute_vmrun_regs_xsave, "xsave64");
define_vmrun_xsave_fn!(execute_vmrun_regs_xsaveopt, "xsaveopt64");

#[inline]
pub(crate) unsafe fn run_vmrun_with_state(
    vmcb_pa: u64,
    host_vmcb_pa: u64,
    regs: *mut GuestRegs,
    host_xs: *mut XsaveState,
    guest_xs: *mut XsaveState,
    host_xsave: Option<HostXsaveCaps>,
    guest_xcr0: u64,
) {
    let run = || unsafe {
        if let Some(caps) = host_xsave {
            if (caps.host_sub1_eax & 1) != 0 {
                execute_vmrun_regs_xsaveopt(
                    vmcb_pa,
                    host_vmcb_pa,
                    regs,
                    host_xs,
                    guest_xs,
                    caps.host_xcr0,
                    guest_xcr0,
                );
            } else {
                execute_vmrun_regs_xsave(
                    vmcb_pa,
                    host_vmcb_pa,
                    regs,
                    host_xs,
                    guest_xs,
                    caps.host_xcr0,
                    guest_xcr0,
                );
            }
        } else {
            execute_vmrun_regs(vmcb_pa, host_vmcb_pa, regs, host_xs, guest_xs);
        }
    };
    unsafe { crate::guest_clock::with_rate(vmcb_pa, run) }
}

pub(crate) struct SvmProbePages {
    pub(crate) hsave_pa: u64,
    pub(crate) vmcb_pa: u64,
    pub(crate) host_vmcb_pa: u64,
    pub(crate) iopm_pa: u64,
    pub(crate) msrpm_pa: u64,
    npt_pml4_pa: u64,
    npt_pdpt_pa: u64,
    npt_pd_pas: [u64; MAX_NPT_PD_PAGES],
    guest_pa: u64,
}

// The small synchronous VMRUN probe never borrows a suspended VM's pages.
// All VMRUNs execute on the BSP. One allocation per slot avoids partial leaks.
static CONTROL: [std::sync::OnceLock<SvmProbePages>; SLOTS + 1] =
    [const { std::sync::OnceLock::new() }; SLOTS + 1];
static CONTROL_BUSY: [AtomicBool; SLOTS] = [const { AtomicBool::new(false) }; SLOTS];

pub(crate) struct ControlPagesLease {
    slot: usize,
    pub(crate) pages: &'static SvmProbePages,
}

impl ControlPagesLease {
    pub(crate) fn acquire() -> Result<Self, String> {
        for (slot, busy) in CONTROL_BUSY.iter().enumerate() {
            if busy
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                match get_or_alloc_pages(slot) {
                    Ok(pages) => return Ok(Self { slot, pages }),
                    Err(err) => {
                        busy.store(false, Ordering::Release);
                        return Err(err);
                    }
                }
            }
        }
        Err(String::from("all SVM control page slots are busy"))
    }
}

impl Drop for ControlPagesLease {
    fn drop(&mut self) {
        CONTROL_BUSY[self.slot].store(false, Ordering::Release);
    }
}

pub(crate) fn get_or_alloc_pages(slot: usize) -> Result<&'static SvmProbePages, String> {
    let cell = &CONTROL[slot];
    if cell.get().is_none() {
        let probe = slot == SLOTS;
        let size = if probe {
            4 << 20
        } else {
            (10 + MAX_NPT_PD_PAGES) * 4096
        };
        let align = if probe { 2 << 20 } else { 4096 };
        let base = mem::alloc_dma_zeroed(size, align).ok_or("alloc SVM control pages failed")?;
        let page = |i: usize| base + (i * 4096) as u64;
        let _ = cell.set(SvmProbePages {
            hsave_pa: page(0),
            vmcb_pa: page(1),
            host_vmcb_pa: page(2),
            iopm_pa: page(3),  // three pages
            msrpm_pa: page(6), // two pages
            npt_pml4_pa: page(8),
            npt_pdpt_pa: page(9),
            npt_pd_pas: core::array::from_fn(|i| page(10 + i)),
            guest_pa: if probe { base + (2 << 20) } else { 0 },
        });
    }
    Ok(cell.get().expect("SVM control pages initialized"))
}

pub fn is_supported() -> bool {
    require_svm_caps().is_ok()
}

pub(crate) fn require_svm_caps() -> Result<SvmCaps, String> {
    let caps = probe();
    if !caps.svm_supported {
        let v = core::str::from_utf8(&caps.vendor).unwrap_or("unknown");
        return Err(format_svm_unsupported_vendor_err(v));
    }
    if caps.svmdis {
        return Err(String::from("AMD SVM disabled in BIOS (VM_CR.SVMDIS=1)"));
    }
    if !caps.npt || caps.nasid < 2 {
        return Err(format_svm_missing_caps_err(caps.npt, caps.nasid));
    }
    Ok(caps)
}

unsafe fn write_linux_e820(mem: &GuestMemTable, boot_params_gpa: u64, include_ecam: bool) {
    let layout = mem.layout();
    let (high_start, high_end) = layout
        .high_gpa_range()
        .map_or((0u64, 0u64), |r| (r.start, r.end));
    let (count, entries) = crate::ring3_vmm::build_linux_e820_ring3(
        layout.low_bytes(),
        high_start,
        high_end,
        include_ecam,
    )
    .unwrap_or_else(|| {
        let mut entries = [0u8; 20 * 4];
        let mut count = 0u8;
        let mut push = |addr: u64, size: u64, ty: u32| {
            let base = (count as usize) * 20;
            entries[base..base + 8].copy_from_slice(&addr.to_le_bytes());
            entries[base + 8..base + 16].copy_from_slice(&size.to_le_bytes());
            entries[base + 16..base + 20].copy_from_slice(&ty.to_le_bytes());
            count += 1;
        };
        push(0, 0x0009_FC00, 1);
        push(
            0x0010_0000,
            layout.low_bytes().saturating_sub(0x0010_0000),
            1,
        );
        if include_ecam {
            push(
                crate::pci_passthrough::VIRTUAL_ECAM_BASE,
                crate::pci_passthrough::VIRTUAL_ECAM_SIZE,
                2,
            );
        }
        if high_end > high_start {
            push(high_start, high_end - high_start, 1);
        }
        (count, entries)
    });
    unsafe {
        let _ = mem.write_bytes(boot_params_gpa + 0x2D0, &entries[..(count as usize) * 20]);
        let _ = mem.write_u8(boot_params_gpa + 0x1E8, count);
    }
}

unsafe fn map_npt_2mib(pages: &SvmProbePages, guest_hpa: u64, size_bytes: usize) {
    unsafe {
        core::ptr::write_bytes(pages.npt_pml4_pa as *mut u8, 0, 4096);
        core::ptr::write_bytes(pages.npt_pdpt_pa as *mut u8, 0, 4096);
        wr_u64(pages.npt_pml4_pa, 0, pages.npt_pdpt_pa | 0x07);
        let max_chunks = MAX_NPT_PD_PAGES * 512;
        let chunks = size_bytes.div_ceil(2 << 20).min(max_chunks);
        let pds_needed = chunks.div_ceil(512);
        for (pd_i, &pd_pa) in pages.npt_pd_pas.iter().take(pds_needed).enumerate() {
            core::ptr::write_bytes(pd_pa as *mut u8, 0, 4096);
            wr_u64(pages.npt_pdpt_pa, pd_i * 8, pd_pa | 0x07);
        }
        for i in 0..chunks {
            let pd_pa = pages.npt_pd_pas[i / 512];
            let slot = i % 512;
            wr_u64(pd_pa, slot * 8, (guest_hpa + (i as u64) * (2 << 20)) | 0x87);
        }
    }
}

/// Runs a live bare-metal AMD `SVM` + `NPT` `VMRUN` proof:
/// maps one 2 MiB guest page via 4-level `NPT`, executes `mov eax, 19; add eax, 23; vmmcall`,
/// checks `exitcode == 0x81` (`VMEXIT_VMMCALL`) and `guest_rax == 42`, and disables `EFER.SVME`.
pub fn run_vmrun_probe() -> Result<String, String> {
    let caps = require_svm_caps()?;
    let pages = get_or_alloc_pages(SLOTS)?;

    unsafe {
        core::ptr::write_bytes(pages.hsave_pa as *mut u8, 0, 4096);
        core::ptr::write_bytes(pages.vmcb_pa as *mut u8, 0, 4096);
        map_npt_2mib(pages, pages.guest_pa, 2 << 20);

        // Tiny 16-bit real-mode guest at GPA 0x1000:
        //   mov eax, 19    (66 B8 13 00 00 00)
        //   add eax, 23    (66 05 17 00 00 00)
        //   vmmcall        (0F 01 D9)
        //   hlt            (F4)
        const GUEST_CODE: [u8; 16] = [
            0x66, 0xB8, 0x13, 0x00, 0x00, 0x00, 0x66, 0x05, 0x17, 0x00, 0x00, 0x00, 0x0F, 0x01,
            0xD9, 0xF4,
        ];
        core::ptr::copy_nonoverlapping(
            GUEST_CODE.as_ptr(),
            (pages.guest_pa + 0x1000) as *mut u8,
            GUEST_CODE.len(),
        );

        let v = pages.vmcb_pa;
        wr_u32(v, VMCB_INTERCEPT_EXCEPTIONS, 1 << 8); // #DF safety guard
        // INTR (0) | NMI (1) | HLT (24) | SHUTDOWN (31): keep physical host IRQs on the host.
        wr_u32(
            v,
            VMCB_INTERCEPT_MISC1,
            (1 << 0) | (1 << 1) | (1 << 24) | (1 << 31),
        );
        wr_u32(v, VMCB_INTERCEPT_MISC2, (1 << 0) | (1 << 1)); // INTERCEPT_VMRUN (mandatory) | VMMCALL
        wr_u32(v, VMCB_GUEST_ASID, 1);
        wr_u8(v, VMCB_TLB_CONTROL, 1); // Flush TLB for clean ASID entry
        wr_u64(v, VMCB_NP_ENABLE, 1);
        wr_u64(v, VMCB_N_CR3, pages.npt_pml4_pa);

        write_seg(v, SAVE_ES, 0, 0x0093, 0xFFFF, 0);
        write_seg(v, SAVE_CS, 0, 0x009B, 0xFFFF, 0);
        write_seg(v, SAVE_SS, 0, 0x0093, 0xFFFF, 0);
        write_seg(v, SAVE_DS, 0, 0x0093, 0xFFFF, 0);
        write_seg(v, SAVE_FS, 0x1230, 0x0093, 0xFFFF, 0x12300);
        write_seg(v, SAVE_GDTR, 0, 0, 0xFFFF, 0);
        write_seg(v, SAVE_IDTR, 0, 0, 0xFFFF, 0);
        wr_u8(v, SAVE_CPL, 0);
        wr_u64(v, SAVE_EFER, EFER_SVME); // Mandatory guest EFER.SVME=1 per AMD APM §15.5.1
        wr_u64(v, SAVE_CR4, 0);
        wr_u64(v, SAVE_CR3, 0);
        wr_u64(v, SAVE_CR0, 0x10); // ET=1, PE=0, PG=0, CD=0, NW=0
        wr_u64(v, SAVE_DR7, 0x0400);
        wr_u64(v, SAVE_DR6, 0xFFFF_0FF0);
        wr_u64(v, SAVE_RFLAGS, 0x0002);
        wr_u64(v, SAVE_RIP, 0x1000);
        wr_u64(v, SAVE_RSP, 0x8000);
        wr_u64(v, SAVE_RAX, 0);
        wr_u64(v, SAVE_G_PAT, 0x0007_0406_0007_0406);

        let mut regs = GuestRegs::default();
        let mut host_fx = XsaveState::reset_default();
        let mut guest_fx = XsaveState::reset_default();
        let orig_efer = rdmsr(MSR_EFER);
        let host_fs_before = crate::core_tls::current_fs_base();
        let tls_sentinel = crate::smp_selftest::set_bsp_tls_sentinel(0x564D_5255_4E5F_544C);
        wrmsr(MSR_EFER, orig_efer | EFER_SVME);
        wrmsr(MSR_VM_HSAVE_PA, pages.hsave_pa);
        execute_vmrun_regs(
            v,
            pages.host_vmcb_pa,
            &mut regs,
            &mut host_fx,
            &mut guest_fx,
        );
        wrmsr(MSR_VM_HSAVE_PA, 0);
        wrmsr(MSR_EFER, orig_efer);
        let host_fs_after = crate::core_tls::current_fs_base();
        let tls_after = crate::smp_selftest::read_bsp_tls_sentinel();
        if host_fs_after != host_fs_before || tls_after != tls_sentinel {
            return Err(format_svm_tls_corrupt_err(
                host_fs_before,
                host_fs_after,
                tls_sentinel,
                tls_after,
            ));
        }
    }

    let exit_code = unsafe { rd_u64(pages.vmcb_pa, VMCB_EXITCODE) };
    let exit_info1 = unsafe { rd_u64(pages.vmcb_pa, VMCB_EXITINFO1) };
    let exit_info2 = unsafe { rd_u64(pages.vmcb_pa, VMCB_EXITINFO2) };
    let guest_rax = unsafe { rd_u64(pages.vmcb_pa, SAVE_RAX) };
    let guest_rip = unsafe { rd_u64(pages.vmcb_pa, SAVE_RIP) };
    let next_rip = unsafe { rd_u64(pages.vmcb_pa, VMCB_NEXT_RIP) };

    PROBE_RUNS.fetch_add(1, Ordering::Relaxed);
    LAST_EXIT_CODE.store(exit_code, Ordering::Relaxed);
    LAST_GUEST_RAX.store(guest_rax, Ordering::Relaxed);

    let ok = exit_code == VMEXIT_VMMCALL && guest_rax == 42;
    let mut out = String::with_capacity(224);
    write_svm_probe_json_into(
        &mut out,
        &SvmProbeJsonView {
            ok,
            rev: caps.rev,
            nasid: caps.nasid,
            exit_code,
            exit_info1,
            exit_info2,
            guest_rax,
            guest_rip,
            next_rip,
        },
    );
    Ok(out)
}

#[derive(Default)]
pub(crate) struct Uart16550 {
    ier: u8,
    lcr: u8,
    mcr: u8,
    scr: u8,
    port61_toggle: u8,
    rtc: VirtualRtc,
    builder_job_id: u64,
}

impl Uart16550 {
    pub(crate) fn for_window(window: Option<Window>) -> Self {
        let builder_job_id = match window {
            Some(Window::Application(binding, _, _)) => {
                crate::app_installer::builder_job_for_session(binding.instance)
            }
            _ => 0,
        };
        Self {
            builder_job_id,
            ..Self::default()
        }
    }

    pub(crate) fn read_port(&mut self, port: u16) -> u64 {
        let dlab = (self.lcr & 0x80) != 0;
        match port {
            0x3F8 => 0,
            0x3F9 => {
                if dlab {
                    0
                } else {
                    self.ier as u64
                }
            }
            0x3FA => 0x01, // no pending interrupt
            0x3FB => self.lcr as u64,
            0x3FC => self.mcr as u64,
            0x3FD => 0x60, // THRE | TEMT
            0x3FE => 0xB0, // DCD | DSR | CTS
            0x3FF => self.scr as u64,
            0x060 | 0x064 => 0xFF, // No legacy i8042 PS/2 controller present
            0x061 => {
                // Toggle both PIT refresh detect (bit 4) and channel 2 output (bit 5) for legacy TSC calibration loops.
                self.port61_toggle ^= 0x30;
                self.port61_toggle as u64
            }
            // Linux takes its first time from here.
            0x071 => u64::from(self.rtc.answer(crate::local_time::unix_now())),
            0xCFC..=0xCFF => 0xFFFF_FFFF,
            _ => 0,
        }
    }

    pub(crate) fn write_port(&mut self, port: u16, val: u8, out: &mut Vec<u8>) {
        let _ = self.write_port_tx(port, val, out);
    }

    pub(crate) fn write_port_tx(&mut self, port: u16, val: u8, out: &mut Vec<u8>) -> Option<u8> {
        let dlab = (self.lcr & 0x80) != 0;
        match port {
            0x3F8 if !dlab => {
                if out.len() >= MAX_SERIAL_BYTES {
                    out.drain(..4096);
                }
                out.push(val);
                if val == b'\n' {
                    crate::card_test::note_line(out);
                }
                if self.builder_job_id != 0 && val == b'\n' {
                    let end = out.len().saturating_sub(1);
                    let start = out[..end]
                        .iter()
                        .rposition(|&b| b == b'\n')
                        .map_or(0, |idx| idx + 1);
                    crate::app_installer::observe_builder_serial_line(
                        self.builder_job_id,
                        &out[start..end],
                    );
                }
                Some(val)
            }
            0x3F9 if !dlab => {
                self.ier = val;
                None
            }
            0x3FB => {
                self.lcr = val;
                None
            }
            0x3FC => {
                self.mcr = val;
                None
            }
            0x3FF => {
                self.scr = val;
                None
            }
            0x070 => {
                self.rtc.write_index(val);
                None
            }
            0x071 => {
                self.rtc.write_data(val);
                None
            }
            _ => None,
        }
    }

    pub(crate) fn snapshot_state(&self) -> (u8, u8, u8, u8) {
        (self.ier, self.lcr, self.mcr, self.scr)
    }

    pub(crate) fn restore_state(&mut self, ier: u8, lcr: u8, mcr: u8, scr: u8) {
        self.ier = ier;
        self.lcr = lcr;
        self.mcr = mcr;
        self.scr = scr;
    }
}

enum PciPassthroughMode<'a> {
    BareMetal(&'a [crate::iommu::PciFuncInfo]),
    BareMetalWithReset(&'a [crate::iommu::PciFuncInfo]),
    Synthetic(Vec<cranos_runtime::pci_passthrough::PassthroughFuncSpec>),
}

type LocalVenusPump<'a> = dyn FnMut(&mut cranos_runtime::venus_bridge::VenusBridge) + Send + 'a;
type LocalVenusConfig<'a> = (
    cranos_runtime::gpu_service::ClientGrant,
    cranos_runtime::gpu_service::ShmWindow,
    &'a mut cranos_runtime::venus_bridge::VenusBridge,
    &'a mut LocalVenusPump<'a>,
);

struct GuestLaunch<'a> {
    mem_mib: usize,
    load_gpa: u64,
    entry_gpa: u64,
    initial_rdi: u64,
    initial_rsi: u64,
    initial_rsp: u64,
    linux_gdt: bool,
    image: &'a [u8],
    input_events: &'a [u64],
    blk_ro: crate::svm_mmio::BlkBacking<'a>,
    blk_rw: crate::svm_mmio::BlkBacking<'a>,
    console_rx: &'a [u8],
    max_exits: u32,
    deadline_ns: Option<u64>,
    gpu_iommu: Option<&'a crate::iommu::IommuInfo>,
    pci_passthrough: Option<PciPassthroughMode<'a>>,
    gpu_service_ctrl: bool,
    direct_gpu: bool,
    dedicated_ap: Option<(u32, crate::svm_mmio::GuestDiskFile)>,
    smp_vcpus: Option<(
        crate::svm_smp::SmpVcpuReservation,
        Option<crate::svm_mmio::GuestDiskFile>,
    )>,
    venus_lease: Option<crate::gpu_bridge::VenusClientLease>,
    local_venus: Option<LocalVenusConfig<'a>>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum YieldReason {
    None,
    Idle,
    RpcHandoff,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum StepOutcome {
    Continue,
    Yield,
    Exit,
}

struct DedicatedApGuard;

impl Drop for DedicatedApGuard {
    fn drop(&mut self) {
        AP_GPU_STOP.store(true, Ordering::Release);
        AP_GPU_BLK_CHANNEL.abort();
        crate::smp::wake_dedicated_ap();
        let mut spins = 0u32;
        while !crate::smp::is_dedicated_ap_done() {
            spins = spins.wrapping_add(1);
            if (spins & 0x3FFF) == 0 {
                crate::smp::wake_dedicated_ap();
            }
            core::hint::spin_loop();
        }
        crate::smp::release_dedicated_ap();
        crate::gpu_bridge::set_service_dedicated_ap(false);
    }
}

struct VmExecState<'a> {
    display_inner_guard: Option<DisplayBar1InnerGuard>,
    pci_rt: Option<crate::pci_passthrough::GpuPassthroughRuntime>,
    dynamic_npt: Option<crate::npt::NptTable>,
    mmio_bus: crate::svm_mmio::MmioBus<'a>,
    local_venus_pump: Option<&'a mut LocalVenusPump<'a>>,
    pages: &'static SvmProbePages,
    mem: Arc<GuestMemTable>,
    sparse_vm_id: Option<SparseVmId>,
    window: Option<Window>,
    surface: Option<cranos_runtime::surface::Binding>,
    gpu_service_ctrl: bool,
    direct_gpu: bool,
    venus_grant: Option<crate::gpu_bridge::VenusGuestInfo>,
    cooperative: bool,
    timed: bool,
    input_events: &'a [u64],
    regs: GuestRegs,
    host_fx: XsaveState,
    guest_fx: XsaveState,
    host_xsave: Option<HostXsaveCaps>,
    guest_xcr0: u64,
    serial_out: Vec<u8>,
    uart: Uart16550,
    apic_base: u64,
    pit: cranos_runtime::pit::Timer,
    halted: bool,
    last_tick: u64,
    pic_icw_step: u8,
    pic_has_icw4: bool,
    pic_vec_base: u8,
    pic_imr: u8,
    next_device_irq: usize,
    slice_cycles: u64,
    tick_cycles: u64,
    slice_start: u64,
    yield_reason: YieldReason,
    budget: Budget,
    policy_epoch: u64,
    vmcb_clean_supported: bool,
    vmcb_clean: u32,
    halt_poll: cranos_runtime::vlapic::HaltPollState,
    service_exits: [u64; SERVICE_EXIT_STAT_COUNT],
    service_exit_batch: u32,
    total_exits: u32,
    io_exits: u32,
    msr_exits: u32,
    cpuid_exits: u32,
    pause_exits: u32,
    intr_exits: u32,
    mmio_exits: u32,
    shutdown: Option<u64>,
    exhausted: Option<Exhausted>,
    window_presents: u32,
    last_nvenc_frames: u64,
    window_rejected: u32,
    window_w: u32,
    window_h: u32,
    window_rgba: Vec<u8>,
    window_staging: Vec<u8>,
    event_cursor: usize,
    exit_code: u64,
    exit_info1: u64,
    exit_info2: u64,
    snapshot_capture_name: Option<String>,
    snapshot_app_cfg: Option<crate::svm_smp::SmpSnapshotCaptureCfg>,
    captured_snapshot_us: u64,
}

impl VmExecState<'_> {
    fn ensure_gpa_writable(&mut self, gpa: u64, len: usize) {
        if let Some(npt) = self.dynamic_npt.as_mut() {
            let sparse_vm_id = self.sparse_vm_id;
            let v = self.pages.vmcb_pa;
            let vmcb_clean = &mut self.vmcb_clean;
            let _ = npt.ensure_ram_range_writable_with(
                gpa,
                len,
                || sparse_vm_id.and_then(mem::alloc_sparse_guest_frame),
                || {
                    unsafe { wr_u8(v, VMCB_TLB_CONTROL, 1) };
                    *vmcb_clean &= !VMCB_CLEAN_NP;
                },
            );
        }
    }

    fn ensure_user_writable(&mut self, cr3: u64, gva: u64, len: usize) {
        if self.dynamic_npt.is_none() || len == 0 {
            return;
        }
        let mut off = 0usize;
        while off < len {
            let cur = gva.wrapping_add(off as u64);
            let page_rem = 4096 - ((cur & 4095) as usize);
            let chunk = (len - off).min(page_rem);
            if let Some(gpa) = unsafe { crate::svm_mmio::user_write_gpa(&self.mem, cr3, cur) } {
                self.ensure_gpa_writable(gpa, chunk);
            }
            off += chunk;
        }
    }
    #[inline]
    fn record_service_exit(&mut self, dedicated_ap: bool, kind: ServiceExitStat) {
        if !dedicated_ap {
            return;
        }
        self.service_exits[kind as usize] += 1;
        self.service_exit_batch += 1;
        if self.service_exit_batch >= 64 {
            self.flush_service_exits();
        }
    }

    #[inline]
    fn flush_service_exits(&mut self) {
        SERVICE_EXIT_STATS.flush_from(&mut self.service_exits);
        self.service_exit_batch = 0;
    }

    unsafe fn inject_pic_irq(&mut self, irq: u8) -> bool {
        let vmcb = self.pages.vmcb_pa;
        let can_deliver = self.pic_icw_step == 0
            && self.pic_vec_base >= 0x20
            && (self.pic_imr & (1u8 << irq)) == 0
            && unsafe { rd_u64(vmcb, SAVE_RFLAGS) & (1 << 9) != 0 }
            && unsafe { rd_u64(vmcb, VMCB_EVENTINJ) & (1 << 31) == 0 };
        if can_deliver {
            unsafe {
                wr_u64(
                    vmcb,
                    VMCB_EVENTINJ,
                    (1u64 << 31) | (self.pic_vec_base.wrapping_add(irq) as u64),
                );
            }
            if irq == 0 {
                self.last_tick = unsafe { core::arch::x86_64::_rdtsc() };
            }
        }
        can_deliver
    }

    unsafe fn inject_gpu_msi(&mut self) -> bool {
        let Some(pci) = self.pci_rt.as_mut() else {
            return false;
        };
        let vmcb = self.pages.vmcb_pa;
        if unsafe {
            (rd_u64(vmcb, VMCB_INT_SHADOW) & 1) != 0
                || (rd_u64(vmcb, SAVE_RFLAGS) & (1 << 9)) == 0
                || (rd_u64(vmcb, VMCB_EVENTINJ) & (1 << 31)) != 0
        } {
            return false;
        }
        if let Some(vec) = pci.peek_pending_guest_vector() {
            unsafe { wr_u64(vmcb, VMCB_EVENTINJ, (1u64 << 31) | (vec as u64)) };
            pci.ack_delivered_guest_vector(vec);
            true
        } else {
            false
        }
    }

    unsafe fn deliver_due_pit(&mut self) -> bool {
        let vmcb = self.pages.vmcb_pa;
        if unsafe {
            (rd_u64(vmcb, VMCB_INT_SHADOW) & 1) != 0
                || (rd_u64(vmcb, VMCB_EVENTINJ) & (1 << 31)) != 0
        } {
            return false;
        }
        let now = unsafe { core::arch::x86_64::_rdtsc() };
        let icw = self.pic_icw_step;
        let base = self.pic_vec_base;
        let imr = self.pic_imr;
        let last_tick = &mut self.last_tick;
        self.pit.deliver_if_due(now, || {
            let can_deliver = icw == 0
                && base >= 0x20
                && (imr & 1) == 0
                && unsafe { rd_u64(vmcb, SAVE_RFLAGS) & (1 << 9) != 0 }
                && unsafe { rd_u64(vmcb, VMCB_EVENTINJ) & (1 << 31) == 0 };
            if can_deliver {
                unsafe { wr_u64(vmcb, VMCB_EVENTINJ, (1u64 << 31) | (base as u64)) };
                *last_tick = unsafe { core::arch::x86_64::_rdtsc() };
            }
            can_deliver
        })
    }

    unsafe fn run_one_exit(
        &mut self,
        dedicated_ap: bool,
        ap_stop: Option<&AtomicBool>,
    ) -> StepOutcome {
        let v = self.pages.vmcb_pa;
        let sparse_vm_id = self.sparse_vm_id;
        if self.gpu_service_ctrl
            && (crate::gpu_bridge::is_service_stopping()
                || ap_stop.is_some_and(|s| s.load(Ordering::Acquire)))
        {
            return StepOutcome::Exit;
        }
        let now = unsafe { core::arch::x86_64::_rdtsc() };
        let elapsed = now.wrapping_sub(self.slice_start);
        if !self.budget.can_enter(elapsed) {
            self.exhausted = self.budget.exhausted(elapsed);
            return StepOutcome::Exit;
        }
        if dedicated_ap {
            if elapsed >= self.slice_cycles {
                if self.gpu_service_ctrl
                    && crate::gpu_bridge::is_service_ready()
                    && !crate::gpu_bridge::is_service_stopping()
                {
                    self.budget.renew_service(elapsed);
                } else {
                    self.budget.suspend(elapsed, false, false);
                }
                crate::power::sync_current_core_policy(&mut self.policy_epoch);
                self.slice_start = now;
            }
        } else if self.cooperative
            && (self.yield_reason != YieldReason::None || elapsed >= self.slice_cycles)
        {
            return StepOutcome::Yield;
        }

        if self.mmio_bus.has_gpu_ctrl() {
            let dyn_npt = &mut self.dynamic_npt;
            let mut ensure_ram = |gpa: u64, len: usize| {
                if let Some(npt) = dyn_npt.as_mut() {
                    let _ = npt.ensure_ram_range_mapped_with(gpa, len, || {
                        sparse_vm_id.and_then(mem::alloc_sparse_guest_frame)
                    });
                }
            };
            let _ = unsafe {
                self.mmio_bus
                    .pump_gpu_ctrl_with_ram(&self.mem, &mut ensure_ram)
            };
        }
        let venus_progressed = if let Some(npt) = self.dynamic_npt.as_mut()
            && self.mmio_bus.venus_grant().is_some()
        {
            let vmcb_clean = &mut self.vmcb_clean;
            unsafe {
                self.mmio_bus.pump_venus_completions(
                    npt,
                    || {
                        wr_u8(v, VMCB_TLB_CONTROL, 1);
                        *vmcb_clean &= !VMCB_CLEAN_NP;
                    },
                    || sparse_vm_id.and_then(mem::alloc_sparse_guest_frame),
                    &self.mem,
                )
            }
        } else {
            false
        };
        // Real 8259A PIC priority 0: an expired PIT deadline fires once per period
        // ahead of device IRQs and GPU MSIs; pending device IRQs stay latched for the next exit.
        let _ = unsafe { self.deliver_due_pit() };
        if self.mmio_bus.has_gpu_ctrl()
            && self.mmio_bus.gpu_ctrl_irq_pending()
            && unsafe { (rd_u64(v, VMCB_INT_SHADOW) & 1) == 0 }
        {
            let _ = unsafe { self.inject_pic_irq(3) };
        }
        if (venus_progressed || self.mmio_bus.render_irq_pending())
            && unsafe { (rd_u64(v, VMCB_INT_SHADOW) & 1) == 0 }
        {
            let _ = unsafe { self.inject_pic_irq(7) };
        }
        let _ = unsafe { self.inject_gpu_msi() };
        // The device pumps above may have supplied the wakeup. A masked
        // or shadowed IRQ must remain due until the guest can accept it.
        if self.pit.configured()
            && unsafe { rd_u64(v, VMCB_EVENTINJ) & (1 << 31) == 0 }
            && unsafe { rd_u64(v, VMCB_INT_SHADOW) & 1 == 0 }
            && self.halted
            && let Some(irq) =
                pending_device_irq(&self.mmio_bus, self.pic_imr, &mut self.next_device_irq)
        {
            let _ = unsafe { self.inject_pic_irq(irq) };
        }
        if self.halted {
            if unsafe { rd_u64(v, VMCB_EVENTINJ) & (1 << 31) == 0 } {
                if dedicated_ap {
                    if ap_stop.is_some_and(|s| s.load(Ordering::Acquire))
                        || crate::gpu_bridge::is_service_stopping()
                    {
                        return StepOutcome::Exit;
                    }
                    let check_wake = |ts: u64| -> bool {
                        ap_stop.is_some_and(|s| s.load(Ordering::Relaxed))
                            || crate::gpu_bridge::is_service_stopping()
                            || crate::gpu_bridge::has_service_tx()
                            || crate::idt::has_gpu_msi_pending()
                            || self.pit.due(ts)
                    };
                    let check_now = unsafe { core::arch::x86_64::_rdtsc() };
                    if check_wake(check_now) {
                        return StepOutcome::Continue;
                    }
                    let poll_budget = self.halt_poll.poll_cycles();
                    if poll_budget > 0 {
                        crate::gpu_bridge::set_service_polling(true);
                        let mut hit = false;
                        loop {
                            let poll_now = unsafe { core::arch::x86_64::_rdtsc() };
                            if check_wake(poll_now) {
                                hit = true;
                                break;
                            }
                            if poll_now.wrapping_sub(check_now) >= poll_budget {
                                break;
                            }
                            // Open an interrupt window during halt-poll so physical RTX MSIs
                            // (0x50..0x5F) latch into `has_gpu_msi_pending()` immediately.
                            unsafe { asm!("sti; pause; cli", options(nomem, nostack)) };
                        }
                        // Dekker SeqCst barrier paired with `notify_service_tx_ready`'s
                        // `SERVICE_POLLING.load(SeqCst)` and `SERVICE_TX_HINT.store(..., SeqCst)`.
                        crate::gpu_bridge::set_service_polling(false);
                        if hit || check_wake(unsafe { core::arch::x86_64::_rdtsc() }) {
                            self.halt_poll.record_hit();
                            self.record_service_exit(true, ServiceExitStat::HaltPollHit);
                            return StepOutcome::Continue;
                        }
                        self.halt_poll.record_miss();
                    }
                    self.flush_service_exits();
                    let block_start = unsafe { core::arch::x86_64::_rdtsc() };
                    // Race-free idle wait: STI interrupt shadow guarantees any IPI (0x42),
                    // physical GPU MSI (0x50..0x5F), or 1 kHz AP timer latched in IRR wakes HLT.
                    unsafe { asm!("sti; hlt; cli", options(nomem, nostack)) };
                    let block_cycles =
                        unsafe { core::arch::x86_64::_rdtsc() }.wrapping_sub(block_start);
                    self.halt_poll.record_block(block_cycles);
                    return StepOutcome::Continue;
                }
                if !self.cooperative {
                    // This loop waits for the guest alone. Interrupts of a card arrive only in this window.
                    unsafe { asm!("sti; pause; cli", options(nomem, nostack)) };
                }
                self.yield_reason = YieldReason::Idle;
                return StepOutcome::Continue;
            }
            self.halted = false;
        }

        unsafe {
            // Only enable VMCB clean bits on a dedicated AP (1 pinned VMCB per physical CPU);
            // cooperative BSP VMs multiplex multiple VMCBs on one core and must keep clean=0.
            wr_u32(
                v,
                VMCB_CLEAN,
                if dedicated_ap && self.vmcb_clean_supported {
                    self.vmcb_clean
                } else {
                    0
                },
            );
            run_vmrun_with_state(
                v,
                self.pages.host_vmcb_pa,
                &mut self.regs,
                &mut self.host_fx,
                &mut self.guest_fx,
                self.host_xsave,
                self.guest_xcr0,
            );
            wr_u8(v, VMCB_TLB_CONTROL, 0);
            if dedicated_ap {
                self.vmcb_clean = VMCB_CLEAN_ALL;
            }
        }
        self.budget.exited();
        self.total_exits = self.total_exits.saturating_add(1);
        self.exit_code = unsafe { rd_u64(v, VMCB_EXITCODE) };
        self.exit_info1 = unsafe { rd_u64(v, VMCB_EXITINFO1) };
        self.exit_info2 = unsafe { rd_u64(v, VMCB_EXITINFO2) };
        let exit_int_info = unsafe { rd_u64(v, VMCB_EXITINTINFO) };
        if (exit_int_info & (1 << 31)) != 0 {
            // AMD APM §15.20: Re-inject interrupted event delivery (e.g. CoW VMEXIT_NPF on stack push).
            unsafe { wr_u64(v, VMCB_EVENTINJ, exit_int_info) };
        }

        match self.exit_code {
            VMEXIT_INTR | VMEXIT_NMI => {
                self.intr_exits = self.intr_exits.saturating_add(1);
                self.record_service_exit(dedicated_ap, ServiceExitStat::Intr);
                // Open a brief interrupt window on the host so physical LAPIC timer / IPI /
                // GPU MSI vectors are serviced and EOI'd instead of latching inside the guest.
                let host_if: u64;
                unsafe {
                    asm!("pushfq; pop {}", out(reg) host_if, options(nomem));
                    if (host_if & 0x200) == 0 {
                        asm!("sti; nop; nop; cli", options(nomem, nostack));
                    } else {
                        asm!("nop; nop", options(nomem, nostack));
                    }
                }
                // Deliver due PIT IRQ 0 first (8259A priority 0), then GPU MSI or device PIC IRQs.
                if !unsafe { self.deliver_due_pit() }
                    && !unsafe { self.inject_gpu_msi() }
                    && unsafe { (rd_u64(v, VMCB_INT_SHADOW) & 1) == 0 }
                    && let Some(irq) =
                        pending_device_irq(&self.mmio_bus, self.pic_imr, &mut self.next_device_irq)
                            .or_else(|| (!self.pit.configured()).then_some(0))
                {
                    let _ = unsafe { self.inject_pic_irq(irq) };
                }
            }
            VMEXIT_IOIO => {
                self.io_exits = self.io_exits.saturating_add(1);
                self.record_service_exit(dedicated_ap, ServiceExitStat::Io);
                let is_in = (self.exit_info1 & 1) != 0;
                let is_str = (self.exit_info1 & (1 << 2)) != 0;
                let port = ((self.exit_info1 >> 16) & 0xFFFF) as u16;
                if is_str {
                    if !is_in && port == 0x3F8 {
                        let is_rep = (self.exit_info1 & (1 << 3)) != 0;
                        let count = if is_rep { self.regs.rcx } else { 1 }.min(4096);
                        let mut pushed = SerialChunkBuf::new();
                        for _ in 0..count {
                            if let Some(b) = unsafe { self.mem.read_u8(self.regs.rsi) }
                                && let Some(tx) =
                                    self.uart.write_port_tx(port, b, &mut self.serial_out)
                                && self.gpu_service_ctrl
                            {
                                let _ = pushed.push(tx);
                                if pushed.is_full() {
                                    crate::gpu_bridge::push_service_serial(pushed.as_slice());
                                    pushed.clear();
                                }
                            }
                            self.regs.rsi = self.regs.rsi.wrapping_add(1);
                        }
                        if !pushed.is_empty() {
                            crate::gpu_bridge::push_service_serial(pushed.as_slice());
                        }
                        if is_rep {
                            self.regs.rcx = self.regs.rcx.saturating_sub(count);
                        }
                    }
                } else {
                    let rax = unsafe { rd_u64(v, SAVE_RAX) };
                    let access_width = if (self.exit_info1 & (1 << 6)) != 0 {
                        cranos_runtime::pci_passthrough::AccessWidth::Dword
                    } else if (self.exit_info1 & (1 << 5)) != 0 {
                        cranos_runtime::pci_passthrough::AccessWidth::Word
                    } else {
                        cranos_runtime::pci_passthrough::AccessWidth::Byte
                    };
                    if is_in {
                        let val = if let Some(pci_val) = self
                            .pci_rt
                            .as_ref()
                            .and_then(|pci| pci.io_read(port, access_width))
                        {
                            pci_val as u64
                        } else if self.timed && port == 0x40 {
                            self.pit.read(unsafe { core::arch::x86_64::_rdtsc() }) as u64
                        } else if port == 0x21 {
                            self.pic_imr as u64
                        } else if port == 0x20 {
                            0
                        } else {
                            self.uart.read_port(port)
                        };
                        let mask = access_width.mask() as u64;
                        unsafe { wr_u64(v, SAVE_RAX, (rax & !mask) | (val & mask)) };
                    } else {
                        let byte = (rax & 0xFF) as u8;
                        if (port == 0x064 && byte == 0xFE) || (port == 0x0CF9 && (byte & 0x04) != 0)
                        {
                            unsafe { wr_u64(v, SAVE_RIP, self.exit_info2) };
                            return StepOutcome::Exit;
                        }
                        let pci_handled = if let (Some(pci), Some(npt)) =
                            (self.pci_rt.as_mut(), self.dynamic_npt.as_mut())
                        {
                            let vmcb_clean = &mut self.vmcb_clean;
                            let prev_syncs = pci.npt_sync_count();
                            match pci.io_write(port, access_width, rax as u32, npt, || unsafe {
                                wr_u8(v, VMCB_TLB_CONTROL, 1);
                                *vmcb_clean &= !VMCB_CLEAN_NP;
                            }) {
                                Ok(handled) => {
                                    if self.gpu_service_ctrl && pci.npt_sync_count() != prev_syncs {
                                        crate::gpu_bridge::update_service_bar1(
                                            pci.primary_bar1_mapping(),
                                        );
                                    } else if self.direct_gpu && pci.npt_sync_count() != prev_syncs
                                    {
                                        crate::gpu_bridge::update_direct_gpu_bar1(
                                            pci.primary_bar1_mapping(),
                                            !dedicated_ap,
                                        );
                                    }
                                    handled
                                }
                                Err(_) => return StepOutcome::Exit,
                            }
                        } else {
                            false
                        };
                        if pci_handled {
                            // Handled by PCI Type-1 passthrough bus.
                        } else if self.timed && port == 0x43 {
                            self.pit
                                .control(byte, unsafe { core::arch::x86_64::_rdtsc() });
                        } else if self.timed && port == 0x40 {
                            self.pit
                                .write(byte, unsafe { core::arch::x86_64::_rdtsc() });
                        } else if port == 0x20 && (byte & 0x10) != 0 {
                            self.pic_icw_step = 1;
                            self.pic_has_icw4 = (byte & 1) != 0;
                        } else if port == 0x21 {
                            match self.pic_icw_step {
                                1 => {
                                    self.pic_vec_base = byte & 0xF8;
                                    self.pic_icw_step = 2;
                                }
                                2 => self.pic_icw_step = if self.pic_has_icw4 { 3 } else { 0 },
                                3 => self.pic_icw_step = 0,
                                _ => self.pic_imr = byte,
                            }
                        } else {
                            if let Some(tx) =
                                self.uart.write_port_tx(port, byte, &mut self.serial_out)
                                && self.gpu_service_ctrl
                            {
                                crate::gpu_bridge::push_service_serial(&[tx]);
                            }
                        }
                    }
                }
                unsafe { wr_u64(v, SAVE_RIP, self.exit_info2) };
            }
            VMEXIT_CPUID => {
                self.cpuid_exits = self.cpuid_exits.saturating_add(1);
                self.record_service_exit(dedicated_ap, ServiceExitStat::Cpuid);
                let leaf = unsafe { rd_u64(v, SAVE_RAX) } as u32;
                let sub = self.regs.rcx as u32;
                let (mut a, mut b, mut c, mut d) = match leaf {
                    0x4000_0000 => (0x4000_0000, 0x6E61_7243, 0x694D_534F, 0x566F_7263),
                    0xD => cranos_runtime::svm_xstate::cpuid_xsave_leaf(
                        sub,
                        self.guest_xcr0,
                        self.host_xsave.map_or(0, |x| x.host_sub1_eax),
                        self.host_xsave.is_some(),
                    ),
                    0x8000_001F => (0, 0, 0, 0), // Hide AMD SME/SEV encryption bits from micro-VM
                    _ => ring0::cpuid_read(leaf, sub),
                };
                if leaf == 0 {
                    a = a.min(if self.host_xsave.is_some() { 0xD } else { 0x9 });
                } else if leaf == 1 {
                    let cr4 = unsafe { rd_u64(v, SAVE_CR4) };
                    c = cranos_runtime::svm_xstate::filter_cpuid_leaf1_ecx(
                        c,
                        cr4,
                        self.host_xsave.is_some(),
                        false,
                    );
                } else if leaf == 7 && sub == 0 {
                    b = cranos_runtime::svm_xstate::filter_cpuid_leaf7_ebx(
                        b,
                        self.host_xsave.is_some(),
                        false,
                    );
                    c &= !((1 << 1) | (1 << 6) | (1 << 11) | (1 << 12) | (1 << 14) | (1 << 16));
                    d = cranos_runtime::svm_xstate::filter_cpuid_leaf7_edx(d);
                } else if leaf == 0x8000_0001 {
                    c &= !(1 << 2); // Hide nested SVM
                } else if leaf == 0x8000_0008 {
                    b = cranos_runtime::svm_xstate::filter_cpuid_ext8_ebx(b);
                }
                unsafe { wr_u64(v, SAVE_RAX, a as u64) };
                self.regs.rbx = b as u64;
                self.regs.rcx = c as u64;
                self.regs.rdx = d as u64;
                let nrip = unsafe { rd_u64(v, VMCB_NEXT_RIP) };
                let next_rip = if nrip != 0 {
                    nrip
                } else {
                    unsafe { rd_u64(v, SAVE_RIP) + 2 }
                };
                unsafe { wr_u64(v, SAVE_RIP, next_rip) };
            }
            VMEXIT_XSETBV => unsafe {
                handle_guest_xsetbv(v, &self.regs, self.host_xsave, &mut self.guest_xcr0);
            },
            VMEXIT_MSR => {
                self.msr_exits = self.msr_exits.saturating_add(1);
                self.record_service_exit(dedicated_ap, ServiceExitStat::Msr);
                let msr = self.regs.rcx as u32;
                let is_write = (self.exit_info1 & 1) != 0;
                if is_write {
                    let val =
                        (unsafe { rd_u64(v, SAVE_RAX) } & 0xFFFF_FFFF) | (self.regs.rdx << 32);
                    unsafe {
                        match msr {
                            MSR_EFER => {
                                wr_u64(v, SAVE_EFER, val | EFER_SVME);
                                self.vmcb_clean &= !VMCB_CLEAN_CRX;
                            }
                            0x0000_001B => self.apic_base = val,
                            0x0000_0277 => {
                                wr_u64(v, SAVE_G_PAT, val);
                                self.vmcb_clean &= !VMCB_CLEAN_NP;
                            }
                            0xC000_0081 => wr_u64(v, SAVE_STAR, val),
                            0xC000_0082 => wr_u64(v, SAVE_LSTAR, val),
                            0xC000_0083 => wr_u64(v, SAVE_CSTAR, val),
                            0xC000_0084 => wr_u64(v, SAVE_SFMASK, val),
                            0xC000_0100 => wr_u64(v, SAVE_FS_BASE, val),
                            0xC000_0101 => wr_u64(v, SAVE_GS_BASE, val),
                            0xC000_0102 => wr_u64(v, SAVE_KERNEL_GS_BASE, val),
                            _ => {}
                        }
                    }
                } else {
                    let val = unsafe {
                        match msr {
                            MSR_EFER => rd_u64(v, SAVE_EFER) & !EFER_SVME,
                            0x0000_001B => self.apic_base,
                            0x0000_0277 => rd_u64(v, SAVE_G_PAT),
                            0xC000_0081 => rd_u64(v, SAVE_STAR),
                            0xC000_0082 => rd_u64(v, SAVE_LSTAR),
                            0xC000_0083 => rd_u64(v, SAVE_CSTAR),
                            0xC000_0084 => rd_u64(v, SAVE_SFMASK),
                            0xC000_0100 => rd_u64(v, SAVE_FS_BASE),
                            0xC000_0101 => rd_u64(v, SAVE_GS_BASE),
                            0xC000_0102 => rd_u64(v, SAVE_KERNEL_GS_BASE),
                            crate::pci_passthrough::MSR_FAM10H_MMIO_CONF_BASE
                                if self.pci_rt.is_some() =>
                            {
                                crate::pci_passthrough::VIRTUAL_ECAM_MSR_VALUE
                            }
                            _ => 0,
                        }
                    };
                    unsafe { wr_u64(v, SAVE_RAX, val & 0xFFFF_FFFF) };
                    self.regs.rdx = val >> 32;
                }
                let nrip = unsafe { rd_u64(v, VMCB_NEXT_RIP) };
                let next_rip = if nrip != 0 {
                    nrip
                } else {
                    unsafe { rd_u64(v, SAVE_RIP) + 2 }
                };
                unsafe { wr_u64(v, SAVE_RIP, next_rip) };
            }
            VMEXIT_PAUSE => {
                self.pause_exits = self.pause_exits.saturating_add(1);
                let nrip = unsafe { rd_u64(v, VMCB_NEXT_RIP) };
                let next_rip = if nrip != 0 {
                    nrip
                } else {
                    unsafe { rd_u64(v, SAVE_RIP) + 2 }
                };
                unsafe { wr_u64(v, SAVE_RIP, next_rip) };
            }
            VMEXIT_VMMCALL => {
                let hc = unsafe { rd_u64(v, SAVE_RAX) };
                let nrip = unsafe { rd_u64(v, VMCB_NEXT_RIP) };
                let next_pc = if nrip != 0 {
                    nrip
                } else {
                    unsafe { rd_u64(v, SAVE_RIP) + 3 }
                };
                match hc {
                    HC_CLOCK => unsafe {
                        wr_u64(v, SAVE_RAX, crate::local_time::guest_answer(self.regs.rcx));
                        wr_u64(v, SAVE_RIP, next_pc);
                    },
                    HC_NET_SEND | HC_NET_RECV | HC_AUDIO_SEND | HC_AUDIO_RECV => {
                        let result = (|| -> Option<u64> {
                            let Window::Application(id, ..) = self.window? else {
                                return None;
                            };
                            let len = self.regs.rcx as usize;
                            if !(1..=cranos_runtime::guest_net::MTU).contains(&len) {
                                return None;
                            }
                            let cr3 = unsafe { rd_u64(v, SAVE_CR3) };
                            let gpa = unsafe {
                                crate::svm_mmio::packet_page(&self.mem, cr3, self.regs.rbx)
                            }?;
                            if hc == HC_NET_RECV || hc == HC_AUDIO_RECV {
                                self.ensure_gpa_writable(gpa, len);
                            }
                            let (host, avail) = self.mem.translate_chunk(gpa, len)?;
                            if avail < len {
                                return None;
                            }
                            if hc == HC_AUDIO_SEND {
                                return unsafe { crate::hda::stream::packet(id, host, len) };
                            }
                            if hc == HC_AUDIO_RECV {
                                let dst = unsafe {
                                    core::slice::from_raw_parts_mut(host as *mut u8, len)
                                };
                                return Some(crate::audio::read_mic_pcm(id.surface, dst) as u64);
                            }
                            let page =
                                unsafe { core::slice::from_raw_parts_mut(host as *mut u8, len) };
                            crate::net::guest::transfer(id, page, hc == HC_NET_SEND)
                                .map(|n| n as u64)
                        })();
                        unsafe {
                            wr_u64(v, SAVE_RAX, result.unwrap_or(u64::MAX));
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                    }
                    HC_VFS_RO => {
                        let cr3 = unsafe { rd_u64(v, SAVE_CR3) };
                        let len = (self.regs.rcx as usize)
                            .min(cranos_runtime::vfs_bridge::MAX_VFS_BULK_BUF_BYTES);
                        if matches!(self.window, Some(Window::Application(..))) {
                            self.ensure_user_writable(cr3, self.regs.rbx, len);
                        }
                        let result = (|| -> Option<u64> {
                            let Window::Application(id, ..) = self.window? else {
                                return None;
                            };
                            unsafe {
                                handle_vfs_ro_hypercall(
                                    id,
                                    &self.mem,
                                    cr3,
                                    self.regs.rbx,
                                    self.regs.rcx as usize,
                                )
                            }
                        })();
                        unsafe {
                            wr_u64(v, SAVE_RAX, result.unwrap_or(u64::MAX));
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                    }
                    HC_USB_NET_SEND | HC_USB_NET_RECV => {
                        let result = (|| -> Option<u64> {
                            let Window::Application(id, ..) = self.window? else {
                                return None;
                            };
                            let len = self.regs.rcx as usize;
                            if !(1..=cranos_runtime::usb_ncm::MAX_ETH_FRAME).contains(&len) {
                                return None;
                            }
                            let cr3 = unsafe { rd_u64(v, SAVE_CR3) };
                            let gpa = unsafe {
                                crate::svm_mmio::packet_page(&self.mem, cr3, self.regs.rbx)
                            }?;
                            if hc == HC_USB_NET_RECV {
                                self.ensure_gpa_writable(gpa, len);
                            }
                            let (host, avail) = self.mem.translate_chunk(gpa, len)?;
                            if avail < len {
                                return None;
                            }
                            let page =
                                unsafe { core::slice::from_raw_parts_mut(host as *mut u8, len) };
                            if hc == HC_USB_NET_RECV
                                && crate::net::usb::is_owner(id)
                                && !crate::net::usb::readable(id)
                            {
                                crate::xhci::poll_transfers_only();
                            }
                            let res = crate::net::usb::transfer(id, page, hc == HC_USB_NET_SEND)
                                .map(|n| n as u64);
                            if hc == HC_USB_NET_SEND && matches!(res, Some(n) if n > 0) {
                                crate::xhci::pump_usb_net();
                            }
                            res
                        })();
                        unsafe {
                            wr_u64(v, SAVE_RAX, result.unwrap_or(u64::MAX));
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                    }
                    HC_WINDOW_PRESENT => {
                        let gpa = self.regs.rbx;
                        let w = (self.regs.rcx >> 32) as u32;
                        let h = self.regs.rcx as u32;
                        let stride = self.regs.rdx as usize;
                        let row_bytes = (w as usize).saturating_mul(4);
                        let span = stride.checked_mul(h as usize);
                        let backed = span.is_some_and(|s| self.mem.is_range_backed(gpa, s));
                        let valid = (1..=MAX_VM_WINDOW_W).contains(&w)
                            && (1..=MAX_VM_WINDOW_H).contains(&h)
                            && stride >= row_bytes;
                        let mut copied = false;
                        if valid && backed {
                            self.window_rgba.resize(row_bytes * h as usize, 0);
                            let mut ok_rows = true;
                            for y in 0..h as usize {
                                if !unsafe {
                                    self.mem.read_bytes(
                                        gpa + (y * stride) as u64,
                                        &mut self.window_rgba[y * row_bytes..(y + 1) * row_bytes],
                                    )
                                } {
                                    ok_rows = false;
                                    break;
                                }
                            }
                            copied = ok_rows;
                        }
                        if copied {
                            if let Some(id) = self.surface {
                                crate::boot_trace::maybe_record_first_app_pixel(id.surface);
                                crate::live_window::publish(id, w, h, &mut self.window_rgba);
                            }
                            self.window_w = w;
                            self.window_h = h;
                            self.window_presents = self.window_presents.saturating_add(1);
                            LAST_WINDOW_W.store(w as u64, Ordering::Relaxed);
                            LAST_WINDOW_H.store(h as u64, Ordering::Relaxed);
                            LAST_WINDOW_PRESENTS.fetch_add(1, Ordering::Relaxed);
                            unsafe { wr_u64(v, SAVE_RAX, 0) };
                        } else {
                            if let Some(id) = self.surface {
                                crate::live_window::rejected(id);
                            }
                            self.window_rejected = self.window_rejected.saturating_add(1);
                            unsafe { wr_u64(v, SAVE_RAX, u64::MAX) };
                        }
                        unsafe { wr_u64(v, SAVE_RIP, next_pc) };
                    }
                    HC_CANCEL_ON_UNMAP | HC_CANCEL_ON_DISPLAY => {
                        let accepted = matches!(self.window, Some(Window::Application(id, _, None))
                            if self.venus_grant.is_some()
                                && crate::gpu_bridge::arm_cancel_probe(id, hc == HC_CANCEL_ON_DISPLAY));
                        unsafe {
                            wr_u64(v, SAVE_RAX, if accepted { 0 } else { u64::MAX });
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                    }
                    HC_WINDOW_MARK => {
                        let accepted = matches!(self.window, Some(Window::Application(id, ..))
                            if crate::live_window::mark(id, [self.regs.rbx, self.regs.rcx, self.regs.rdx]));
                        unsafe {
                            wr_u64(v, SAVE_RAX, if accepted { 0 } else { u64::MAX });
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                    }
                    HC_WINDOW_POLL_EVENT => {
                        let ev = if let Some(id) = self.surface {
                            let Some(ev) = crate::live_window::poll(id) else {
                                return StepOutcome::Exit;
                            };
                            if ev == 0 {
                                self.yield_reason = YieldReason::Idle;
                            }
                            ev
                        } else if self.event_cursor < self.input_events.len() {
                            let e = self.input_events[self.event_cursor];
                            self.event_cursor += 1;
                            e
                        } else {
                            0
                        };
                        unsafe {
                            wr_u64(v, SAVE_RAX, ev);
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                    }
                    HC_GPU_SVC_SEND => {
                        let cr3 = unsafe { rd_u64(v, SAVE_CR3) };
                        let val = if self.gpu_service_ctrl {
                            unsafe {
                                handle_gpu_svc_send(
                                    &self.mem,
                                    cr3,
                                    self.regs.rbx,
                                    self.regs.rcx as usize,
                                )
                            }
                            .unwrap_or(u64::MAX)
                        } else {
                            u64::MAX
                        };
                        unsafe {
                            wr_u64(v, SAVE_RAX, val);
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                    }
                    HC_GPU_SVC_RECV => {
                        let cr3 = unsafe { rd_u64(v, SAVE_CR3) };
                        let val = if self.gpu_service_ctrl {
                            unsafe {
                                handle_gpu_svc_recv(
                                    &self.mem,
                                    cr3,
                                    self.regs.rbx,
                                    self.regs.rcx as usize,
                                    self.regs.rdx,
                                )
                            }
                            .unwrap_or(u64::MAX)
                        } else {
                            u64::MAX
                        };
                        unsafe {
                            wr_u64(v, SAVE_RAX, val);
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                    }
                    HC_OPEN_INBOX_POLL => {
                        let cr3 = unsafe { rd_u64(v, SAVE_CR3) };
                        let val = if let Some(Window::Application(id, ..)) = self.window {
                            self.ensure_user_writable(
                                cr3,
                                self.regs.rbx,
                                (self.regs.rcx as usize).min(256),
                            );
                            unsafe {
                                handle_open_inbox_poll(
                                    id,
                                    &self.mem,
                                    cr3,
                                    self.regs.rbx,
                                    self.regs.rcx as usize,
                                    self.regs.rdx,
                                )
                            }
                            .unwrap_or(u64::MAX)
                        } else {
                            u64::MAX
                        };
                        unsafe {
                            wr_u64(v, SAVE_RAX, val);
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                    }
                    HC_OPEN_INBOX_READ => {
                        let cr3 = unsafe { rd_u64(v, SAVE_CR3) };
                        let val = if let Some(Window::Application(id, ..)) = self.window {
                            if self.regs.rcx != u64::MAX {
                                self.ensure_user_writable(
                                    cr3,
                                    self.regs.rbx,
                                    (self.regs.rdx as usize).min(65_536),
                                );
                            }
                            unsafe {
                                handle_open_inbox_read(
                                    id,
                                    &self.mem,
                                    cr3,
                                    self.regs.rbx,
                                    self.regs.rcx,
                                    self.regs.rdx,
                                )
                            }
                            .unwrap_or(u64::MAX)
                        } else {
                            u64::MAX
                        };
                        unsafe {
                            wr_u64(v, SAVE_RAX, val);
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                    }
                    HC_CLIPBOARD_PUT => {
                        let cr3 = unsafe { rd_u64(v, SAVE_CR3) };
                        let val = if let Some(Window::Application(id, ..)) = self.window {
                            unsafe {
                                handle_clipboard_put(
                                    id,
                                    &self.mem,
                                    cr3,
                                    self.regs.rbx,
                                    self.regs.rcx as usize,
                                )
                            }
                            .unwrap_or(u64::MAX)
                        } else {
                            u64::MAX
                        };
                        unsafe {
                            wr_u64(v, SAVE_RAX, val);
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                    }
                    HC_SURFACE_META => {
                        let val = if self.regs.rbx
                            == cranos_runtime::window_protocol_v2::WM_V2_PROBE_RBX
                            && self.regs.rcx == cranos_runtime::window_protocol_v2::WM_V2_PROBE_RCX
                        {
                            cranos_runtime::window_protocol_v2::WM_V2_MAGIC
                        } else if let Some(Window::Application(id, ..)) = self.window {
                            crate::live_window::update_surface_meta(
                                id,
                                self.regs.rbx,
                                self.regs.rcx as u32,
                                self.regs.rdx as u32,
                            );
                            0
                        } else {
                            u64::MAX
                        };
                        unsafe {
                            wr_u64(v, SAVE_RAX, val);
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                    }
                    HC_WINDOW_META_V2 => {
                        let cr3 = unsafe { rd_u64(v, SAVE_CR3) };
                        let val = if let Some(Window::Application(id, ..)) = self.window {
                            handle_window_meta_v2(
                                id,
                                &self.mem,
                                cr3,
                                self.regs.rbx,
                                self.regs.rcx as usize,
                            )
                        } else {
                            u64::MAX
                        };
                        unsafe {
                            wr_u64(v, SAVE_RAX, val);
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                    }
                    HC_WINDOW_POLL_V2 => {
                        let ev = if let Some(Window::Application(id, ..)) = self.window {
                            let Some(ev) = crate::live_window::poll_event_v2(id) else {
                                return StepOutcome::Exit;
                            };
                            if ev.rax == 0 {
                                self.yield_reason = YieldReason::Idle;
                            }
                            ev
                        } else {
                            cranos_runtime::window_protocol_v2::PollEventV2::EMPTY
                        };
                        self.regs.rdx = ev.rdx;
                        self.regs.r8 = ev.r8;
                        self.regs.r9 = ev.r9;
                        self.regs.r10 = ev.r10;
                        unsafe {
                            wr_u64(v, SAVE_RAX, ev.rax);
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                    }
                    HC_WINDOW_PRESENT_V2 => {
                        let cr3 = unsafe { rd_u64(v, SAVE_CR3) };
                        let val = if let Some(Window::Application(id, ..)) = self.window {
                            let res = handle_window_present_v2(
                                id,
                                &self.mem,
                                cr3,
                                self.regs.rbx,
                                self.regs.rcx as usize,
                            );
                            if res == 0 {
                                crate::boot_trace::maybe_record_first_app_pixel(id.surface);
                            }
                            res
                        } else {
                            u64::MAX
                        };
                        if val == 0 {
                            self.window_presents = self.window_presents.saturating_add(1);
                        }
                        unsafe {
                            wr_u64(v, SAVE_RAX, val);
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                    }
                    HC_CLIPBOARD_POLL => {
                        let val = if let Some(Window::Application(id, ..)) = self.window {
                            handle_clipboard_poll(id)
                        } else {
                            0
                        };
                        unsafe {
                            wr_u64(v, SAVE_RAX, val);
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                    }
                    HC_CLIPBOARD_GET => {
                        let cr3 = unsafe { rd_u64(v, SAVE_CR3) };
                        let val = if let Some(Window::Application(id, ..)) = self.window {
                            if self.regs.rcx != u64::MAX {
                                self.ensure_user_writable(
                                    cr3,
                                    self.regs.rbx,
                                    (self.regs.rdx as usize).min(65_536),
                                );
                            }
                            unsafe {
                                handle_clipboard_get(
                                    id,
                                    &self.mem,
                                    cr3,
                                    self.regs.rbx,
                                    self.regs.rcx,
                                    self.regs.rdx,
                                )
                            }
                            .unwrap_or(u64::MAX)
                        } else {
                            u64::MAX
                        };
                        unsafe {
                            wr_u64(v, SAVE_RAX, val);
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                    }
                    cranos_runtime::vm_snapshot::HC_SNAPSHOT_POLL => {
                        let id = match self.window {
                            Some(Window::Application(id, ..)) => Some(id),
                            _ => None,
                        };
                        let order = id.and_then(|id| save_order(id.surface));
                        let val =
                            crate::home_mark::guest_asks(id, order, self.regs.rbx, self.regs.rcx);
                        unsafe {
                            wr_u64(v, SAVE_RAX, val);
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                    }
                    cranos_runtime::vm_snapshot::HC_SNAPSHOT_READY
                        if !crate::gpu_bridge::parking::may_copy(
                            self.regs.rcx,
                            self.venus_grant,
                        ) =>
                    unsafe {
                        wr_u64(v, SAVE_RAX, cranos_runtime::vm_snapshot::SNAPSHOT_CARD_BUSY);
                        wr_u64(v, SAVE_RIP, next_pc);
                    },
                    cranos_runtime::vm_snapshot::HC_SNAPSHOT_READY => {
                        let flags = self.regs.rcx;
                        let with_card = flags & cranos_runtime::vm_snapshot::SNAP_FLAG_CARD != 0;
                        let cookie_gva = self.regs.rbx;
                        let cr3 = unsafe { rd_u64(v, SAVE_CR3) };
                        let live = flags & cranos_runtime::vm_snapshot::SNAP_FLAG_LIVE_SESSION != 0;
                        let without_copy = live
                            && matches!(self.window, Some(Window::Application(id, ..))
                                if save_order(id.surface).is_some_and(|order| !order.wants_copy()));
                        let capture_res: Result<u64, String> = (|| {
                            if without_copy {
                                return Ok(1);
                            }
                            let snap_name = self
                                .snapshot_capture_name
                                .as_deref()
                                .ok_or_else(|| String::from("snapshot capture not armed"))?;
                            let npt = self.dynamic_npt.as_ref().ok_or_else(|| {
                                String::from("snapshot capture requires dynamic NPT")
                            })?;
                            let cookie_gpa = if cookie_gva != 0 {
                                let gpa = unsafe {
                                    crate::svm_mmio::packet_page(&self.mem, cr3, cookie_gva)
                                }
                                .ok_or_else(|| String::from("invalid snapshot cookie page"))?;
                                let mut magic = [0u8; 8];
                                if !unsafe { self.mem.read_bytes(gpa, &mut magic) }
                                    || &magic != cranos_runtime::vm_snapshot::SNAPSHOT_COOKIE_MAGIC
                                {
                                    return Err(String::from("bad snapshot cookie magic"));
                                }
                                gpa
                            } else {
                                0
                            };
                            let t0 = unsafe { core::arch::x86_64::_rdtsc() };
                            let tsc_hz = crate::cpu::tsc_hz().max(1);
                            let vcpu_snap = unsafe {
                                crate::vm_snapshot_host::capture_vcpu_from_vmcb(
                                    v,
                                    &self.regs,
                                    &self.guest_fx,
                                    self.guest_xcr0,
                                    next_pc,
                                    1,
                                )
                            };
                            let (uart_ier, uart_lcr, uart_mcr, uart_scr) =
                                self.uart.snapshot_state();
                            let dev_snap = cranos_runtime::vm_snapshot::DeviceSnapshot {
                                pic_master_imr: self.pic_imr,
                                pic_slave_imr: 0xFF,
                                pic_master_vec: self.pic_vec_base,
                                pic_slave_vec: self.pic_vec_base.wrapping_add(8),
                                uart_ier,
                                uart_lcr,
                            };
                            let (pit_access, pit_periodic, pit_period) = self.pit.snapshot_state();
                            let capture_tsc = unsafe {
                                crate::guest_clock::guest_tsc(v, core::arch::x86_64::_rdtsc())
                            };
                            let home = match self.window {
                                Some(Window::Application(_, _, Some(_))) => {
                                    Some(self.mmio_bus.home_fingerprint())
                                }
                                Some(Window::Application(id, _, None)) => {
                                    crate::home_mark::keep(id.surface)
                                }
                                _ => None,
                            };
                            let home_write_seq = home.unwrap_or(0);
                            let app_key = self
                                .snapshot_app_cfg
                                .as_ref()
                                .map_or_else(String::new, |c| c.app_key.clone());
                            let image = self
                                .snapshot_app_cfg
                                .as_ref()
                                .map(|c| c.image)
                                .unwrap_or_default();
                            let mut virtio_devs = self.mmio_bus.snapshot_virtio();
                            // The guest gave the card back, and the next start brings another one.
                            virtio_devs.retain(|d| {
                                with_card || d.base_gpa != crate::svm_mmio::RENDER_BASE
                            });
                            let platform_snap = cranos_runtime::vm_snapshot::PlatformSnapshot {
                                pic_icw_step: self.pic_icw_step,
                                pic_has_icw4: self.pic_has_icw4,
                                uart_mcr,
                                uart_scr,
                                pit_access,
                                pit_periodic,
                                pit_period,
                                capture_tsc,
                                lapic: self.mmio_bus.snapshot_lapic(self.apic_base),
                                cookie_gpa,
                                cookie_gva,
                                virtio_devs,
                                app_key: app_key.clone(),
                                image,
                                home_write_seq,
                                ..Default::default()
                            };
                            // See the capture in svm_smp.rs. This processor does not run the guest again.
                            let ended = self.sparse_vm_id.filter(|_| {
                                flags & cranos_runtime::vm_snapshot::SNAP_FLAG_EXIT_AFTER_CAPTURE
                                    != 0
                                    && self.pci_rt.is_none()
                            });
                            let snap =
                                crate::vm_snapshot_host::LiveVmSnapshot::capture_from_npt_v2(
                                    snap_name,
                                    npt,
                                    unsafe { crate::guest_clock::guest_hz(v) },
                                    alloc::vec![vcpu_snap],
                                    dev_snap,
                                    Some(platform_snap),
                                    ended,
                                )?;
                            let dt_us = ((unsafe { core::arch::x86_64::_rdtsc() }.wrapping_sub(t0)
                                as u128)
                                * 1_000_000u128
                                / (tsc_hz as u128)) as u64;
                            crate::kprintln!(
                                "[vm-snapshot] captured '{}' ({} chunks = {} MiB, cookie_gpa={:#x}, rip={:#x}) in {} us",
                                snap.name,
                                snap.chunk_frames.len(),
                                snap.chunk_frames.len() * 2,
                                cookie_gpa,
                                next_pc,
                                dt_us,
                            );
                            // No later start could prove that this copy fits the files.
                            if home == Some(0) {
                                return Ok(dt_us);
                            }
                            if let Some(client) = self.venus_grant
                                && let Some(token) =
                                    snap.manifest.card(crate::svm_mmio::RENDER_BASE)
                            {
                                crate::gpu_bridge::parking::expect(client.grant, token);
                            }
                            if let Some(ref cfg) = self.snapshot_app_cfg {
                                crate::vm_snapshot_host::keep(
                                    crate::vm_snapshot_store::save::Copy {
                                        snap,
                                        key: cfg.app_key.clone(),
                                        image_size: cfg.image.size,
                                        home_write_seq,
                                        prepared: false,
                                    },
                                );
                            } else {
                                crate::vm_snapshot_host::insert_snapshot(snap);
                            }
                            Ok(dt_us)
                        })();
                        SINGLE_VCPU_SAVE_ORDER.clear();
                        match capture_res {
                            Ok(dt_us) => {
                                self.captured_snapshot_us = dt_us;
                                unsafe {
                                    wr_u64(v, SAVE_RAX, 0);
                                    wr_u64(v, SAVE_RIP, next_pc);
                                }
                                if (flags
                                    & cranos_runtime::vm_snapshot::SNAP_FLAG_EXIT_AFTER_CAPTURE)
                                    != 0
                                {
                                    self.shutdown = Some(0);
                                    return StepOutcome::Exit;
                                }
                            }
                            Err(err) => {
                                crate::kprintln!("[vm-snapshot] HC_SNAPSHOT_READY rejected: {err}");
                                unsafe {
                                    wr_u64(v, SAVE_RAX, u64::MAX);
                                    wr_u64(v, SAVE_RIP, next_pc);
                                }
                            }
                        }
                    }
                    HC_VENUS_PRESENT => {
                        let w = (self.regs.rcx >> 32) as u32;
                        let h = self.regs.rcx as u32;
                        let mut accepted = false;
                        if let (Some(Window::Application(id, ..)), Some(info), Some(npt)) =
                            (self.window, self.venus_grant, self.dynamic_npt.as_ref())
                            && (1..=MAX_VM_WINDOW_W).contains(&w)
                            && (1..=MAX_VM_WINDOW_H).contains(&h)
                            && self.regs.rdx <= 1
                        {
                            let start = crate::cpu::now_nanos();
                            let cr3 = unsafe { rd_u64(v, SAVE_CR3) };
                            self.window_staging.resize((w * h * 4) as usize, 0);
                            if crate::gpu_bridge::copy_frame(
                                info.grant,
                                self.regs.rbx,
                                &mut self.window_staging,
                                |va| {
                                    let gpa = unsafe {
                                        crate::svm_mmio::user_read_gpa(&self.mem, cr3, va)
                                    }?;
                                    Some((gpa, npt.dynamic_hpa(gpa)?))
                                },
                            ) {
                                if self.regs.rdx == 0 {
                                    cranos_runtime::surface::convert_xrgb(&mut self.window_staging);
                                } else {
                                    fill_alpha_opaque_swar(&mut self.window_staging);
                                }
                                accepted = crate::live_window::publish_venus(
                                    id,
                                    w,
                                    h,
                                    &mut self.window_staging,
                                    start,
                                );
                            }
                        }
                        if accepted {
                            if let Some(Window::Application(id, ..)) = self.window {
                                crate::boot_trace::maybe_record_first_app_pixel(id.surface);
                            }
                            self.window_w = w;
                            self.window_h = h;
                            self.window_presents = self.window_presents.saturating_add(1);
                            LAST_WINDOW_W.store(w as u64, Ordering::Relaxed);
                            LAST_WINDOW_H.store(h as u64, Ordering::Relaxed);
                            LAST_WINDOW_PRESENTS.fetch_add(1, Ordering::Relaxed);
                        }
                        // A rejected optional import falls back to the regular canvas.
                        unsafe {
                            wr_u64(v, SAVE_RAX, if accepted { 0 } else { u64::MAX });
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                    }
                    HC_WINDOW_PRESENT_GVA | HC_WINDOW_XRGB_GVA => {
                        let base_gva = self.regs.rbx;
                        let w = (self.regs.rcx >> 32) as u32;
                        let h = self.regs.rcx as u32;
                        let stride = self.regs.rdx as usize;
                        let row_bytes = (w as usize).saturating_mul(4);
                        let cr3 = unsafe { rd_u64(v, SAVE_CR3) };
                        let dims_ok = (hc != HC_WINDOW_XRGB_GVA
                            || matches!(self.window, Some(Window::Application(..))))
                            && u32::try_from(stride)
                                .ok()
                                .and_then(|s| {
                                    crate::ring3_vmm::validate_window_present_ring3(
                                        hc == HC_WINDOW_XRGB_GVA,
                                        w,
                                        h,
                                        s,
                                        base_gva,
                                    )
                                })
                                .unwrap_or_else(|| {
                                    (1..=MAX_VM_WINDOW_W).contains(&w)
                                        && (1..=MAX_VM_WINDOW_H).contains(&h)
                                        && stride >= row_bytes
                                        && stride.checked_mul(h as usize).is_some()
                                });
                        let mut copied = false;
                        if dims_ok {
                            self.window_staging.resize(row_bytes * h as usize, 0);
                            let mut ok_rows = true;
                            'rows: for y in 0..h as usize {
                                let Some(row_gva) = base_gva.checked_add((y * stride) as u64)
                                else {
                                    ok_rows = false;
                                    break;
                                };
                                let mut off = 0usize;
                                while off < row_bytes {
                                    let Some(gva) = row_gva.checked_add(off as u64) else {
                                        ok_rows = false;
                                        break 'rows;
                                    };
                                    let page_rem = 0x1000usize - ((gva as usize) & 0xFFF);
                                    let chunk = (row_bytes - off).min(page_rem);
                                    let Some(gpa) = (unsafe {
                                        crate::svm_mmio::translate_gva(&self.mem, cr3, gva)
                                    }) else {
                                        ok_rows = false;
                                        break 'rows;
                                    };
                                    if !unsafe {
                                        self.mem.read_bytes(
                                            gpa,
                                            &mut self.window_staging
                                                [y * row_bytes + off..y * row_bytes + off + chunk],
                                        )
                                    } {
                                        ok_rows = false;
                                        break 'rows;
                                    }
                                    off += chunk;
                                }
                            }
                            if ok_rows {
                                if hc == HC_WINDOW_XRGB_GVA
                                    && let Some(id) = self.surface
                                {
                                    crate::live_window::import_xrgb(
                                        id,
                                        w,
                                        h,
                                        &mut self.window_staging,
                                    );
                                }
                                core::mem::swap(&mut self.window_rgba, &mut self.window_staging);
                                if let Some(id) = self.surface {
                                    crate::boot_trace::maybe_record_first_app_pixel(id.surface);
                                    crate::live_window::publish(id, w, h, &mut self.window_rgba);
                                }
                                self.window_w = w;
                                self.window_h = h;
                                self.window_presents = self.window_presents.saturating_add(1);
                                LAST_WINDOW_W.store(w as u64, Ordering::Relaxed);
                                LAST_WINDOW_H.store(h as u64, Ordering::Relaxed);
                                LAST_WINDOW_PRESENTS.fetch_add(1, Ordering::Relaxed);
                                copied = true;
                            }
                        }
                        if !copied && let Some(id) = self.surface {
                            crate::live_window::rejected(id);
                        }
                        if copied {
                            unsafe { wr_u64(v, SAVE_RAX, 0) };
                        } else {
                            self.window_rejected = self.window_rejected.saturating_add(1);
                            unsafe { wr_u64(v, SAVE_RAX, u64::MAX) };
                        }
                        unsafe { wr_u64(v, SAVE_RIP, next_pc) };
                    }
                    HC_SHUTDOWN => {
                        self.shutdown = Some(self.regs.rbx);
                        unsafe { wr_u64(v, SAVE_RIP, next_pc) };
                        return StepOutcome::Exit;
                    }
                    _ => return StepOutcome::Exit,
                }
            }
            VMEXIT_NPF => {
                if let Some(npt) = self.dynamic_npt.as_mut()
                    && self
                        .mem
                        .layout()
                        .gpa_to_offset(self.exit_info2, 1)
                        .is_some()
                {
                    if (self.exit_info1 & 0x03) == 0x03
                        && npt.is_cow_gpa(self.exit_info2)
                        && matches!(
                            npt.fault_cow_write_with(
                                self.exit_info2,
                                || sparse_vm_id.and_then(mem::alloc_sparse_guest_frame),
                                || {
                                    unsafe { wr_u8(v, VMCB_TLB_CONTROL, 1) };
                                    self.vmcb_clean &= !VMCB_CLEAN_NP;
                                },
                            ),
                            Ok(true)
                        )
                    {
                        return StepOutcome::Continue;
                    }
                    if matches!(
                        npt.fault_demand_ram_with(self.exit_info2, || {
                            sparse_vm_id.and_then(mem::alloc_sparse_guest_frame)
                        }),
                        Ok(true)
                    ) {
                        return StepOutcome::Continue;
                    }
                }
                let cr3 = unsafe { rd_u64(v, SAVE_CR3) };
                let rip = unsafe { rd_u64(v, SAVE_RIP) };
                let mut rax = unsafe { rd_u64(v, SAVE_RAX) };
                let pci_handled = if let (Some(pci), Some(npt)) =
                    (self.pci_rt.as_mut(), self.dynamic_npt.as_mut())
                    && pci.handles_mmio(self.exit_info2)
                {
                    let vmcb_clean = &mut self.vmcb_clean;
                    let mut pci_err = false;
                    let prev_syncs = pci.npt_sync_count();
                    let ilen = unsafe {
                        crate::svm_mmio::emulate_npf_access(
                            &self.mem,
                            cr3,
                            rip,
                            self.exit_info2,
                            &mut rax,
                            &mut self.regs,
                            |op| match op {
                                crate::svm_mmio::MmioOp::Read(addr, width) => {
                                    pci.handles_mmio(addr).then(|| pci.mmio_read(addr, width))
                                }
                                crate::svm_mmio::MmioOp::Write(addr, width, val) => {
                                    if !pci.handles_mmio(addr) {
                                        return None;
                                    }
                                    if pci
                                        .mmio_write(addr, width, val, npt, || {
                                            wr_u8(v, VMCB_TLB_CONTROL, 1);
                                            *vmcb_clean &= !VMCB_CLEAN_NP;
                                        })
                                        .is_err()
                                    {
                                        pci_err = true;
                                        return None;
                                    }
                                    Some(0)
                                }
                            },
                        )
                    };
                    if self.gpu_service_ctrl && pci.npt_sync_count() != prev_syncs {
                        crate::gpu_bridge::update_service_bar1(pci.primary_bar1_mapping());
                    } else if self.direct_gpu && pci.npt_sync_count() != prev_syncs {
                        crate::gpu_bridge::update_direct_gpu_bar1(
                            pci.primary_bar1_mapping(),
                            !dedicated_ap,
                        );
                    }
                    if pci_err {
                        return StepOutcome::Exit;
                    }
                    ilen
                } else {
                    None
                };
                if let Some(ilen) = pci_handled {
                    self.mmio_exits = self.mmio_exits.saturating_add(1);
                    self.record_service_exit(dedicated_ap, ServiceExitStat::NpfPci);
                    unsafe {
                        wr_u64(v, SAVE_RAX, rax);
                        wr_u64(v, SAVE_RIP, rip.wrapping_add(ilen));
                    }
                    if !unsafe { self.deliver_due_pit() } {
                        let _ = unsafe { self.inject_gpu_msi() };
                    }
                } else {
                    let track_gpu_rpc = !dedicated_ap
                        && self.cooperative
                        && !crate::gpu_bridge::is_service_dedicated_ap()
                        && (self.gpu_service_ctrl || self.venus_grant.is_some())
                        && crate::svm_mmio::MmioBus::is_gpu_ctrl_mmio(self.exit_info2);
                    let prev_service_tx_epoch = if track_gpu_rpc && !self.gpu_service_ctrl {
                        crate::gpu_bridge::service_tx_epoch()
                    } else {
                        0
                    };
                    let prev_guest_reply_epoch = if track_gpu_rpc && self.gpu_service_ctrl {
                        crate::gpu_bridge::guest_reply_epoch()
                    } else {
                        0
                    };
                    if let Some(ilen) = {
                        let dyn_npt = &mut self.dynamic_npt;
                        let vmcb_clean = &mut self.vmcb_clean;
                        let mut ensure_ram = |gpa: u64, len: usize| {
                            dyn_npt.as_mut().is_none_or(|npt| {
                                npt.ensure_ram_range_writable_with(
                                    gpa,
                                    len,
                                    || sparse_vm_id.and_then(mem::alloc_sparse_guest_frame),
                                    || {
                                        unsafe { wr_u8(v, VMCB_TLB_CONTROL, 1) };
                                        *vmcb_clean &= !VMCB_CLEAN_NP;
                                    },
                                )
                                .is_ok()
                            })
                        };
                        unsafe {
                            crate::svm_mmio::emulate_npf_with_ram(
                                &mut self.mmio_bus,
                                &self.mem,
                                cr3,
                                rip,
                                self.exit_info2,
                                &mut rax,
                                &mut self.regs,
                                &mut ensure_ram,
                            )
                        }
                    } {
                        self.mmio_exits = self.mmio_exits.saturating_add(1);
                        self.record_service_exit(dedicated_ap, ServiceExitStat::NpfMmio);
                        unsafe {
                            wr_u64(v, SAVE_RAX, rax);
                            wr_u64(v, SAVE_RIP, rip.wrapping_add(ilen));
                        }
                        if let Some(pump) = self.local_venus_pump.as_deref_mut()
                            && let Some(bridge) = self.mmio_bus.local_venus_bridge_mut()
                        {
                            pump(bridge);
                        }
                        if let Some(npt) = self.dynamic_npt.as_mut()
                            && self.mmio_bus.venus_grant().is_some()
                        {
                            let vmcb_clean = &mut self.vmcb_clean;
                            let _ = unsafe {
                                self.mmio_bus.pump_venus_completions(
                                    npt,
                                    || {
                                        wr_u8(v, VMCB_TLB_CONTROL, 1);
                                        *vmcb_clean &= !VMCB_CLEAN_NP;
                                    },
                                    || sparse_vm_id.and_then(mem::alloc_sparse_guest_frame),
                                    &self.mem,
                                )
                            };
                        }
                        if let Some(npt) = self.dynamic_npt.as_mut()
                            && self.mmio_bus.has_balloon_reclaims()
                        {
                            let vmcb_clean = &mut self.vmcb_clean;
                            for chunk_gpa in self.mmio_bus.drain_balloon_reclaims() {
                                if let Some(hpa) = npt.reclaim_demand_chunk(chunk_gpa, || unsafe {
                                    wr_u8(v, VMCB_TLB_CONTROL, 1);
                                    *vmcb_clean &= !VMCB_CLEAN_NP;
                                }) && let Some(vm_id) = sparse_vm_id
                                {
                                    mem::free_sparse_guest_frame(vm_id, hpa);
                                }
                            }
                        }
                        if self.mmio_bus.has_gpu_ctrl() {
                            let dyn_npt = &mut self.dynamic_npt;
                            let mut ensure_ram = |gpa: u64, len: usize| {
                                if let Some(npt) = dyn_npt.as_mut() {
                                    let _ = npt.ensure_ram_range_mapped_with(gpa, len, || {
                                        sparse_vm_id.and_then(mem::alloc_sparse_guest_frame)
                                    });
                                }
                            };
                            let _ = unsafe {
                                self.mmio_bus
                                    .pump_gpu_ctrl_with_ram(&self.mem, &mut ensure_ram)
                            };
                        }
                        if !unsafe { self.deliver_due_pit() }
                            && unsafe { (rd_u64(v, VMCB_INT_SHADOW) & 1) == 0 }
                            && let Some(irq) = pending_device_irq(
                                &self.mmio_bus,
                                self.pic_imr,
                                &mut self.next_device_irq,
                            )
                        {
                            let _ = unsafe { self.inject_pic_irq(irq) };
                        }
                        if track_gpu_rpc {
                            if !self.gpu_service_ctrl {
                                if crate::gpu_bridge::service_tx_epoch() != prev_service_tx_epoch {
                                    self.yield_reason = YieldReason::RpcHandoff;
                                }
                            } else if crate::gpu_bridge::guest_reply_epoch()
                                != prev_guest_reply_epoch
                                && !crate::gpu_bridge::has_service_tx()
                            {
                                self.yield_reason = YieldReason::RpcHandoff;
                            }
                        }
                    } else {
                        return StepOutcome::Exit;
                    }
                }
            }
            VMEXIT_HLT => {
                self.record_service_exit(dedicated_ap, ServiceExitStat::Hlt);
                let nrip = unsafe { rd_u64(v, VMCB_NEXT_RIP) };
                let next_pc = if nrip != 0 {
                    nrip
                } else {
                    unsafe { rd_u64(v, SAVE_RIP) + 1 }
                };
                if self.gpu_service_ctrl
                    && (crate::gpu_bridge::is_service_stopping()
                        || ap_stop.is_some_and(|s| s.load(Ordering::Acquire)))
                {
                    return StepOutcome::Exit;
                }
                if self.mmio_bus.has_gpu_ctrl() {
                    let dyn_npt = &mut self.dynamic_npt;
                    let mut ensure_ram = |gpa: u64, len: usize| {
                        if let Some(npt) = dyn_npt.as_mut() {
                            let _ = npt.ensure_ram_range_mapped_with(gpa, len, || {
                                sparse_vm_id.and_then(mem::alloc_sparse_guest_frame)
                            });
                        }
                    };
                    let _ = unsafe {
                        self.mmio_bus
                            .pump_gpu_ctrl_with_ram(&self.mem, &mut ensure_ram)
                    };
                }
                if unsafe {
                    (rd_u64(v, SAVE_RFLAGS) & (1 << 9)) != 0
                        && (rd_u64(v, VMCB_EVENTINJ) & (1 << 31)) == 0
                } {
                    // HLT retires any STI interrupt shadow before interrupt priority selection.
                    unsafe { wr_u64(v, VMCB_INT_SHADOW, rd_u64(v, VMCB_INT_SHADOW) & !1) };
                }
                if unsafe { self.deliver_due_pit() || self.inject_gpu_msi() } {
                    unsafe {
                        wr_u64(v, VMCB_INT_SHADOW, rd_u64(v, VMCB_INT_SHADOW) & !1);
                        wr_u64(v, SAVE_RIP, next_pc);
                    }
                    self.intr_exits = self.intr_exits.saturating_add(1);
                } else {
                    let dev_irq =
                        pending_device_irq(&self.mmio_bus, self.pic_imr, &mut self.next_device_irq);
                    if dev_irq.is_none() && self.pit.configured() {
                        if unsafe { rd_u64(v, SAVE_RFLAGS) & (1 << 9) == 0 } {
                            return StepOutcome::Exit;
                        }
                        // HLT retires now. Re-enter only after an actual
                        // device interrupt or the programmed PIT deadline.
                        unsafe {
                            wr_u64(v, VMCB_INT_SHADOW, rd_u64(v, VMCB_INT_SHADOW) & !1);
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                        self.halted = true;
                        if !dedicated_ap {
                            self.yield_reason = YieldReason::Idle;
                        }
                        return StepOutcome::Continue;
                    }
                    let irq = dev_irq.unwrap_or(0);
                    if !dedicated_ap
                        && (self.gpu_service_ctrl || self.venus_grant.is_some())
                        && self.cooperative
                        && dev_irq.is_none()
                    {
                        self.yield_reason = YieldReason::Idle;
                    }
                    if unsafe { self.inject_pic_irq(irq) } {
                        unsafe {
                            wr_u64(v, VMCB_INT_SHADOW, rd_u64(v, VMCB_INT_SHADOW) & !1);
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                        self.intr_exits = self.intr_exits.saturating_add(1);
                    } else {
                        return StepOutcome::Exit;
                    }
                }
            }
            _ => return StepOutcome::Exit,
        }
        StepOutcome::Continue
    }

    unsafe fn run_dedicated_ap(&mut self, ap_stop: &AtomicBool) {
        unsafe {
            crate::svm_smp::clear_smp_service_stats_flag();
            SERVICE_EXIT_STATS.reset();
            crate::gpu_bridge::reset_service_ipi_skipped();
            let orig_efer = rdmsr(MSR_EFER);
            let orig_hsave = rdmsr(MSR_VM_HSAVE_PA);
            wrmsr(MSR_EFER, orig_efer | EFER_SVME);
            wrmsr(MSR_VM_HSAVE_PA, self.pages.hsave_pa);
            crate::power::sync_current_core_policy(&mut self.policy_epoch);
            self.slice_start = core::arch::x86_64::_rdtsc();
            while matches!(
                self.run_one_exit(true, Some(ap_stop)),
                StepOutcome::Continue
            ) {}
            self.flush_service_exits();
            wrmsr(MSR_VM_HSAVE_PA, orig_hsave);
            wrmsr(MSR_EFER, orig_efer);
        }
    }
}

extern "C" fn ap_svm_entry(ctx: *mut ()) {
    unsafe {
        // Reload CR3 so this AP's TLB sees all UC MMIO/ECAM page-table mappings
        // installed on BSP before spawning the dedicated GPU-service VM.
        let cr3: u64;
        asm!("mov {}, cr3", out(reg) cr3, options(nomem, nostack, preserves_flags));
        asm!("mov cr3, {}", in(reg) cr3, options(nomem, nostack, preserves_flags));
        let state = &mut *(ctx as *mut VmExecState<'static>);
        state.run_dedicated_ap(&AP_GPU_STOP);
    }
}

unsafe fn run_guest_64_ex(
    launch: GuestLaunch<'_>,
    setup_hook: impl FnOnce(u64, usize),
    inspect_hook: impl FnOnce(u64, usize),
) -> Result<GuestRunResult, String> {
    // Only workspace jobs can suspend. Keep one implementation of the exit
    // loop for the direct-boot, probe and workspace paths.
    cranos_runtime::drive(
        async {
            unsafe { run_guest_sliced(launch, setup_hook, inspect_hook, false, None) }
                .await
                .map(alloc::boxed::Box::new)
        },
        || Ok(()),
    )
    .map(|r| *r)
}

#[derive(Default)]
struct RunGuestExtras {
    asked_ns: u64,
    demand_premap: Option<(u64, usize)>,
    storage_service: Option<(
        &'static Service,
        Vec<cranos_runtime::storage_service::LeasedPartitionSlot>,
    )>,
    snapshot_capture: Option<String>,
    smp_snapshot_capture: Option<crate::svm_smp::SmpSnapshotCaptureCfg>,
    snapshot_restore: Option<(
        Arc<crate::vm_snapshot_host::LiveVmSnapshot>,
        cranos_runtime::vm_snapshot::SnapshotCookie,
    )>,
    builder_cache: Option<crate::builder_volumes::BuilderScratchDisk>,
    builder_toolchain: Option<crate::svm_mmio::GuestDiskFile>,
}

async unsafe fn run_guest_sliced(
    launch: GuestLaunch<'_>,
    setup_hook: impl FnOnce(u64, usize),
    inspect_hook: impl FnOnce(u64, usize),
    cooperative: bool,
    window: Option<Window>,
) -> Result<GuestRunResult, String> {
    unsafe {
        run_guest_sliced_ex(
            launch,
            |mem| {
                setup_hook(
                    mem.linear_base().expect("contiguous guest RAM"),
                    mem.ram_bytes(),
                )
            },
            |mem| {
                inspect_hook(
                    mem.linear_base().expect("contiguous guest RAM"),
                    mem.ram_bytes(),
                )
            },
            cooperative,
            window,
            RunGuestExtras::default(),
        )
        .await
    }
}

async unsafe fn run_guest_sliced_ex(
    launch: GuestLaunch<'_>,
    setup_hook: impl FnOnce(&GuestMemTable),
    inspect_hook: impl FnOnce(&GuestMemTable),
    cooperative: bool,
    window: Option<Window>,
    extras: RunGuestExtras,
) -> Result<GuestRunResult, String> {
    let asked_ns = extras.asked_ns;
    let demand_premap = extras.demand_premap;
    let storage_service = extras.storage_service;
    let snapshot_capture = extras.snapshot_capture;
    let smp_snapshot_capture = extras.smp_snapshot_capture;
    let mut snapshot_restore = extras.snapshot_restore;
    let builder_cache = extras.builder_cache;
    let builder_toolchain = extras.builder_toolchain;
    let surface = window.map(Window::binding);
    let GuestLaunch {
        mem_mib,
        load_gpa,
        entry_gpa,
        initial_rdi,
        initial_rsi,
        initial_rsp,
        linux_gdt,
        image,
        input_events,
        blk_ro,
        blk_rw,
        console_rx,
        max_exits,
        deadline_ns,
        gpu_iommu,
        pci_passthrough,
        gpu_service_ctrl,
        direct_gpu,
        dedicated_ap,
        smp_vcpus,
        mut venus_lease,
        local_venus,
    } = launch;
    let _caps = require_svm_caps()?;
    // Keep immutable snapshot Arc alive strictly longer than `dynamic_npt` and `ram` (reverse drop order).
    let restore_snap_keep = snapshot_restore.as_ref().map(|(s, _)| Arc::clone(s));
    let mut fork_us = 0u64;
    let (bytes, use_demand_ram, use_sparse_ram, control_lease, ram, mut restored_npt_opt) =
        if let Some((ref snap, _)) = snapshot_restore {
            let control_lease = ControlPagesLease::acquire()?;
            let t_fork0 = unsafe { core::arch::x86_64::_rdtsc() };
            let (npt, clone_vm_id) = snap.fork_cow_npt()?;
            let tsc_hz = crate::cpu::tsc_hz().max(1);
            fork_us = ((unsafe { core::arch::x86_64::_rdtsc() }.wrapping_sub(t_fork0) as u128)
                * 1_000_000u128
                / (tsc_hz as u128)) as u64;
            crate::kprintln!(
                "[vm-snapshot] forked '{}' ({} vcpus, cookie_v={}) in {} us",
                snap.name,
                snap.manifest.vcpus.len(),
                snap.cookie_version(),
                fork_us,
            );
            let ram = GuestRamBacking::Sparse {
                vm_id: clone_vm_id,
                size_bytes: snap.guest_ram_bytes,
            };
            (
                snap.guest_ram_bytes,
                true,
                true,
                control_lease,
                ram,
                Some(npt),
            )
        } else {
            let bytes = (mem_mib.clamp(4, cranos_runtime::guest_memory::MAX_GUEST_RAM_MIB) << 20)
                .div_ceil(2 << 20)
                * (2 << 20);
            let use_demand_ram = gpu_iommu.is_none()
                && (demand_premap.is_some()
                    || snapshot_capture.is_some()
                    || smp_snapshot_capture.is_some())
                && bytes > cranos_runtime::guest_memory::DEMAND_INIT_MAPPED_BYTES;
            let use_sparse_ram =
                use_demand_ram || snapshot_capture.is_some() || smp_snapshot_capture.is_some();
            let control_lease = ControlPagesLease::acquire()?;
            let ram = if use_sparse_ram {
                GuestRamBacking::Sparse {
                    vm_id: mem::next_sparse_vm_id(),
                    size_bytes: bytes,
                }
            } else {
                GuestRamBacking::Contiguous(DisposableGuestRam::allocate(bytes)?)
            };
            (
                bytes,
                use_demand_ram,
                use_sparse_ram,
                control_lease,
                ram,
                None,
            )
        };
    let _ = bytes;
    let pages = control_lease.pages;
    let ram_size = ram.size_bytes();
    let ram_layout = GuestRamLayout::new(ram_size);
    let sparse_vm_id = ram.sparse_vm_id();
    let initial_scrub_bytes = if use_demand_ram {
        (cranos_runtime::guest_memory::DEMAND_INIT_MAPPED_BYTES as u64).min(ram_layout.low_bytes())
            as usize
    } else {
        ram_size
    };
    // The arena may have held a different guest or model. For IOMMU passthrough guests, clear
    // every byte upfront before granting device DMA access. For non-IOMMU demand-paged guests,
    // allocate and zero only the initial 128 MiB boot window upfront (~5 ms) from `FramePool`
    // and lazily claim/zero each remaining 2 MiB frame on first VMEXIT_NPF or host DMA write.
    // For CoW snapshot restores, zero bytes are scrubbed (0 ms).
    let scrub_start_ns = crate::cpu::now_nanos();
    let phys_cores = crate::smp::physical_cores();
    let scrub_workers = if phys_cores >= 2 {
        phys_cores.min(16)
    } else {
        1
    };
    if let Some((phys_base, _)) = ram.contiguous_lease() {
        let chunk: usize = if scrub_workers >= 2 {
            64 << 20
        } else {
            8 << 20
        };
        // Avoid yielding 48 times during multi-core GPU-service pre-warm scrub (~60 ms total on
        // 13+ cores), otherwise synchronous BSP boot probes (xHCI + Wi-Fi) delay launching the
        // GPU-service APs by >1 s instead of overlapping nvidia.ko init with xHCI.
        let yield_during_scrub = cooperative && !(gpu_service_ctrl && scrub_workers >= 4);
        for offset in (0..initial_scrub_bytes).step_by(chunk) {
            let slab_len = chunk.min(initial_scrub_bytes - offset);
            let slab_base = phys_base + offset as u64;
            if scrub_workers >= 2 {
                crate::smp::parallel_run(scrub_workers, &|worker, total| {
                    let range =
                        cranos_runtime::guest_memory::scrub_worker_slice(slab_len, worker, total);
                    if !range.is_empty() {
                        unsafe {
                            crate::mem::zero_bytes_fast(
                                (slab_base + range.start as u64) as *mut u8,
                                range.len(),
                            );
                        }
                    }
                });
            } else {
                unsafe {
                    crate::mem::zero_bytes_fast(slab_base as *mut u8, slab_len);
                }
            }
            if yield_during_scrub {
                cranos_runtime::checkpoint().await;
            }
        }
    }
    // Outer display guard outlives `iommu_guard` so host BAR1 stays suspended through PCI probe,
    // runtime (unless NVIDIA console preservation is verified), and FLR teardown, then restores
    // only after `iommu_guard` completes FLR without quarantine and physical BAR1 is verified.
    let bare_metal_func0 = match pci_passthrough {
        Some(
            PciPassthroughMode::BareMetal(funcs) | PciPassthroughMode::BareMetalWithReset(funcs),
        ) => funcs
            .iter()
            .copied()
            .find(|f| f.func == 0)
            .or_else(|| funcs.first().copied()),
        _ => None,
    };
    let mut display_outer_guard = match bare_metal_func0 {
        Some(func0) => DisplayBar1OuterGuard::acquire_if_overlapping(func0, gpu_service_ctrl)?,
        None => None,
    };
    let iommu_guard = match gpu_iommu {
        Some(info) => {
            let (phys_base, lease) = ram
                .contiguous_lease()
                .ok_or_else(|| String::from("IOMMU passthrough requires contiguous guest RAM"))?;
            Some(
                crate::iommu::GpuIsolationGuard::attach_active_with_quarantine(
                    info,
                    phys_base,
                    ram_size,
                    move |_, _, _| mem::quarantine_vm_arena(lease),
                )?,
            )
        }
        None => None,
    };
    // Drop order (reverse of declaration) is critical for async cancellation safety:
    //   1. display_inner_guard drops first: re-suspends direct host BAR1 writes before PCI teardown.
    //   2. pci_rt drops second: silences physical MSI/MSI-X and revokes BUS_MASTER.
    //   3. dynamic_npt drops third: frees 4 KiB NPT tables after VMRUN is no longer active
    //      (and before `venus_lease` drops, ensuring no cancelled app guest retains stale blob PTEs).
    //   4. iommu_guard drops fourth: runs in-domain DMA drain + FLR and restores DTEs (or quarantines).
    //   5. display_outer_guard drops fifth: verifies post-FLR BAR1 aperture and redraws desktop.
    //   6. ram drops sixth: returns contiguous or sparse guest RAM to `FramePool`.
    //   7. venus_lease drops last: detaches from VenusBridge and stops GPU-service VM if last client.
    let need_dynamic_npt = use_demand_ram
        || pci_passthrough.is_some()
        || venus_lease.is_some()
        || local_venus.is_some()
        || ram_layout.has_high_ram();
    let mut dynamic_npt = if let Some(npt) = restored_npt_opt.take() {
        Some(npt)
    } else if let Some(vm_id) = sparse_vm_id {
        Some(crate::npt::NptTable::new_guest_ram_sparse(
            ram_size,
            initial_scrub_bytes,
            || mem::alloc_sparse_guest_frame(vm_id),
        )?)
    } else if use_demand_ram {
        let (phys_base, _) = ram.contiguous_lease().expect("contiguous guest RAM");
        Some(crate::npt::NptTable::new_guest_ram_demand(
            phys_base,
            ram_size,
            initial_scrub_bytes,
        )?)
    } else if need_dynamic_npt {
        let (phys_base, _) = ram.contiguous_lease().expect("contiguous guest RAM");
        Some(crate::npt::NptTable::new_guest_ram(phys_base, ram_size)?)
    } else {
        None
    };
    let scrub_ms = crate::cpu::now_nanos().saturating_sub(scrub_start_ns) / 1_000_000;
    if snapshot_restore.is_none() && ram_size >= (256 << 20) {
        crate::kprintln!(
            "[guest-boot-ms] ram_scrub={}MiB demand_total={}MiB sparse={} workers={} scrub_ms={}",
            initial_scrub_bytes >> 20,
            ram_size >> 20,
            use_sparse_ram,
            if use_sparse_ram { 1 } else { scrub_workers },
            scrub_ms,
        );
    }
    let mem_table: Arc<GuestMemTable> = if let Some(ref npt) = dynamic_npt {
        npt.mem_table()
    } else {
        let (phys_base, _) = ram.contiguous_lease().expect("contiguous guest RAM");
        Arc::new(GuestMemTable::linear(phys_base, ram_size))
    };
    let mut pci_rt = match (pci_passthrough, dynamic_npt.as_mut()) {
        (
            Some(
                mode @ (PciPassthroughMode::BareMetal(funcs)
                | PciPassthroughMode::BareMetalWithReset(funcs)),
            ),
            Some(npt),
        ) => {
            if iommu_guard.is_none() {
                return Err(String::from(
                    "bare-metal PCI passthrough requires an active AMD-Vi domain",
                ));
            }
            Some(
                crate::pci_passthrough::GpuPassthroughRuntime::attach_bare_metal(
                    funcs,
                    matches!(mode, PciPassthroughMode::BareMetalWithReset(_)),
                    ram_size as u64,
                    npt,
                    || {},
                )?,
            )
        }
        (Some(PciPassthroughMode::Synthetic(specs)), Some(npt)) => Some(
            crate::pci_passthrough::GpuPassthroughRuntime::new_synthetic(
                specs,
                ram_size as u64,
                npt,
                || {},
            )?,
        ),
        _ => None,
    };
    let mut exact_bar1_overlap = None;
    if let (Some(console), Some((_, host_bar1_base, bar1_size))) = (
        crate::fb::console_geometry(),
        pci_rt
            .as_ref()
            .and_then(crate::pci_passthrough::GpuPassthroughRuntime::primary_bar1_spec),
    ) {
        let overlap = cranos_runtime::bar1_console::classify_bar1_console_overlap(
            console,
            host_bar1_base,
            bar1_size,
        );
        if overlap == cranos_runtime::bar1_console::Bar1ConsoleOverlap::Disjoint {
            if let Some(outer) = display_outer_guard.take() {
                outer.release_disjoint();
            }
        } else if let Some(ref mut outer) = display_outer_guard {
            outer.expected_bar1_base = host_bar1_base;
        }
        exact_bar1_overlap = Some(overlap);
    }
    let display_inner_guard = display_outer_guard
        .as_ref()
        .map(|outer| DisplayBar1InnerGuard {
            generation: outer.generation,
        });

    let arena_bytes_during = ram_size;
    if snapshot_restore.is_none()
        && (load_gpa < 0x8000
            || load_gpa.saturating_add(image.len() as u64) > ram_layout.low_bytes())
    {
        return Err(String::from(
            "64-bit guest image out of disposable RAM bounds",
        ));
    }

    let mut mmio_bus = crate::svm_mmio::MmioBus::new_with_rw(blk_ro, blk_rw, console_rx);
    if smp_snapshot_capture
        .as_ref()
        .is_some_and(|cfg| cfg.app_key == cranos_runtime::linux_base::KEY)
    {
        mmio_bus.hide_disks_before_fork();
    }
    if use_demand_ram {
        mmio_bus.enable_balloon(ram_size, initial_scrub_bytes);
    }
    let mut local_venus_pump: Option<&mut LocalVenusPump<'_>> = None;
    let _service_backing_guard = if gpu_service_ctrl {
        mmio_bus.enable_gpu_ctrl();
        let (phys_base, _) = ram
            .contiguous_lease()
            .ok_or_else(|| String::from("GPU service requires contiguous guest RAM"))?;
        let bar1 = pci_rt
            .as_ref()
            .and_then(crate::pci_passthrough::GpuPassthroughRuntime::primary_bar1_mapping);
        Some(crate::gpu_bridge::attach_service_backing(
            phys_base,
            ram_size as u64,
            bar1,
        )?)
    } else {
        None
    };
    let venus_grant = venus_lease.as_ref().map(|lease| lease.guest_info());
    let copy_has_card = snapshot_restore
        .as_ref()
        .is_some_and(|(snap, _)| snap.manifest.card(crate::svm_mmio::RENDER_BASE).is_some());
    if copy_has_card != venus_grant.is_some_and(|client| client.kept) {
        return Err(String::from(
            "the graphics card does not belong to this copy",
        ));
    }
    if let Some(ref mut vlease) = venus_lease {
        if let Some(npt) = dynamic_npt.as_mut() {
            vlease.map_kept_pages(npt)?;
        }
        mmio_bus.enable_venus(vlease.grant(), vlease.shm());
        if vlease.nvenc_enabled() {
            mmio_bus.enable_guest_nvenc(vlease.grant());
        }
        if vlease.vrbus_enabled() {
            mmio_bus.enable_guest_vr_bus(vlease.grant());
        }
    } else if let Some((grant, shm, bridge, pump)) = local_venus {
        mmio_bus.enable_venus_local(grant, shm, bridge);
        local_venus_pump = Some(pump);
    }
    if let Some((service, ref slots)) = storage_service {
        mmio_bus.attach_storage_partitions(service, slots);
        if let Some(vm_id) = sparse_vm_id {
            service.uses_ram(vm_id);
        }
    }
    let mut bsp_volume = None;
    if let Some(Window::Application(owner, render, volume)) = window {
        if let Some(backend) = render
            && backend != cranos_runtime::render::Backend::Venus
            && backend != cranos_runtime::render::Backend::DirectGpu
        {
            mmio_bus.enable_render(owner, backend);
        }
        if let Some(id) = volume {
            let vol = crate::guest_volume::ready(id).await?;
            if let Some((ref res, _)) = smp_vcpus
                && let crate::svm_smp::SmpSlot::App(slot_idx) = res.slot()
            {
                mmio_bus
                    .attach_volume_proxy(vol.len, &crate::svm_smp::SMP_APP_VOL_CHANNELS[slot_idx]);
                bsp_volume = Some(vol);
            } else {
                mmio_bus.attach_volume(vol);
            }
        }
    } else if window.is_none() {
        if let Some(cache) = builder_cache {
            mmio_bus.attach_builder_cache(cache);
        }
        if let Some(tc) = builder_toolchain {
            mmio_bus.attach_builder_toolchain(tc);
        }
    }
    if let (Some((ap_apic_id, _)), Some(pci)) = (dedicated_ap.as_ref(), pci_rt.as_mut()) {
        pci.set_msi_target_apic_id(*ap_apic_id);
    } else if let (Some((reservation, _)), Some(pci)) = (smp_vcpus.as_ref(), pci_rt.as_mut())
        && let Some(first_apic) = reservation.first_apic_id()
    {
        pci.set_msi_target_apic_id(first_apic);
    }

    let mut restored_regs = GuestRegs {
        rdi: initial_rdi,
        rsi: initial_rsi,
        ..Default::default()
    };
    let mut restored_fx = XsaveState::reset_default();
    let mut restored_xcr0 = 1u64;
    let mut restored_uart = Uart16550::for_window(window);
    let mut restored_apic_base = 0xFEE0_0900u64;
    let mut restored_pic_imr = 0xFFu8;
    let mut restored_pic_vec_base = 0u8;
    let mut restored_pic_icw_step = 0u8;
    let mut restored_pic_has_icw4 = false;
    let mut restored_pit = cranos_runtime::pit::Timer::new(crate::cpu::tsc_hz());

    let now_tsc = unsafe { core::arch::x86_64::_rdtsc() };
    let npt_root_pa = unsafe {
        core::ptr::write_bytes(pages.hsave_pa as *mut u8, 0, 4096);
        core::ptr::write_bytes(pages.vmcb_pa as *mut u8, 0, 4096);
        core::ptr::write_bytes(pages.host_vmcb_pa as *mut u8, 0, 4096);
        // Intercept all legacy x86 I/O ports (0x0000..=0xFFFF) and all host MSRs except
        // VMLOAD/VMSAVE + VMCB.G_PAT isolated MSRs and read-only IA32_TSC.
        core::ptr::write_bytes(pages.iopm_pa as *mut u8, 0xFF, 12288);
        let msrpm = &mut *(pages.msrpm_pa as *mut [u8; cranos_runtime::svm_msrpm::MSRPM_BYTES]);
        cranos_runtime::svm_msrpm::init_guest_msrpm(msrpm);
        let npt_root_pa = if let Some(ref npt) = dynamic_npt {
            npt.root_pa()
        } else {
            let phys_base = mem_table.linear_base().expect("contiguous guest RAM");
            map_npt_2mib(pages, phys_base, ram_size);
            pages.npt_pml4_pa
        };

        let v = pages.vmcb_pa;
        // Intercept #DF (vector 8) before any unhandled fault can escalate to physical shutdown.
        wr_u32(v, VMCB_INTERCEPT_EXCEPTIONS, 1 << 8);
        // INTR (0) | NMI (1) | CPUID (18) | HLT (24) | IOIO (27) | MSR (28) | SHUTDOWN (31).
        wr_u32(
            v,
            VMCB_INTERCEPT_MISC1,
            (1 << 0) | (1 << 1) | (1 << 18) | (1 << 24) | (1 << 27) | (1 << 28) | (1 << 31),
        );
        let host_xsave = probe_host_xsave_avx();
        wr_u32(
            v,
            VMCB_INTERCEPT_MISC2,
            (1 << 0)
                | (1 << 1)
                | if host_xsave.is_some() {
                    INTERCEPT_XSETBV
                } else {
                    0
                },
        ); // VMRUN | VMMCALL [| XSETBV]
        if (cooperative || pci_rt.is_some()) && crate::smp::lapic_timer_ready() {
            wr_u32(v, VMCB_INT_CTL, V_INTR_MASKING);
        }
        wr_u64(v, VMCB_IOPM_BASE_PA, pages.iopm_pa);
        wr_u64(v, VMCB_MSRPM_BASE_PA, pages.msrpm_pa);
        wr_u32(v, VMCB_GUEST_ASID, 1);
        wr_u8(v, VMCB_TLB_CONTROL, 1);
        wr_u64(v, VMCB_NP_ENABLE, 1);
        wr_u64(v, VMCB_N_CR3, npt_root_pa);

        if smp_vcpus.is_none()
            && let Some((ref snap, ref cookie)) = snapshot_restore
        {
            let vc = snap
                .manifest
                .vcpus
                .first()
                .ok_or_else(|| String::from("snapshot has no vCPU state"))?;
            crate::vm_snapshot_host::restore_vcpu_to_vmcb_full(
                v,
                vc,
                &mut restored_regs,
                &mut restored_fx,
                &mut restored_xcr0,
            );
            let dev = snap.manifest.device;
            restored_pic_imr = dev.pic_master_imr;
            restored_pic_vec_base = dev.pic_master_vec;
            if let Some(ref p) = snap.manifest.platform {
                restored_pic_icw_step = p.pic_icw_step;
                restored_pic_has_icw4 = p.pic_has_icw4;
                restored_uart.restore_state(dev.uart_ier, dev.uart_lcr, p.uart_mcr, p.uart_scr);
                restored_apic_base = p.lapic.apic_base;
                mmio_bus.restore_lapic(&p.lapic);
                mmio_bus.restore_virtio(&p.virtio_devs);
                restored_pit.restore_state(p.pit_access, p.pit_periodic, p.pit_period, now_tsc);
                // Keep guest TSC monotonic and continuous across capture -> restore (even after reboot).
                crate::guest_clock::resume(v, p.capture_tsc, snap.manifest.tsc_hz, now_tsc);
                if let Some(npt) = dynamic_npt.as_mut() {
                    crate::vm_snapshot_host::inject_cookie(
                        npt,
                        &mem_table,
                        sparse_vm_id,
                        p.cookie_gpa,
                        snap.cookie_version(),
                        cookie,
                        || wr_u8(v, VMCB_TLB_CONTROL, 1),
                    )?;
                }
            } else {
                restored_uart.restore_state(dev.uart_ier, dev.uart_lcr, 0, 0);
            }
        } else if snapshot_restore.is_none() {
            // Guest GDT at GPA 0x1800, 4-level identity page tables at 0x2000..0x7FFF.
            let _ = mem_table.write_u64(0x1800, 0);
            let (cs_sel, ds_sel, gdt_lim) = if linux_gdt {
                let _ = mem_table.write_u64(0x1808, 0);
                let _ = mem_table.write_u64(0x1810, 0x00AF_9A00_0000_FFFF); // 0x10: Linux __KERNEL_CS
                let _ = mem_table.write_u64(0x1818, 0x00CF_9200_0000_FFFF); // 0x18: Linux __KERNEL_DS
                (0x10u16, 0x18u16, 0x1Fu32)
            } else {
                let _ = mem_table.write_u64(0x1808, 0x00AF_9A00_0000_FFFF); // 0x08: 64-bit code
                let _ = mem_table.write_u64(0x1810, 0x00CF_9200_0000_FFFF); // 0x10: 64-bit data
                (0x08u16, 0x10u16, 0x17u32)
            };
            let _ = mem_table.write_u64(0x2000, 0x3000 | 0x03);
            let chunks = ((ram_layout.low_bytes() as usize) >> 21).min(MAX_NPT_PD_PAGES * 512);
            let pds = chunks.div_ceil(512);
            for pd_i in 0..pds {
                let pd_gpa = 0x4000u64 + (pd_i as u64) * 0x1000;
                let _ = mem_table.write_u64(0x3000 + (pd_i as u64) * 8, pd_gpa | 0x03);
            }
            for i in 0..chunks {
                let pd_off = 0x4000u64 + ((i / 512) as u64) * 0x1000 + ((i % 512) as u64) * 8;
                let _ = mem_table.write_u64(pd_off, ((i as u64) << 21) | 0x83);
            }

            if let Some(npt) = dynamic_npt.as_mut() {
                npt.ensure_ram_range_mapped_with(load_gpa, image.len(), || {
                    sparse_vm_id.and_then(mem::alloc_sparse_guest_frame)
                })?;
                if let Some((pre_gpa, pre_len)) = demand_premap {
                    npt.ensure_ram_range_mapped_with(pre_gpa, pre_len, || {
                        sparse_vm_id.and_then(mem::alloc_sparse_guest_frame)
                    })?;
                }
            }
            if !mem_table.write_bytes(load_gpa, image) {
                return Err(String::from("failed to copy 64-bit guest image into RAM"));
            }
            setup_hook(&mem_table);
            if (gpu_service_ctrl || direct_gpu)
                && exact_bar1_overlap
                    == Some(cranos_runtime::bar1_console::Bar1ConsoleOverlap::BaseAligned)
                && let Some(ref outer) = display_outer_guard
                && let Some(generation) = outer.generation
                && let Some(bar1_spec) = pci_rt
                    .as_ref()
                    .and_then(crate::pci_passthrough::GpuPassthroughRuntime::primary_bar1_spec)
            {
                configure_gpu_service_screen_info(&mem_table, initial_rsi, generation, bar1_spec);
            }

            write_seg(v, SAVE_ES, ds_sel, 0x0093, 0xFFFF_FFFF, 0);
            write_seg(v, SAVE_CS, cs_sel, 0x029B, 0xFFFF_FFFF, 0);
            write_seg(v, SAVE_SS, ds_sel, 0x0093, 0xFFFF_FFFF, 0);
            write_seg(v, SAVE_DS, ds_sel, 0x0093, 0xFFFF_FFFF, 0);
            write_seg(v, SAVE_GDTR, 0, 0, gdt_lim, 0x1800);
            write_seg(v, SAVE_IDTR, 0, 0, 0, 0);
            wr_u8(v, SAVE_CPL, 0);
            wr_u64(v, SAVE_EFER, EFER_SVME | EFER_NXE | EFER_LMA | EFER_LME);
            wr_u64(v, SAVE_CR4, (1 << 10) | (1 << 9) | (1 << 5) | (1 << 4)); // OSXMMEXCPT | OSFXSR | PAE | PSE
            wr_u64(v, SAVE_CR3, 0x2000);
            wr_u64(v, SAVE_CR0, (1 << 31) | (1 << 4) | 1); // PG | ET | PE
            wr_u64(v, SAVE_DR7, 0x0400);
            wr_u64(v, SAVE_DR6, 0xFFFF_0FF0);
            wr_u64(v, SAVE_RFLAGS, 0x0002);
            wr_u64(v, SAVE_RIP, entry_gpa);
            wr_u64(v, SAVE_RSP, initial_rsp);
            wr_u64(v, SAVE_RAX, 0);
            wr_u64(v, SAVE_G_PAT, 0x0007_0406_0007_0406);
        }
        npt_root_pa
    };
    let mut timed_out = false;
    let (
        mut display_inner_guard,
        mut pci_rt,
        mut dynamic_npt,
        mmio_bus,
        shutdown,
        exhausted,
        exit_code,
        exit_info1,
        exit_info2,
        guest_rax,
        guest_rip,
        guest_cr2,
        guest_cr3,
        guest_cr4,
        total_exits,
        io_exits,
        msr_exits,
        cpuid_exits,
        pause_exits,
        intr_exits,
        mmio_exits,
        window_presents,
        window_rejected,
        window_w,
        window_h,
        window_rgba,
        guest_r8,
        guest_r9,
        guest_r10,
        guest_r11,
        guest_r12,
        serial_out,
        captured_snapshot_us,
    ) = if let Some((reservation, bsp_blk_ro)) = smp_vcpus {
        let smp_dev = crate::svm_smp::SmpDevices {
            pci_rt,
            mmio_bus,
            uart: Uart16550::for_window(window),
            serial_out: Vec::new(),
            pit: cranos_runtime::pit::Timer::new(crate::cpu::tsc_hz()),
            last_tick: now_tsc,
            pic_icw_step: 0,
            pic_has_icw4: false,
            pic_vec_base: 0,
            pic_imr: 0xFF,
            next_device_irq: 0,
            shutdown: None,
            captured_snapshot_us: 0,
            window_presents: 0,
            window_rejected: 0,
            window_w: 0,
            window_h: 0,
            window_rgba: Vec::new(),
            input_events,
            event_cursor: 0,
            total_exits: 0,
            io_exits: 0,
            msr_exits: 0,
            cpuid_exits: 0,
            intr_exits: 0,
            mmio_exits: 0,
            exit_code: 0,
            exit_info1: 0,
            exit_info2: 0,
            guest_rax: 0,
            guest_rip: 0,
            guest_cr2: 0,
            guest_cr3: 0,
            guest_cr4: 0,
        };
        let (npt_out, dev) = crate::svm_smp::run_smp_guest(crate::svm_smp::SmpRunArgs {
            reservation,
            pages,
            mem: Arc::clone(&mem_table),
            sparse_vm_id,
            npt_root_pa,
            entry_gpa,
            initial_rsi,
            initial_rsp,
            window,
            surface,
            direct_gpu,
            gpu_service_ctrl,
            storage_service: storage_service.map(|(service, _)| service),
            venus_grant,
            npt: dynamic_npt,
            devices: smp_dev,
            bsp_blk_ro,
            bsp_volume,
            asked_ns,
            snapshot_capture: smp_snapshot_capture,
            snapshot_restore: snapshot_restore.take(),
        })
        .await?;
        (
            display_inner_guard,
            dev.pci_rt,
            npt_out,
            dev.mmio_bus,
            dev.shutdown,
            // The AP pool preempts its guests. They have no budget.
            None,
            dev.exit_code,
            dev.exit_info1,
            dev.exit_info2,
            dev.guest_rax,
            dev.guest_rip,
            dev.guest_cr2,
            dev.guest_cr3,
            dev.guest_cr4,
            dev.total_exits,
            dev.io_exits,
            dev.msr_exits,
            dev.cpuid_exits,
            0,
            dev.intr_exits,
            dev.mmio_exits,
            dev.window_presents,
            dev.window_rejected,
            dev.window_w,
            dev.window_h,
            dev.window_rgba,
            0,
            0,
            0,
            0,
            0,
            dev.serial_out,
            dev.captured_snapshot_us,
        )
    } else {
        let single_snap_guard = if let Some(Window::Application(id, ..)) = window
            && let Some(cfg) = &smp_snapshot_capture
        {
            SINGLE_VCPU_SAVE_ORDER.open(cfg.copies);
            SINGLE_VCPU_SNAP_SURFACE.store(id.surface, Ordering::Release);
            SingleVcpuSnapGuard(id.surface)
        } else {
            SingleVcpuSnapGuard(0)
        };
        let single_snap_name = snapshot_capture.or_else(|| {
            smp_snapshot_capture
                .as_ref()
                .map(|c| cranos_runtime::vm_snapshot::cache_name(&c.app_key))
        });
        let mut state = Box::new(VmExecState {
            display_inner_guard,
            pci_rt,
            dynamic_npt,
            mmio_bus,
            local_venus_pump,
            pages,
            mem: Arc::clone(&mem_table),
            sparse_vm_id,
            window,
            surface,
            gpu_service_ctrl,
            direct_gpu,
            venus_grant,
            cooperative,
            timed: linux_gdt,
            input_events,
            regs: restored_regs,
            host_fx: XsaveState::reset_default(),
            guest_fx: restored_fx,
            host_xsave: probe_host_xsave_avx(),
            guest_xcr0: restored_xcr0,
            serial_out: Vec::new(),
            uart: restored_uart,
            apic_base: restored_apic_base,
            pit: restored_pit,
            halted: false,
            last_tick: now_tsc,
            pic_icw_step: restored_pic_icw_step,
            pic_has_icw4: restored_pic_has_icw4,
            pic_vec_base: restored_pic_vec_base,
            pic_imr: restored_pic_imr,
            next_device_irq: 0,
            slice_cycles: (crate::cpu::tsc_hz() / 250).max(1),
            tick_cycles: (crate::cpu::tsc_hz() / 1000).max(1),
            slice_start: now_tsc,
            yield_reason: YieldReason::None,
            budget: Budget::new(window, MAX_GUEST_TSC_CYCLES, max_exits),
            policy_epoch: 0,
            vmcb_clean_supported: probe().vmcb_clean,
            vmcb_clean: 0,
            halt_poll: cranos_runtime::vlapic::HaltPollState::new(
                crate::cpu::tsc_hz(),
                SERVICE_HALT_POLL_START_US,
                SERVICE_HALT_POLL_MAX_US,
            ),
            service_exits: [0; SERVICE_EXIT_STAT_COUNT],
            service_exit_batch: 0,
            total_exits: 0,
            io_exits: 0,
            msr_exits: 0,
            cpuid_exits: 0,
            pause_exits: 0,
            intr_exits: 0,
            mmio_exits: 0,
            shutdown: None,
            exhausted: None,
            window_presents: 0,
            last_nvenc_frames: 0,
            window_rejected: 0,
            window_w: 0,
            window_h: 0,
            window_rgba: Vec::new(),
            window_staging: Vec::new(),
            event_cursor: 0,
            exit_code: 0,
            exit_info1: 0,
            exit_info2: 0,
            snapshot_capture_name: single_snap_name,
            snapshot_app_cfg: smp_snapshot_capture,
            captured_snapshot_us: 0,
        });

        if let Some((_ap_apic_id, mut bsp_blk_file)) = dedicated_ap {
            AP_GPU_STOP.store(false, Ordering::Release);
            crate::gpu_bridge::set_service_dedicated_ap(true);
            let state_ptr = (&mut *state as *mut VmExecState<'_>) as *mut ();
            if unsafe { crate::smp::spawn_dedicated_ap(ap_svm_entry, state_ptr) }.is_none() {
                crate::gpu_bridge::set_service_dedicated_ap(false);
                return Err(String::from(
                    "failed to spawn dedicated AP for GPU-service VM",
                ));
            }
            // `ap_guard` is declared AFTER `state` so even if this future is cancelled at
            // `.await`, `DedicatedApGuard::drop` stops and joins the AP before `state`,
            // `pci_rt`, `dynamic_npt`, `iommu_guard`, or `ram` can drop.
            let ap_guard = DedicatedApGuard;
            while !crate::smp::is_dedicated_ap_done() {
                let batch_deadline = crate::cpu::now_nanos().saturating_add(2_000_000);
                while AP_GPU_BLK_CHANNEL.service_once(&mut bsp_blk_file) {
                    if crate::cpu::now_nanos() >= batch_deadline {
                        break;
                    }
                    // Catch immediate sequential block reads during boot without sleeping.
                    let wait_until = crate::cpu::now_nanos().saturating_add(150_000);
                    while !AP_GPU_BLK_CHANNEL.has_pending()
                        && !crate::smp::is_dedicated_ap_done()
                        && crate::cpu::now_nanos() < wait_until
                    {
                        core::hint::spin_loop();
                    }
                }
                crate::gpu_bridge::drain_pending_fb_updates();
                if crate::gpu_bridge::is_service_stopping() {
                    crate::smp::wake_dedicated_ap();
                }
                cranos_runtime::checkpoint().await;
            }
            drop(ap_guard);
            crate::gpu_bridge::drain_pending_fb_updates();
        } else {
            unsafe {
                let v = state.pages.vmcb_pa;
                let orig_efer = rdmsr(MSR_EFER);
                let orig_hsave = rdmsr(MSR_VM_HSAVE_PA);
                let mut memory = crate::guest_room::Watch::of(surface, sparse_vm_id);
                wrmsr(MSR_EFER, orig_efer | EFER_SVME);
                wrmsr(MSR_VM_HSAVE_PA, state.pages.hsave_pa);
                loop {
                    match state.run_one_exit(false, None) {
                        StepOutcome::Continue => {
                            if deadline_ns.is_some_and(|d| crate::cpu::now_nanos() >= d) {
                                timed_out = true;
                                break;
                            }
                            continue;
                        }
                        StepOutcome::Exit => break,
                        StepOutcome::Yield => {
                            if deadline_ns.is_some_and(|d| crate::cpu::now_nanos() >= d) {
                                timed_out = true;
                                break;
                            }
                            let elapsed =
                                core::arch::x86_64::_rdtsc().wrapping_sub(state.slice_start);
                            let idle_poll = state.yield_reason == YieldReason::Idle;
                            if !idle_poll {
                                crate::power::note_guest_activity(
                                    state.gpu_service_ctrl
                                        || state.direct_gpu
                                        || state.venus_grant.is_some(),
                                );
                            }
                            if state.gpu_service_ctrl
                                && crate::gpu_bridge::is_service_ready()
                                && !crate::gpu_bridge::is_service_stopping()
                            {
                                state.budget.renew_service(elapsed);
                            } else {
                                let (nvenc_active, nvenc_frames) = state
                                    .venus_grant
                                    .filter(|info| info.nvenc)
                                    .map_or((false, 0), |info| {
                                        crate::gpu_bridge::nvenc_budget_state(info.grant)
                                    });
                                let nvenc_progressed =
                                    nvenc_active && nvenc_frames > state.last_nvenc_frames;
                                if nvenc_progressed {
                                    state.last_nvenc_frames = nvenc_frames;
                                }
                                let has_output = state.window_presents != 0 || nvenc_active;
                                state.budget.suspend(
                                    elapsed,
                                    idle_poll || nvenc_progressed,
                                    has_output,
                                );
                            }
                            state.yield_reason = YieldReason::None;
                            // VMEXIT has already restored host FP state. Never suspend
                            // with the guest HSAVE page or SVME installed. Dropping the
                            // suspended future releases its arena via DisposableGuestRam.
                            wrmsr(MSR_VM_HSAVE_PA, orig_hsave);
                            wrmsr(MSR_EFER, orig_efer);
                            memory.look();
                            cranos_runtime::checkpoint().await;
                            if state.gpu_service_ctrl && crate::gpu_bridge::is_service_stopping() {
                                wrmsr(MSR_EFER, orig_efer | EFER_SVME);
                                wrmsr(MSR_VM_HSAVE_PA, state.pages.hsave_pa);
                                break;
                            }
                            wrmsr(MSR_EFER, orig_efer | EFER_SVME);
                            wrmsr(MSR_VM_HSAVE_PA, state.pages.hsave_pa);
                            // Other guests use the same ASID while this future sleeps.
                            // Flush before resuming with this guest's NPT root.
                            wr_u8(v, VMCB_TLB_CONTROL, 1);
                            let resumed = core::arch::x86_64::_rdtsc();
                            if state.mmio_bus.has_gpu_ctrl() {
                                let dyn_npt = &mut state.dynamic_npt;
                                let vmcb_clean = &mut state.vmcb_clean;
                                let mut ensure_ram = |gpa: u64, len: usize| {
                                    if let Some(npt) = dyn_npt.as_mut() {
                                        let _ = npt.ensure_ram_range_writable_with(
                                            gpa,
                                            len,
                                            || sparse_vm_id.and_then(mem::alloc_sparse_guest_frame),
                                            || {
                                                wr_u8(v, VMCB_TLB_CONTROL, 1);
                                                *vmcb_clean &= !VMCB_CLEAN_NP;
                                            },
                                        );
                                    }
                                };
                                let _ = state
                                    .mmio_bus
                                    .pump_gpu_ctrl_with_ram(&state.mem, &mut ensure_ram);
                            }
                            if let Some(npt) = state.dynamic_npt.as_mut()
                                && state.mmio_bus.venus_grant().is_some()
                            {
                                let _ = state.mmio_bus.pump_venus_completions(
                                    npt,
                                    || wr_u8(v, VMCB_TLB_CONTROL, 1),
                                    || sparse_vm_id.and_then(mem::alloc_sparse_guest_frame),
                                    &state.mem,
                                );
                            }
                            // Real 8259A PIC priority 0: deliver any overdue PIT timer tick before
                            // device IRQs so continuous GPU/control/audio traffic never starves hrtimers.
                            let _ = state.deliver_due_pit();
                            // Offer one coalesced timer tick on wake while respecting guest PIC,
                            // interrupt shadow, and any already pending device event.
                            if (idle_poll
                                && resumed.wrapping_sub(state.last_tick) >= state.tick_cycles
                                || state.mmio_bus.gpu_ctrl_irq_pending()
                                || state.mmio_bus.render_irq_pending())
                                && (rd_u64(v, VMCB_INT_SHADOW) & 1) == 0
                                && let Some(irq) = pending_device_irq(
                                    &state.mmio_bus,
                                    state.pic_imr,
                                    &mut state.next_device_irq,
                                )
                                .or_else(|| (!state.pit.configured()).then_some(0))
                            {
                                let _ = state.inject_pic_irq(irq);
                            }
                            state.slice_start = resumed;
                        }
                    }
                }
                wrmsr(MSR_VM_HSAVE_PA, orig_hsave);
                wrmsr(MSR_EFER, orig_efer);
            }
        }

        let guest_rax = unsafe { rd_u64(pages.vmcb_pa, SAVE_RAX) };
        let guest_rip = unsafe { rd_u64(pages.vmcb_pa, SAVE_RIP) };
        let guest_cr2 = unsafe { rd_u64(pages.vmcb_pa, SAVE_CR2) };
        let guest_cr3 = unsafe { rd_u64(pages.vmcb_pa, SAVE_CR3) };
        let guest_cr4 = unsafe { rd_u64(pages.vmcb_pa, SAVE_CR4) };
        drop(single_snap_guard);
        let st = *state;
        (
            st.display_inner_guard,
            st.pci_rt,
            st.dynamic_npt,
            st.mmio_bus,
            st.shutdown,
            st.exhausted,
            st.exit_code,
            st.exit_info1,
            st.exit_info2,
            guest_rax,
            guest_rip,
            guest_cr2,
            guest_cr3,
            guest_cr4,
            st.total_exits,
            st.io_exits,
            st.msr_exits,
            st.cpuid_exits,
            st.pause_exits,
            st.intr_exits,
            st.mmio_exits,
            st.window_presents,
            st.window_rejected,
            st.window_w,
            st.window_h,
            st.window_rgba,
            st.regs.r8,
            st.regs.r9,
            st.regs.r10,
            st.regs.r11,
            st.regs.r12,
            st.serial_out,
            st.captured_snapshot_us,
        )
    };

    // Re-suspend host BAR1 writes before PCI teardown and FLR.
    drop(display_inner_guard.take());
    let (pci_npt_syncs, pci_msix_traps, pci_msix_vector0) =
        if let (Some(pci), Some(npt)) = (pci_rt.as_mut(), dynamic_npt.as_mut()) {
            let stats = (
                pci.npt_sync_count(),
                pci.msix_trap_exits(),
                pci.msix_route(0, 0)
                    .filter(|r| r.enabled && !r.masked)
                    .map(|r| r.vector),
            );
            pci.teardown(npt, || unsafe { wr_u8(pages.vmcb_pa, VMCB_TLB_CONTROL, 1) });
            stats
        } else {
            (0, 0, None)
        };
    if let (Some(lease), Some(npt)) = (venus_lease.as_mut(), dynamic_npt.as_mut()) {
        lease.detach_with_npt(npt, || unsafe { wr_u8(pages.vmcb_pa, VMCB_TLB_CONTROL, 1) });
    }
    drop(pci_rt.take());
    let (cow_faults, demand_faults) = dynamic_npt.as_ref().map_or((0u64, 0u64), |npt| {
        (npt.cow_fault_count(), npt.demand_fault_count())
    });
    if let Some(ref snap) = restore_snap_keep {
        snap.record_cow_faults(cow_faults);
    }
    if use_demand_ram && let Some(ref npt) = dynamic_npt {
        let faults = npt.demand_fault_count();
        let reclaimed = mmio_bus.balloon_reclaimed_2m_chunks();
        if faults > 0 || reclaimed > 0 {
            let own = sparse_vm_id.map(mem::guest_frames).unwrap_or_default();
            // The measured values for the start and for the reserve of a guest come from this line.
            let picture = format_mib_opt_stack(own.at_picture.map(|frames| frames << 21));
            let growth = format_mib_opt_stack(own.growth_bytes());
            crate::kprintln!(
                "[guest-ram] sparse={} demand_faults={} faulted={}MiB cow_faults={} balloon_reclaimed={}MiB total={}MiB most={}MiB at_picture={} growth_after_picture={}",
                use_sparse_ram,
                faults,
                faults * 2,
                cow_faults,
                reclaimed * 2,
                ram_size >> 20,
                own.most * 2,
                picture.as_str(),
                growth.as_str(),
            );
        }
    }
    drop(dynamic_npt.take());
    let iommu_summary = iommu_guard.map(|guard| {
        let summary = guard
            .release_with_reset(cranos_runtime::iommu_domain::TeardownReset::FlrSupportedFuncs)
            .summary;
        crate::kprintln!(
            "[iommu] teardown flr_ok={} cmd_restored={} evts={} first_evt={:?} ram={:?}",
            summary.flr_ok,
            summary.cmd_restored,
            summary.evt_count,
            summary.first_evt,
            summary.ram_disposition,
        );
        summary
    });
    if let Some(outer) = display_outer_guard {
        let flr_ok = iommu_summary
            .as_ref()
            .is_none_or(|s| s.flr_ok && s.cmd_restored);
        outer.finish(flr_ok);
    }
    let contiguous_lease = ram.contiguous_lease().map(|(_, l)| l);
    // A failed drain can leave DMA active. Do not inspect even the first
    // pixel until the domain has returned this exact lease to CPU ownership.
    if let Some(lease) = contiguous_lease
        && !mem::vm_arena_accessible(lease)
    {
        return Err("guest RAM quarantined after DMA teardown".into());
    }
    let mut shared_px = [0u8; 4];
    unsafe {
        let _ = mem_table.read_bytes(SHARED_FB_GPA, &mut shared_px);
    }
    inspect_hook(&mem_table);
    drop(mem_table);
    drop(ram);
    drop(restore_snap_keep);
    drop(control_lease);
    if let Some(lease) = contiguous_lease
        && mem::vm_arena_reserved(lease)
    {
        return Err("guest RAM lease still reserved".into());
    }
    if mmio_bus.volume_failed() {
        return Err("Linux home write failed".into());
    }
    let (virtio_blk_reads, virtio_blk_writes_rejected, virtio_notifies) =
        mmio_bus.virtio_counters();

    PROBE_RUNS.fetch_add(1, Ordering::Relaxed);
    LAST_EXIT_CODE.store(exit_code, Ordering::Relaxed);
    LAST_GUEST_RAX.store(guest_rax, Ordering::Relaxed);

    Ok(GuestRunResult {
        shutdown,
        exhausted,
        exit_code,
        exit_info1,
        exit_info2,
        guest_rax,
        guest_rip,
        guest_cr2,
        guest_cr3,
        guest_cr4,
        total_exits,
        io_exits,
        msr_exits,
        cpuid_exits,
        pause_exits,
        intr_exits,
        mmio_exits,
        pci_npt_syncs,
        pci_msix_traps,
        pci_msix_vector0,
        iommu_summary,
        virtio_status: mmio_bus.virtio_status(),
        virtio_console_out: mmio_bus.console_out().to_vec(),
        virtio_blk_reads,
        virtio_blk_writes_rejected,
        virtio_notifies,
        window_presents,
        window_rejected,
        window_w,
        window_h,
        window_rgba,
        guest_r8,
        guest_r9,
        guest_r10,
        guest_r11,
        guest_r12,
        serial_out,
        shared_px,
        arena_bytes_during,
        timed_out,
        cow_faults,
        demand_faults,
        fork_us,
        captured_snapshot_us,
    })
}

/// Structured result of booting a candidate CranOS higher-half kernel ELF inside an isolated
/// disposable AMD SVM test guest before physical Slot B staging.
#[derive(Clone, Debug)]
pub struct CandidateKernelGuestReport {
    pub passed: bool,
    pub marker_seen: bool,
    pub exit_code: u64,
    pub guest_rax: u64,
    pub guest_rip: u64,
    pub total_exits: u32,
    pub elapsed_ms: u64,
    pub mem_mib: usize,
    pub arena_reclaimed: bool,
    pub serial: String,
    pub failure_reason: Option<String>,
}

/// Executes a validated candidate CranOS kernel ELF (`x86_64-cranos` higher-half ABI) inside a
/// disposable AMD SVM test guest with synthetic `BootInfo`, guarded 1 MiB stack, emulated COM1,
/// cooperative yielding, hard timeout, and guaranteed 100% guest RAM reclaim.
pub async fn run_candidate_kernel_guest(
    elf: &[u8],
    timeout_ms: u64,
    max_exits: u32,
) -> Result<CandidateKernelGuestReport, String> {
    let plan = cranos_runtime::kernel_guest::plan_candidate_kernel(elf).map_err(String::from)?;
    let _caps = require_svm_caps()?;
    let baseline = mem::vm_arena_used_bytes();
    let t0_ns = crate::cpu::now_nanos();
    let deadline_ns = t0_ns.saturating_add(timeout_ms.clamp(100, 30_000).saturating_mul(1_000_000));
    let mut setup_err: Option<&'static str> = None;

    let plan_ref = &plan;
    let setup_err_ref = &mut setup_err;
    let run_res = unsafe {
        run_guest_sliced(
            GuestLaunch {
                mem_mib: plan.mem_mib,
                load_gpa: 0x8000,
                entry_gpa: plan.entry_va,
                initial_rdi: plan.boot_info_gpa,
                initial_rsi: 0,
                initial_rsp: plan.stack_top_va,
                linux_gdt: false,
                image: &[],
                input_events: &[],
                blk_ro: crate::svm_mmio::BlkBacking::Slice(&[]),
                blk_rw: crate::svm_mmio::BlkBacking::Slice(&[]),
                console_rx: &[],
                max_exits: max_exits.clamp(64, 500_000),
                deadline_ns: Some(deadline_ns),
                gpu_iommu: None,
                pci_passthrough: None,
                gpu_service_ctrl: false,
                direct_gpu: false,
                dedicated_ap: None,
                smp_vcpus: None,
                venus_lease: None,
                local_venus: None,
            },
            move |gbase, ram_bytes| {
                let ram = core::slice::from_raw_parts_mut(gbase as *mut u8, ram_bytes);
                if let Err(err) =
                    cranos_runtime::kernel_guest::populate_guest_memory(plan_ref, elf, ram)
                {
                    *setup_err_ref = Some(err);
                }
            },
            |_, _| {},
            true,
            None,
        )
        .await
    };
    let elapsed_ms = crate::cpu::now_nanos().saturating_sub(t0_ns) / 1_000_000;
    let arena_reclaimed = mem::vm_arena_used_bytes() == baseline;

    if let Some(err) = setup_err {
        return Err(String::from(err));
    }
    let r = run_res?;
    let serial = String::from_utf8_lossy(&r.serial_out).into_owned();
    let hit_limit = r.timed_out || r.total_exits >= max_exits.clamp(64, 500_000);
    let verdict = cranos_runtime::kernel_guest::evaluate_candidate_exit(
        r.exit_code,
        r.guest_rax,
        &serial,
        hit_limit,
        arena_reclaimed,
    );
    let (passed, marker_seen, failure_reason) = match verdict {
        cranos_runtime::kernel_guest::CandidateGuestVerdict::Passed { marker_seen } => {
            (true, marker_seen, None)
        }
        cranos_runtime::kernel_guest::CandidateGuestVerdict::Failed { reason } => (
            false,
            serial.contains("[CANDIDATE_GUEST_OK]"),
            Some(format_candidate_failure_reason(
                reason,
                r.timed_out,
                elapsed_ms,
                r.exit_code,
                r.guest_rax,
                r.guest_rip,
            )),
        ),
    };
    Ok(CandidateKernelGuestReport {
        passed,
        marker_seen,
        exit_code: r.exit_code,
        guest_rax: r.guest_rax,
        guest_rip: r.guest_rip,
        total_exits: r.total_exits,
        elapsed_ms,
        mem_mib: plan.mem_mib,
        arena_reclaimed,
        serial,
        failure_reason,
    })
}

/// Direct-boots a 64-bit long-mode guest binary inside a disposable upper-arena RAM slice
/// with 4-level identity guest paging, 4-level AMD `NPT`, and full `IOPM`/`MSRPM` isolation.
/// All guest RAM is automatically reclaimed before returning.
pub fn run_guest_64(
    mem_mib: usize,
    load_gpa: u64,
    entry_gpa: u64,
    initial_rsi: u64,
    image: &[u8],
    max_exits: u32,
) -> Result<GuestRunResult, String> {
    unsafe {
        run_guest_64_ex(
            GuestLaunch {
                mem_mib,
                load_gpa,
                entry_gpa,
                initial_rdi: 0,
                initial_rsi,
                initial_rsp: 0x000F_F000,
                linux_gdt: false,
                image,
                input_events: &[],
                blk_ro: crate::svm_mmio::BlkBacking::Slice(&[]),
                blk_rw: crate::svm_mmio::BlkBacking::Slice(&[]),
                console_rx: &[],
                max_exits,
                deadline_ns: None,
                gpu_iommu: None,
                pci_passthrough: None,
                gpu_service_ctrl: false,
                direct_gpu: false,
                dedicated_ap: None,
                smp_vcpus: None,
                venus_lease: None,
                local_venus: None,
            },
            |_, _| {},
            |_, _| {},
        )
    }
}

/// The graphics card of a test guest.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum TestCard {
    None,
    Given,
    /// The guest can reset the card, for the test of a driver that must survive the loss of its card.
    WithReset,
}

/// Direct-boots a Linux x86-64 `bzImage` (with optional initramfs `initrd_path`) read-only
/// from ext4 into `startup_64` (`0x0100_0200`) inside a disposable upper-arena AMD `SVM`
/// micro-VM, captures `COM1` early console output, and reclaims 100% of guest RAM on return.
#[expect(
    clippy::too_many_arguments,
    reason = "public kernel entry called from net.rs, tools.rs, and card_test.rs"
)]
pub fn boot_linux_bzimage_from_ext4(
    path: &str,
    initrd_path: Option<&str>,
    blk_path: Option<&str>,
    mem_mib: usize,
    max_exits: u32,
    cmdline: Option<&str>,
    card: TestCard,
    max_seconds: Option<u64>,
) -> Result<String, String> {
    let gpu_passthrough = card != TestCard::None;
    let baseline = mem::vm_arena_used_bytes();
    const MAX_BLK_BYTES: usize = 64 * 1024 * 1024;
    let _caps = require_svm_caps()?;
    let iommu_info = if gpu_passthrough {
        // The test of the card comes after the end of all programs. Their copies are still in memory.
        let is_idle = card == TestCard::WithReset || mem::vm_arena_used_bytes() == 0;
        if crate::iommu::is_quarantined() || !is_idle {
            return Err("GPU handoff requires an available domain and idle guests".into());
        }
        let info = crate::iommu::probe_ivrs()?;
        crate::nvgpu_qwen4::unload_active();
        let _ = crate::nvgpu::unload_gsp()?;
        crate::vram_arbiter::reset_gop_scratch();
        #[cfg(feature = "wgpu-custom")]
        crate::wgpu_custom::reset_gr_fault();
        Some(info)
    } else {
        None
    };
    let read_vm_file = |p: &str, max: usize| -> Result<Vec<u8>, String> {
        if let Some(esp_rel) = p.strip_prefix("esp:").or_else(|| p.strip_prefix("esp0:")) {
            crate::fat32::read_file(esp_rel, max).map_err(|e| format_fs_read_err("fat32", p, e))
        } else if p.contains(':') {
            crate::ext4::read_file_all(p, max)
        } else {
            crate::fat32::read_file(p, max).map_err(|e| format_fs_read_err("fat32", p, e))
        }
    };
    let bzimage = if path == guest_kernel::OWN {
        own_kernel()?
    } else {
        KernelImage::Read(alloc::sync::Arc::new(read_vm_file(
            path,
            MAX_BZIMAGE_BYTES,
        )?))
    };
    let initrd = match initrd_path {
        Some(p) if !p.is_empty() => read_vm_file(p, MAX_INITRD_BYTES)?,
        _ => Vec::new(),
    };
    let fat_blk;
    let blk_backing = match blk_path {
        Some(p) if !p.is_empty() && p.contains(':') => {
            let f = crate::svm_mmio::GuestDiskFile::open(p)?;
            crate::svm_mmio::BlkBacking::File(f)
        }
        Some(p) if !p.is_empty() => {
            fat_blk = crate::fat32::read_file(p, MAX_BLK_BYTES)
                .map_err(|e| format_fs_read_err("fat32", p, e))?;
            crate::svm_mmio::BlkBacking::Slice(&fat_blk)
        }
        _ => crate::svm_mmio::BlkBacking::Slice(&[]),
    };
    let blk_bytes = blk_backing.len();
    if bzimage.len() < 0x1000 || &bzimage[0x202..0x206] != b"HdrS" {
        return Err(String::from(
            "invalid Linux bzImage (missing HdrS signature at 0x202)",
        ));
    }
    let setup_sects = if bzimage[0x1F1] == 0 {
        4
    } else {
        bzimage[0x1F1] as usize
    };
    let boot_proto = u16::from_le_bytes([bzimage[0x206], bzimage[0x207]]);
    let initrd_addr_max = u32::from_le_bytes([
        bzimage[0x22C],
        bzimage[0x22D],
        bzimage[0x22E],
        bzimage[0x22F],
    ]) as u64;
    let payload_off = (setup_sects + 1) * 512;
    if payload_off + 0x200 >= bzimage.len() {
        return Err(String::from(
            "truncated Linux bzImage protected-mode payload",
        ));
    }
    let payload = &bzimage[payload_off..];
    let min_mib = ((0x0400_0000usize + initrd.len()) >> 20).max(128);
    let mem_mib = mem_mib.clamp(min_mib, 2048);
    let max_exits = max_exits.clamp(64, 4_000_000);
    let given = cmdline.unwrap_or(if gpu_passthrough {
        GPU_SERVICE_LINUX_CMDLINE
    } else {
        DEFAULT_LINUX_CMDLINE
    });
    let command_line = guest_kernel::command_line(path, given)?;
    let cmd = command_line.as_bytes();
    const BOOT_PARAMS_GPA: u64 = 0x0001_0000;
    const CMDLINE_GPA: u64 = 0x0002_0000;
    const LOAD_GPA: u64 = 0x0100_0000;

    let passthrough_funcs = match iommu_info.as_ref() {
        Some(info) => Some(cranos_runtime::iommu_domain::primary_flr_passthrough_funcs(
            &info.gpu_funcs,
        )?),
        None => None,
    };
    let mut placed_initrd_gpa = 0u64;
    let hdr_copy_end = (0x202usize + bzimage[0x201] as usize)
        .clamp(0x268, 0x290)
        .min(bzimage.len());
    let hdr_slice = &bzimage[0x1F1..hdr_copy_end];
    let res = unsafe {
        run_guest_64_ex(
            GuestLaunch {
                mem_mib,
                load_gpa: LOAD_GPA,
                entry_gpa: LOAD_GPA + 0x200,
                initial_rdi: 0,
                initial_rsi: BOOT_PARAMS_GPA,
                initial_rsp: 0x0009_0000,
                linux_gdt: true,
                image: payload,
                input_events: &[],
                blk_ro: blk_backing,
                blk_rw: crate::svm_mmio::BlkBacking::Slice(&[]),
                console_rx: &[],
                max_exits,
                deadline_ns: max_seconds
                    .map(|s| crate::cpu::now_nanos() + s.min(3600) * 1_000_000_000),
                gpu_iommu: iommu_info.as_ref(),
                pci_passthrough: passthrough_funcs
                    .as_deref()
                    .map(if card == TestCard::WithReset {
                        PciPassthroughMode::BareMetalWithReset
                    } else {
                        PciPassthroughMode::BareMetal
                    }),
                gpu_service_ctrl: false,
                direct_gpu: false,
                dedicated_ap: None,
                smp_vcpus: None,
                venus_lease: None,
                local_venus: None,
            },
            |gbase, ram_bytes| {
                core::ptr::write_bytes((gbase + BOOT_PARAMS_GPA) as *mut u8, 0, 4096);
                core::ptr::copy_nonoverlapping(
                    hdr_slice.as_ptr(),
                    (gbase + BOOT_PARAMS_GPA + 0x1F1) as *mut u8,
                    hdr_slice.len(),
                );
                wr_u8(gbase + BOOT_PARAMS_GPA, 0x210, 0xFF); // type_of_loader = undefined
                let lf = core::ptr::read_volatile((gbase + BOOT_PARAMS_GPA + 0x211) as *const u8);
                wr_u8(gbase + BOOT_PARAMS_GPA, 0x211, lf | 0x80); // CAN_USE_HEAP
                wr_u16(gbase + BOOT_PARAMS_GPA, 0x224, 0xFE00); // heap_end_ptr
                wr_u32(gbase + BOOT_PARAMS_GPA, 0x228, CMDLINE_GPA as u32);
                if !initrd.is_empty() {
                    let cap =
                        GuestRamLayout::new(ram_bytes)
                            .low_bytes()
                            .min(if initrd_addr_max != 0 {
                                initrd_addr_max + 1
                            } else {
                                0x37FF_FFFF
                            });
                    let gpa = cap.saturating_sub(initrd.len() as u64) & !0xFFFu64;
                    if gpa > LOAD_GPA + payload.len() as u64 {
                        core::ptr::copy_nonoverlapping(
                            initrd.as_ptr(),
                            (gbase + gpa) as *mut u8,
                            initrd.len(),
                        );
                        wr_u32(gbase + BOOT_PARAMS_GPA, 0x218, gpa as u32);
                        wr_u32(gbase + BOOT_PARAMS_GPA, 0x21C, initrd.len() as u32);
                        wr_u32(gbase + BOOT_PARAMS_GPA, 0x0C0, (gpa >> 32) as u32);
                        wr_u32(
                            gbase + BOOT_PARAMS_GPA,
                            0x0C4,
                            (initrd.len() as u64 >> 32) as u32,
                        );
                        placed_initrd_gpa = gpa;
                    }
                }
                let lin = GuestMemTable::linear(gbase, ram_bytes);
                write_linux_e820(&lin, BOOT_PARAMS_GPA, gpu_passthrough);
                let clen = cmd.len().min(1023);
                core::ptr::copy_nonoverlapping(
                    cmd.as_ptr(),
                    (gbase + CMDLINE_GPA) as *mut u8,
                    clen,
                );
                wr_u8(gbase + CMDLINE_GPA, clen, 0);
            },
            |_, _| {},
        )?
    };
    let arena_bytes_after = mem::vm_arena_used_bytes();
    let ok = !res.serial_out.is_empty()
        && arena_bytes_after == baseline
        && (initrd.is_empty() || placed_initrd_gpa != 0);
    let (iommu_flr_ok, iommu_cmd_restored, iommu_evt_count, iommu_first_evt) =
        match res.iommu_summary.as_ref() {
            Some(s) => (s.flr_ok, s.cmd_restored, s.evt_count, s.first_evt),
            None => (false, false, 0, None),
        };
    let mut out = String::with_capacity(1024 + res.serial_out.len().min(6144));
    write_boot_linux_json_into(
        &mut out,
        &BootLinuxJsonView {
            ok,
            path,
            bzimage_bytes: bzimage.len(),
            initrd_bytes: initrd.len(),
            initrd_gpa: placed_initrd_gpa,
            blk_bytes: blk_bytes as usize,
            blk_reads: u64::from(res.virtio_blk_reads),
            gpu_passthrough,
            iommu_flr_ok,
            iommu_cmd_restored,
            iommu_evt_count: u64::from(iommu_evt_count),
            iommu_first_evt,
            payload_bytes: payload.len(),
            setup_sects,
            boot_protocol: boot_proto,
            mem_mib: res.arena_bytes_during >> 20,
            exit_code: res.exit_code,
            exit_info1: res.exit_info1,
            exit_info2: res.exit_info2,
            guest_rip: res.guest_rip,
            guest_cr2: res.guest_cr2,
            guest_cr3: res.guest_cr3,
            guest_cr4: res.guest_cr4,
            total_exits: u64::from(res.total_exits),
            io_exits: u64::from(res.io_exits),
            msr_exits: u64::from(res.msr_exits),
            cpuid_exits: u64::from(res.cpuid_exits),
            pause_exits: u64::from(res.pause_exits),
            intr_exits: u64::from(res.intr_exits),
            mmio_exits: u64::from(res.mmio_exits),
            virtio_notifies: u64::from(res.virtio_notifies),
            window_presents: u64::from(res.window_presents),
            window_rejected: u64::from(res.window_rejected),
            window_w: res.window_w,
            window_h: res.window_h,
            window_corner: [
                res.window_rgba.first().copied().unwrap_or(0),
                res.window_rgba.get(1).copied().unwrap_or(0),
                res.window_rgba.get(2).copied().unwrap_or(0),
                res.window_rgba.get(3).copied().unwrap_or(0),
            ],
            window_fnv1a64: if res.window_rgba.is_empty() {
                0u64
            } else {
                crate::nvgpu_3d::fnv1a64(&res.window_rgba)
            },
            serial_out: &res.serial_out,
            arena_bytes_after,
        },
    );
    Ok(out)
}

fn pack_crws_disk(files: &[(&str, &[u8])], disk: &mut [u8]) -> Result<(), String> {
    cranos_runtime::builder::pack_workspace_into(files, disk)
        .map(|_| ())
        .map_err(String::from)
}

#[allow(clippy::too_many_arguments)]
#[cfg(feature = "wgpu-custom")]
pub fn exec_workspace_in_linux_vm_with_volumes(
    kernel_path: &str,
    initrd_path: &str,
    blk_ro_path: Option<&str>,
    mem_mib: usize,
    disk_mib: usize,
    max_exits: u32,
    files: &[(&str, &[u8])],
    builder_cache: Option<crate::builder_volumes::BuilderScratchDisk>,
    builder_toolchain: Option<crate::svm_mmio::GuestDiskFile>,
) -> Result<VmExecOutput, String> {
    crate::input::clear_live_cancel();
    cranos_runtime::drive(
        workspace_job_with_volumes(
            kernel_path,
            initrd_path,
            blk_ro_path,
            mem_mib,
            disk_mib,
            max_exits,
            files,
            None,
            builder_cache,
            builder_toolchain,
        ),
        || {
            crate::fb::pump_live_without_net();
            crate::input::poll_serial();
            if crate::input::take_live_cancel() {
                Err(Err(String::from("workspace cancelled")))
            } else {
                Ok(())
            }
        },
    )
}

/// Boots a disposable AMD `SVM` Linux micro-VM with a read-write `CRWS0001` workspace block disk
/// at `0xD000_2000` (IRQ 6), passes `files` into `/work`, executes `/work/.cmd.sh`, collects
/// files written to `/work/out`, and reclaims 100% of guest RAM on return.
#[allow(dead_code)]
pub fn exec_workspace_in_linux_vm(
    kernel_path: &str,
    initrd_path: &str,
    blk_ro_path: Option<&str>,
    mem_mib: usize,
    disk_mib: usize,
    max_exits: u32,
    files: &[(&str, &[u8])],
) -> Result<VmExecOutput, String> {
    crate::input::clear_live_cancel();
    cranos_runtime::drive(
        workspace_job(
            kernel_path,
            initrd_path,
            blk_ro_path,
            mem_mib,
            disk_mib,
            max_exits,
            files,
            None,
        ),
        || {
            crate::fb::pump_live_without_net();
            crate::input::poll_serial();
            if crate::input::take_live_cancel() {
                Err(Err(String::from("workspace cancelled")))
            } else {
                Ok(())
            }
        },
    )
}

/// The catalog supplies the only launch parameters. The temporary disk has
/// no host inputs unless an explicit single-file intent handoff is supplied.
/// Only an explicit volume grant outlives a session.
/// What a program opens when it starts.
pub enum OpenHandoff {
    /// Legacy copied file injected into `CRWS0001` (`open/<name>`).
    CopiedFile(String, Vec<u8>),
    /// Zero-copy live VFS capability grant mounted at `/grants/1/<name>`.
    LiveGrant(crate::vfs_ro::PendingGrant),
    /// The address of a page or a mail.
    Link(String),
}

pub async fn run_installed_with_handoff(
    target: &cranos_runtime::linux_app::Entry,
    id: cranos_runtime::surface::Binding,
    handoff: Option<&OpenHandoff>,
) -> Result<(), String> {
    run_installed_with_handoff_mode(target, id, handoff, false).await
}

pub async fn run_installed_with_handoff_mode(
    target: &cranos_runtime::linux_app::Entry,
    id: cranos_runtime::surface::Binding,
    handoff: Option<&OpenHandoff>,
    ephemeral: bool,
) -> Result<(), String> {
    let asked_ns = crate::cpu::now_nanos();
    if !crate::smp::lapic_timer_ready() {
        return Err("Linux applications need the host preemption timer".into());
    }
    crate::vm_snapshot_store::opened().await;
    if !crate::boot_trace::snapshot_store_recorded() && crate::vm_snapshot_store::is_open() {
        crate::boot_trace::record_snapshot_store_ready();
    }
    let app_key = crate::session_end::memory_name(target);
    let hidden = crate::live_window::is_hidden(id.surface);
    let in_ram = || {
        crate::vm_snapshot_host::get_snapshot(&cranos_runtime::vm_snapshot::cache_name(&app_key))
            .is_some()
    };
    if !ephemeral && target.keep_memory && !in_ram() {
        let key = crate::vm_snapshot_store::key_comes(&app_key).await;
        key.inspect_err(|why| crate::old_memory::start_waits(target, &app_key, why))?;
    }
    // The guest continues with its own copy or with a clone of the common system. A copy on the disk
    // needs its place in the memory first.
    let goes_on = !ephemeral && target.keep_memory && crate::vm_snapshot_host::has_copy(&app_key);
    let copy = if goes_on {
        app_key.as_str()
    } else {
        cranos_runtime::linux_base::KEY
    };
    let start = guest_room::LINUX_START + crate::vm_snapshot_host::bytes_on_disk(copy);
    let need = guest_room::Need {
        start,
        ..guest_room::Need::LINUX
    };
    // A refusal comes here, before this start changes anything.
    let room = crate::guest_room::claim(id.instance, need, &[copy], !hidden).await?;
    let _audio = if target.audio {
        Some(crate::hda::stream::Guest::open(id).ok_or("Audio output unavailable")?)
    } else if target.vrbus {
        // Auto-started `/mnt/vr_audio --speakers` streams container PCM into the Audio Hub even
        // when the desktop `+audio` toggle wasn't explicitly added to a VR entry.
        crate::hda::stream::Guest::open(id)
    } else {
        None
    };
    let initial_grant = match handoff {
        Some(OpenHandoff::LiveGrant(grant)) => Some(grant.clone()),
        _ => None,
    };
    let _vr_guest_guard = ActiveVrGuestGuard::new(target.vrbus);
    let disk_path_check = target.disk();
    // A silent disk ends the start with its name. Programs of the other disks go on.
    for path in [Some(disk_path_check.as_str()), target.home_dir.as_deref()]
        .into_iter()
        .flatten()
    {
        if let Some((vol, _)) = cranos_runtime::vfs_bridge::parse_host_path(path)
            .ok()
            .and_then(|path| path.service_path())
        {
            crate::storage_bridge::disk_answers(&vol).await?;
        }
    }
    let needs_storage_image = !disk_path_check.is_empty()
        && read_later(|| crate::ext4::OpenFile::open(&disk_path_check).is_err()).await;
    let needs_storage_rw = target.writes_to_folders();
    if needs_storage_rw || needs_storage_image {
        let storage_ready = crate::storage_bridge::ensure_service_ready().await;
        if needs_storage_image {
            let error = storage_ready.as_ref().err().map(String::as_str);
            read_later(|| crate::svm_mmio::GuestDiskFile::open_checked(&disk_path_check, error))
                .await?;
        }
        if needs_storage_rw {
            storage_ready?;
        }
    }
    let mut mount_svc_path = String::new();
    for m in &target.mounts {
        if m.mode == cranos_runtime::vfs_bridge::MountMode::ReadWrite
            && let Ok(parsed) = cranos_runtime::vfs_bridge::parse_host_path(&m.host_path)
            && let Some((vol, rel)) = parsed.service_path()
            && crate::storage_bridge::active_service_vol(&vol).is_some_and(|(_, rw)| rw)
        {
            mount_svc_path.clear();
            write_vol_rel_path_into(&mut mount_svc_path, &vol, &rel);
            let _ = crate::storage_bridge::ensure_dir_all(&vol, &mount_svc_path).await;
        }
    }
    if !hidden {
        crate::prepare::make_way(target, &app_key).await;
    }
    let mut home_folder = None;
    let mut home_number = None;
    let dir_home_target = if let Some(ref home_path) = target.home_dir {
        let parsed = cranos_runtime::vfs_bridge::parse_host_path(home_path)
            .map_err(|_| format_joined_3("invalid native home directory '", home_path, "'"))?;
        let Some((vol, rel)) = parsed.service_path() else {
            return Err(format_joined_3(
                "native home directory '",
                home_path,
                "' is not on a physical filesystem",
            ));
        };
        let Some((_, true)) = crate::storage_bridge::active_service_vol(&vol) else {
            return Err(crate::storage_bridge::why_read_only(&vol));
        };
        let svc_path = format_vol_rel_path(&vol, &rel);
        let folder = Folder {
            vol,
            path: svc_path,
        };
        crate::vm_snapshot_store::opened().await;
        if !crate::boot_trace::snapshot_store_recorded() && crate::vm_snapshot_store::is_open() {
            crate::boot_trace::record_snapshot_store_ready();
        }
        // A program that keeps no memory has no old one to miss.
        home_number = Some(match target.keep_memory {
            true => crate::home_mark::start(&app_key, &folder, &target.label).await,
            false => 0,
        });
        crate::storage_bridge::ensure_dir_all(&folder.vol, &folder.path).await?;
        home_folder = Some(folder);
        Some(parsed)
    } else {
        None
    };
    let _home_mark = home_folder
        .as_ref()
        .map(|folder| crate::home_mark::Lease::open(id, folder.clone()));
    let (_vfs_ro, initial_grant_path) = if target.vfs_ro
        || target.allow_grants
        || dir_home_target.is_some()
        || !target.mounts.is_empty()
        || initial_grant.is_some()
    {
        let (lease, path) = crate::vfs_ro::Lease::open_scoped_with_home(
            id,
            target.vfs_ro,
            target.allow_grants,
            dir_home_target,
            target.mounts.clone(),
            initial_grant,
        )?;
        (Some(lease), path)
    } else {
        (None, None)
    };
    let _usb_net = if target.vr_grant.is_some() {
        crate::net::usb::Lease::open(id).ok()
    } else {
        None
    };
    let _network = if target.web || target.vr_grant.is_some() {
        match crate::net::guest::Lease::open_with_grants(
            id,
            target.web,
            target.extra,
            target.vr_grant,
        ) {
            Ok(lease) => Some(lease),
            Err(_) if !target.web && _usb_net.is_some() && crate::net::usb::is_attached() => None,
            Err(err) => return Err(err),
        }
    } else {
        None
    };
    let direct_gpu_lease = if target.render == Some(cranos_runtime::render::Backend::DirectGpu) {
        crate::gpu_bridge::leave_direct_gpu().await;
        Some(crate::gpu_bridge::acquire_direct_gpu(id)?)
    } else {
        None
    };
    let direct_gpu_hw = if direct_gpu_lease.is_some() {
        if crate::iommu::is_quarantined() {
            return Err(String::from(
                "AMD-Vi GPU domain is quarantined until reboot",
            ));
        }
        let info = crate::iommu::probe_ivrs()?;
        await_gsp_init_idle().await;
        let was_native = crate::nvgpu::is_ready();
        let t_unload = crate::cpu::now_nanos();
        crate::nvgpu_qwen4::unload_active();
        let _ = crate::nvgpu::unload_gsp()?;
        if was_native {
            let unload_ms = crate::cpu::now_nanos().saturating_sub(t_unload) / 1_000_000;
            crate::kprintln!(
                "[gpu-handoff] target=direct native_gsp_unload_ms={}",
                unload_ms
            );
        }
        crate::vram_arbiter::reset_gop_scratch();
        #[cfg(feature = "wgpu-custom")]
        crate::wgpu_custom::reset_gr_fault();
        let funcs = cranos_runtime::iommu_domain::primary_flr_passthrough_funcs(&info.gpu_funcs)?;
        Some((info, funcs))
    } else {
        None
    };
    let wants_card = target.render == Some(cranos_runtime::render::Backend::Venus);
    let container = (target.keep_memory && !ephemeral).then_some(app_key.as_str());
    let new_card = || {
        crate::gpu_bridge::acquire_venus_client(
            id,
            container,
            1280,
            720,
            target.nvenc,
            target.vrbus,
        )
    };
    // The program can have its own card from the last time. A Temporary start leaves it to the saved one.
    let mut venus_lease =
        if wants_card && (ephemeral || !crate::gpu_bridge::parking::waits_for(&app_key)) {
            Some(new_card().await?)
        } else {
            None
        };
    let is_gpu_heavy = wants_card || direct_gpu_lease.is_some();
    let (_, arena_cap) = crate::mem::model_arena_cap_range();
    let avail_aps = crate::smp::guest_aps();
    let desired_vcpus = if target.vcpus == 0 && target.vrbus {
        // VR game containers (Wine + DXVK + OpenXR + NVENC) benefit directly from full SMP
        // concurrency (clamped to MAX_VM_VCPUS = 8 by auto_guest_resources).
        cranos_runtime::mp_table::MAX_VM_VCPUS as u8
    } else {
        target.vcpus as u8
    };
    let sized = cranos_runtime::frame_pool::auto_guest_resources(
        arena_cap,
        avail_aps,
        is_gpu_heavy,
        target.memory_mib,
        desired_vcpus,
    );
    let guest_kernel = if direct_gpu_hw.is_none() {
        guest_kernel::OWN
    } else {
        GRAPHICS_KERNEL_PATH
    };
    let prior = (sized.virtual_ram_mib, sized.vcpus);
    let layout = crate::tools::template_size();
    // Every new clone has the CPU topology and physical address map of the same system.
    let common = guest_kernel == guest_kernel::OWN && !GUEST_TOOLS.is_empty() && layout.1 >= 2;
    let (guest_mem_mib, requested_vcpus) = if common { layout } else { prior };
    let clone_mem = common.then(|| {
        cranos_runtime::linux_base::resolve_clone_memory_limit(target.memory_mib, guest_mem_mib)
    });
    let open_path_arg = match (&initial_grant_path, &handoff) {
        (Some(p), _) => Some(p.as_str()),
        (None, Some(OpenHandoff::CopiedFile(rel, _))) => Some(rel.as_str()),
        (None, Some(OpenHandoff::Link(address))) => Some(address.as_str()),
        _ => None,
    };
    let disk_mib = if let Some(OpenHandoff::CopiedFile(_, bytes)) = handoff {
        if bytes.len() > cranos_runtime::intent::MAX_INTENT_FILE_BYTES {
            return Err(format_mib_limit_err(
                "open file exceeds ",
                cranos_runtime::intent::MAX_INTENT_FILE_BYTES >> 20,
                " MiB container handoff limit",
            ));
        }
        (bytes.len() >> 20).saturating_add(4).clamp(8, 72)
    } else {
        8
    };
    // An ephemeral Temporary session of a persistent-home app must never delete or overwrite
    // the Saved session's kept memory on Quit or close.
    let _kept_memory =
        (!ephemeral).then(|| crate::session_end::KeptMemory::new(id.surface, &app_key));
    #[cfg(feature = "wgpu-custom")]
    let _shader_surface_guard = crate::wgpu_custom::SurfaceShaderGuard(id.surface);
    let (mut opened_blk_ro, snapshot_image) = if direct_gpu_hw.is_none() {
        read_later(|| {
            let mut file = crate::svm_mmio::GuestDiskFile::open(&target.disk()).ok();
            let image = file.as_mut().and_then(|file| file.snapshot_image());
            (file, image)
        })
        .await
    } else {
        (None, None)
    };
    // The proof that nobody changed the home since the copy of the memory. 0 never proves it.
    let home_proof = if let Some(home_id) = target.home {
        Some(
            crate::guest_volume::ready(home_id)
                .await?
                .read_fingerprint()
                .await
                .unwrap_or(0),
        )
    } else {
        home_number
    };
    let is_zygote = target.program() == "zygote";
    let is_group = is_zygote && crate::zygote_bridge::has_own_programs(id);
    let saves = !is_zygote || is_group;
    // Mount grants can change between launches. A Temporary start of a program with a saved home always
    // starts new and never replaces the saved state. The memory of a program with the switch off never
    // becomes a copy. A copy of one processor has no table of the programs of a group.
    let allow_app_snap = !ephemeral
        && target.mounts.is_empty()
        && target.keep_memory
        && (!is_zygote || is_group && requested_vcpus >= 2);
    crate::vm_snapshot_host::make_room(&[copy], room.room).await;
    // A kept program continues with the size that it has, unless its guest gets another chosen size.
    let kept = |(mem_mib, vcpus), is_common| {
        (
            cranos_runtime::vm_snapshot::kept_size(target.memory_mib, mem_mib, is_common),
            vcpus,
        )
    };
    let (size, before) = (
        kept((guest_mem_mib, requested_vcpus), common),
        kept(prior, false),
    );
    let app_snap_candidate = if allow_app_snap && let Some(image) = snapshot_image {
        crate::vm_snapshot_host::load_or_get_app_snapshot_checked(
            &app_key,
            image,
            home_proof,
            size.0,
            size.1,
            (before != size).then_some(before),
        )
        .await
        .filter(|snap| {
            snap.manifest.platform.as_ref().is_some_and(|p| {
                // The supervisor of a group gets the file with its program.
                p.group.is_some() == is_group
                    && (is_group
                        || p.cookie_gpa == 0
                        || cranos_runtime::vm_snapshot::can_restore_app_cookie(
                            snap.cookie_version(),
                            open_path_arg.unwrap_or(""),
                        ))
            })
        })
    } else {
        None
    };
    // From here on this start uses up the copy of the program, so a refusal comes before.
    crate::vm_snapshot_host::has_room_for_linux(guest_mem_mib)?;
    // The card exists one time, so no other start can use this copy.
    let token = app_snap_candidate
        .as_ref()
        .and_then(|s| s.manifest.card(crate::svm_mmio::RENDER_BASE));
    let nobody_used_it = app_snap_candidate
        .as_ref()
        .is_some_and(|s| s.is_prepared_with_card());
    let kept_card = token.map(|token| {
        with_app_snap_key(&app_key, |k| {
            let _ = crate::vm_snapshot_host::delete_snapshot(k);
        });
        if wants_card {
            crate::gpu_bridge::parking::take(id, &token)
        } else {
            Err(String::from(
                "this program does not use the graphics card any more",
            ))
        }
    });
    // The program changes its home without a trace in the proof. After a loss of power the same
    // copy must not continue again. The mark does this work for a home folder.
    let stays = app_snap_candidate.is_some()
        && target.home.is_some()
        && !crate::vm_snapshot_store::forget(&app_key).await;
    let mut app_snap_candidate = app_snap_candidate.filter(|_| !stays);
    let kept_card = if stays {
        kept_card.map(|_| Err(String::from("the disk did not remove the old copy")))
    } else {
        kept_card
    };
    if let Some(card) = kept_card {
        let _ = crate::vm_snapshot_store::forget(&app_key).await;
        let lease = match card {
            Ok(card) => card.attach().await,
            Err(why) => Err(why),
        };
        match lease {
            Ok(lease) => venus_lease = Some(lease),
            Err(why) => {
                crate::kprintln!("[kept-card] '{app_key}' starts new: {why}");
                if !nobody_used_it {
                    crate::vm_snapshot_host::tell_lost_card(&app_key);
                }
                if crate::session_end::is_active() {
                    return Err(why);
                }
                app_snap_candidate = None;
            }
        }
    }
    if wants_card && venus_lease.is_none() {
        crate::gpu_bridge::parking::end(&app_key);
        venus_lease = Some(new_card().await?);
    }
    // This start deletes the saved copy.
    if let (Some(folder), Some(number)) = (&home_folder, home_number) {
        crate::home_mark::forget(number, folder);
    }
    if let (Some(snap), Some(image)) = (app_snap_candidate, snapshot_image) {
        let snap_key = snap.name.clone();
        let snap_vcpus = snap.manifest.vcpus.len();
        if !ephemeral && (target.has_persistent_home() || (!allow_app_snap && !is_zygote)) {
            with_app_snap_key(&app_key, |k| {
                let _ = crate::vm_snapshot_host::delete_snapshot(k);
            });
            let _ = crate::vm_snapshot_store::forget(&app_key).await;
        }
        let (blk_ro, smp_vcpus) = if snap_vcpus >= 2
            && let Some(slot_idx) = crate::svm_smp::try_acquire_smp_app_slot()
        {
            let reservation = crate::svm_smp::SmpVcpuReservation::new_pooled(slot_idx, snap_vcpus);
            let taken = opened_blk_ro.take();
            let blk = match taken.as_ref() {
                Some(f) => f.proxy(&crate::svm_smp::SMP_APP_BLK_CHANNELS[slot_idx], false),
                None => crate::svm_mmio::BlkBacking::Slice(&[]),
            };
            (blk, Some((reservation, taken)))
        } else {
            let blk = match opened_blk_ro.take() {
                Some(f) => crate::svm_mmio::BlkBacking::File(f),
                None => crate::svm_mmio::BlkBacking::Slice(&[]),
            };
            (blk, None)
        };
        if snap_vcpus == 1 || smp_vcpus.is_some() {
            let mut ws_disk = alloc::vec![0u8; 8 << 20];
            let restore_gen = snap.clones_spawned.load(Ordering::Relaxed) + 1;
            let group = snap
                .manifest
                .platform
                .as_ref()
                .and_then(|p| p.group.as_ref());
            let before = group.and_then(|group| {
                crate::zygote_bridge::continue_from(
                    id,
                    group,
                    snap.prepared.load(Ordering::Acquire),
                )
            });
            if let Some((handoff, path)) = handoff.zip(open_path_arg).filter(|_| !is_group) {
                crate::live_window::expect_kept_open(id, handoff, path);
            }
            // Wait until the calibrated TSC rate is known right before resuming guest clocks.
            crate::cpu::final_rate().await;
            let mut cookie = crate::vm_snapshot_host::make_fresh_cookie(restore_gen, "", "");
            if common {
                let limit = cranos_runtime::linux_base::resolve_clone_memory_limit(
                    target.memory_mib,
                    snap.manifest.mem_mib as usize,
                );
                cranos_runtime::linux_base::write_memory_limit_flag_into(
                    limit,
                    &mut cookie.launch_flags,
                );
            }
            let t_restore0 = crate::cpu::now_nanos();
            let res = unsafe {
                run_guest_sliced_ex(
                    GuestLaunch {
                        mem_mib: snap.manifest.mem_mib as usize,
                        load_gpa: 0x0100_0000,
                        entry_gpa: 0x0100_0200,
                        initial_rdi: 0,
                        initial_rsi: 0,
                        initial_rsp: 0,
                        linux_gdt: true,
                        image: &[],
                        input_events: &[],
                        blk_ro,
                        blk_rw: crate::svm_mmio::BlkBacking::RamRw(&mut ws_disk),
                        console_rx: &[],
                        max_exits: if is_gpu_heavy { 20_000_000 } else { 6_000_000 },
                        deadline_ns: None,
                        gpu_iommu: None,
                        pci_passthrough: None,
                        gpu_service_ctrl: false,
                        direct_gpu: false,
                        dedicated_ap: None,
                        smp_vcpus,
                        venus_lease: venus_lease.take(),
                        local_venus: None,
                    },
                    |_| {},
                    |_| {},
                    true,
                    Some(Window::Application(id, target.render, target.home)),
                    RunGuestExtras {
                        asked_ns,
                        demand_premap: None,
                        storage_service: None,
                        snapshot_capture: None,
                        smp_snapshot_capture: saves.then(|| {
                            crate::svm_smp::SmpSnapshotCaptureCfg {
                                app_key: app_key.clone(),
                                image,
                                copies: allow_app_snap,
                            }
                        }),
                        snapshot_restore: Some((snap, cookie)),
                        ..Default::default()
                    },
                )
                .await
            };
            let total_ms = crate::cpu::now_nanos().saturating_sub(t_restore0) / 1_000_000;
            let mut retry_clean_from_cold = false;
            if let Ok(ref r) = res {
                let serial_all = alloc::string::String::from_utf8_lossy(&r.serial_out);
                let poisoned_gpu = serial_all.contains("---[ end trace")
                    || serial_all.contains("minor_leak=1")
                    || serial_all.contains("drm_minor_busy=1")
                    || serial_all.contains("drm_fd_busy=1")
                    || serial_all.contains("on minor 1")
                    || serial_all.contains("on minor 2");
                if poisoned_gpu {
                    with_app_snap_key(&app_key, |app_snap_name| {
                        let _ = crate::vm_snapshot_host::delete_snapshot(app_snap_name);
                        let _ = crate::vm_snapshot_store::delete_slot(&app_key);
                        crate::kprintln!(
                            "[guest-app-snap] invalidated poisoned GPU snapshot '{}' after DRM minor leak/warn (next launch wakes clean from base)",
                            app_snap_name
                        );
                    });
                }
                if serial_all.contains("aborting restore to prevent SwiftShader fallback") {
                    retry_clean_from_cold = true;
                }
                let serial_s = r.serial_out.len().saturating_sub(256);
                let serial_tail = alloc::string::String::from_utf8_lossy(&r.serial_out[serial_s..]);
                crate::kprintln!(
                    "[guest-app-snap] '{}' restored from '{}' ({} vcpus) in {} us fork (session={} ms, cow_faults={} exits={} serial='{}')",
                    target.label,
                    snap_key,
                    snap_vcpus,
                    r.fork_us,
                    total_ms,
                    r.cow_faults,
                    r.total_exits,
                    serial_tail.trim(),
                );
            }
            if !retry_clean_from_cold {
                drop(direct_gpu_lease);
                let res = res?;
                let out_files = workspace_files(&ws_disk, &res, Some(&target.label))?;
                return application_result(
                    target,
                    &out_files,
                    res.exit_code,
                    res.total_exits,
                    &res.serial_out,
                );
            }
            crate::live_window::forget_kept_open(id);
            if let Some(before) = before {
                crate::zygote_bridge::start_again(id, before);
            }
            crate::kprintln!(
                "[guest-app-snap] retrying '{}' cleanly from fresh guest to guarantee Venus GPU",
                target.label
            );
            if wants_card {
                venus_lease = Some(new_card().await?);
            }
        }
    }
    if venus_lease
        .as_ref()
        .is_some_and(|lease| lease.guest_info().kept)
    {
        // No place was free for the copy, so the program starts new with a new card.
        drop(venus_lease.take());
        venus_lease = Some(new_card().await?);
    }
    if !ephemeral && (target.has_persistent_home() || (!allow_app_snap && !is_zygote)) {
        with_app_snap_key(&app_key, |k| {
            let _ = crate::vm_snapshot_host::delete_snapshot(k);
        });
        let _ = crate::vm_snapshot_store::forget(&app_key).await;
    }
    let mut raw_script =
        crate::local_time::zone().guest_script(target.script_with_open_file(open_path_arg));
    if let Some(limit) = clone_mem {
        raw_script = cranos_runtime::linux_base::prepend_memory_limit_script(raw_script, limit);
        match limit {
            cranos_runtime::linux_base::CloneMemoryLimit::Capped {
                limit_mib,
                common_mem_mib,
            } => {
                crate::kprintln!(
                    "[linux-base] '{}' memory limit {} MiB (common={} MiB)",
                    target.label,
                    limit_mib,
                    common_mem_mib,
                );
            }
            cranos_runtime::linux_base::CloneMemoryLimit::ClampedToCommon {
                requested_mib,
                common_mem_mib,
            } => {
                crate::kprintln!(
                    "[linux-base] '{}' requested {} MiB clamped to common Linux ceiling {} MiB",
                    target.label,
                    requested_mib,
                    common_mem_mib,
                );
            }
            cranos_runtime::linux_base::CloneMemoryLimit::Automatic { .. } => {}
        }
    }
    let needs_live_snap = direct_gpu_hw.is_none()
        && target.program() != "zygote"
        && target.program() != "pkgbuilder"
        && target.render != Some(cranos_runtime::render::Backend::DirectGpu)
        && !target.vrbus;
    let ctl_apps = if needs_live_snap {
        crate::app_registry::programs_for_image(target.image()).await
    } else {
        Vec::new()
    };
    let (script, live_snap_script, capture_command) = build_guest_launch_scripts(
        &raw_script,
        common,
        needs_live_snap,
        needs_live_snap.then(|| ctl_apps.iter().map(|(p, _)| p.as_str())),
        is_group,
    );
    let mut ws_files: Vec<(&str, &[u8])> = Vec::with_capacity(2);
    ws_files.push((
        ".cmd.sh",
        live_snap_script.as_deref().unwrap_or(&script).as_bytes(),
    ));
    if let Some(OpenHandoff::CopiedFile(rel, bytes)) = handoff {
        ws_files.push((rel, bytes));
    }
    let smp_snap_cfg = snapshot_image
        .filter(|_| saves && !target.vrbus && target.program() != "pkgbuilder")
        .map(|image| crate::svm_smp::SmpSnapshotCaptureCfg {
            app_key,
            image,
            copies: allow_app_snap,
        });
    let res = workspace_job_with_blk(
        guest_kernel,
        "/EFI/cranos/CRANOSBL.CPO",
        Some(&target.disk()),
        opened_blk_ro.take(),
        guest_mem_mib,
        disk_mib,
        if is_gpu_heavy { 20_000_000 } else { 6_000_000 },
        &ws_files,
        Some(Window::Application(id, target.render, target.home)),
        venus_lease,
        direct_gpu_hw,
        requested_vcpus,
        common.then_some(prior.1),
        smp_snap_cfg,
        capture_command.as_deref(),
        Some(&target.label),
    )
    .await;
    drop(direct_gpu_lease);
    let result = res?;
    application_result(
        target,
        &result.out_files,
        result.exit_code,
        result.total_exits,
        &result.serial_out,
    )
}

fn application_result(
    target: &cranos_runtime::linux_app::Entry,
    out_files: &[(String, Vec<u8>)],
    exit_code: u64,
    total_exits: u32,
    serial_out: &[u8],
) -> Result<(), String> {
    let status = out_files.iter().find(|(path, _)| path == ".vm_status.txt");
    let ok_status = status.is_some_and(|(_, bytes)| bytes.trim_ascii() == b"0");
    if !ok_status {
        let status_txt = status
            .map(|(_, b)| alloc::string::String::from_utf8_lossy(b.trim_ascii()).into_owned())
            .unwrap_or_else(|| alloc::string::String::from("missing"));
        let vm_log = cranos_runtime::builder::log_tail(out_files).unwrap_or_default();
        let serial_s = serial_out.len().saturating_sub(512);
        let serial_tail = alloc::string::String::from_utf8_lossy(&serial_out[serial_s..]);
        crate::kprintln!(
            "[guest-app] label='{}' status={} exits={} exit={:#x} vm_log='{}' serial_tail='{}'",
            target.label,
            status_txt,
            total_exits,
            exit_code,
            vm_log.trim_end(),
            serial_tail.trim_end(),
        );
        if let Some(reason) = cranos_runtime::builder::application_failure(&target.label, out_files)
        {
            return Err(reason);
        }
        if target.has_persistent_home() {
            return Err("Linux session stopped. Check the home volume and guest image.".into());
        }
    }
    Ok(())
}

pub(crate) const GRAPHICS_KERNEL_PATH: &str = "vol0:/boot/vmlinuz-linux-lts";

pub(crate) const GRAPHICS_IMAGE: &str = "vol0:/cranos/gpu-service.img";

static OWN_KERNEL: &[u8] = include_bytes!(env!("CRANOS_GUEST_KERNEL_FILE"));

const OWN_KERNEL_ID: &str = env!("CRANOS_GUEST_KERNEL_ID");

enum KernelImage {
    Own(&'static [u8]),
    Read(alloc::sync::Arc<Vec<u8>>),
}

impl core::ops::Deref for KernelImage {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            Self::Own(bytes) => bytes,
            Self::Read(bytes) => bytes,
        }
    }
}

fn own_kernel() -> Result<KernelImage, String> {
    if OWN_KERNEL.is_empty() {
        Err(guest_kernel::MISSING.into())
    } else {
        Ok(KernelImage::Own(OWN_KERNEL))
    }
}

async fn read_guest_kernel(name: &str) -> Result<(KernelImage, bool), String> {
    if name == guest_kernel::OWN {
        return own_kernel().map(|kernel| (kernel, true));
    }
    let (bytes, cached) = read_vm_boot_asset(name, MAX_BZIMAGE_BYTES).await?;
    Ok((KernelImage::Read(bytes), cached))
}

struct CachedBootAsset {
    path: String,
    bytes: alloc::sync::Arc<Vec<u8>>,
}

static BOOT_ASSET_CACHE: crate::sync::SpinMutex<Vec<CachedBootAsset>> =
    crate::sync::SpinMutex::new(Vec::new());

fn is_cacheable_boot_asset(path: &str) -> bool {
    path == GRAPHICS_KERNEL_PATH || path.ends_with("/CRANOSBL.CPO")
}

async fn read_vm_boot_asset(
    path: &str,
    max: usize,
) -> Result<(alloc::sync::Arc<Vec<u8>>, bool), String> {
    let cacheable = is_cacheable_boot_asset(path);
    if cacheable {
        let guard = BOOT_ASSET_CACHE.lock();
        if let Some(hit) = guard
            .iter()
            .find(|e| e.path == path && e.bytes.len() <= max)
        {
            return Ok((alloc::sync::Arc::clone(&hit.bytes), true));
        }
    }
    let esp_path = path
        .strip_prefix("esp:")
        .or_else(|| path.strip_prefix("esp0:"));
    let bytes = if esp_path.is_some() || !path.contains(':') {
        crate::fat32::read_complete_later(esp_path.unwrap_or(path), max)
            .await
            .map_err(|e| format_fs_read_err("fat32", path, e))?
    } else {
        crate::read_later::ext4_file(path, max)
            .await
            .map_err(|e| format_fs_read_err("ext4", path, e))?
    };
    let arc = alloc::sync::Arc::new(bytes);
    if cacheable {
        let mut guard = BOOT_ASSET_CACHE.lock();
        if !guard.iter().any(|e| e.path == path) {
            if guard.len() >= 4 {
                guard.remove(0);
            }
            guard.push(CachedBootAsset {
                path: String::from(path),
                bytes: alloc::sync::Arc::clone(&arc),
            });
        }
    }
    Ok((arc, false))
}

const SOFTWARE_GPU_SERVICE: &str = "vol0:/cranos/software-gpu-service.img";

async fn await_gsp_init_idle() {
    let deadline = crate::cpu::now_nanos().saturating_add(15_000_000_000);
    while crate::nvgpu::is_initializing() && crate::cpu::now_nanos() < deadline {
        let mut yielded = false;
        core::future::poll_fn(|_| {
            if core::mem::replace(&mut yielded, true) {
                core::task::Poll::Ready(())
            } else {
                core::task::Poll::Pending
            }
        })
        .await;
    }
}

/// Cooperatively boots the single on-demand Linux GPU-service micro-VM owning the physical RTX
/// slot via AMD-Vi + PCIe passthrough + `0xD000_5000` (`virtio-console`, IRQ 3).
pub async fn run_gpu_service_vm(instance_id: u64) -> Result<(), String> {
    if crate::gpu_bridge::is_service_stopping_for(instance_id) {
        return Ok(());
    }
    if !crate::smp::lapic_timer_ready() {
        return Err(String::from(
            "GPU-service micro-VM requires host LAPIC preemption timer",
        ));
    }
    if crate::iommu::is_quarantined() {
        return Err(String::from(
            "AMD-Vi GPU domain is quarantined until reboot",
        ));
    }
    // An image with a processor driver works without a card.
    let software = || crate::ext4::OpenFile::open(SOFTWARE_GPU_SERVICE).ok();
    let (card, software) = match crate::iommu::probe_ivrs() {
        Ok(info) => (Some(info), None),
        Err(why) => (None, Some(software().ok_or(why)?)),
    };
    if card.is_some() {
        await_gsp_init_idle().await;
        let was_native = crate::nvgpu::is_ready();
        let t_unload = crate::cpu::now_nanos();
        crate::nvgpu_qwen4::unload_active();
        let _ = crate::nvgpu::unload_gsp()?;
        if was_native {
            let unload_ms = crate::cpu::now_nanos().saturating_sub(t_unload) / 1_000_000;
            crate::kprintln!(
                "[gpu-handoff] target=gpu-service native_gsp_unload_ms={}",
                unload_ms
            );
        }
        crate::vram_arbiter::reset_gop_scratch();
        #[cfg(feature = "wgpu-custom")]
        crate::wgpu_custom::reset_gr_fault();
    }

    let assets_start_ns = crate::cpu::now_nanos();
    let (bzimage, k_cached) = read_guest_kernel(GRAPHICS_KERNEL_PATH).await?;
    let (initrd, i_cached) =
        read_vm_boot_asset("/EFI/cranos/CRANOSBL.CPO", MAX_INITRD_BYTES).await?;
    let assets_ms = crate::cpu::now_nanos().saturating_sub(assets_start_ns) / 1_000_000;
    crate::kprintln!(
        "[guest-boot-ms] role=gpu-service assets_ms={} kernel_cached={} initrd_cached={}",
        assets_ms,
        k_cached,
        i_cached,
    );
    let image = software.map_or_else(
        || {
            crate::ext4::OpenFile::open(GRAPHICS_IMAGE)
                .map_err(|e| format_joined_5("open ", GRAPHICS_IMAGE, ": ", e, ""))
        },
        Ok,
    )?;
    let blk_ro_file = crate::svm_mmio::GuestDiskFile::ext4(image);

    if bzimage.len() < 0x1000 || &bzimage[0x202..0x206] != b"HdrS" {
        return Err(String::from("invalid Linux bzImage"));
    }
    let setup_sects = if bzimage[0x1F1] == 0 {
        4
    } else {
        bzimage[0x1F1] as usize
    };
    let initrd_addr_max = u32::from_le_bytes([
        bzimage[0x22C],
        bzimage[0x22D],
        bzimage[0x22E],
        bzimage[0x22F],
    ]) as u64;
    let payload_off = (setup_sects + 1) * 512;
    if payload_off + 0x200 >= bzimage.len() {
        return Err(String::from("truncated Linux bzImage payload"));
    }
    let payload = &bzimage[payload_off..];
    const BOOT_PARAMS_GPA: u64 = 0x0001_0000;
    const CMDLINE_GPA: u64 = 0x0002_0000;
    const LOAD_GPA: u64 = 0x0100_0000;
    let passthrough_funcs = card
        .as_ref()
        .map(|info| cranos_runtime::iommu_domain::primary_flr_passthrough_funcs(&info.gpu_funcs))
        .transpose()?;
    let hdr_copy_end = (0x202usize + bzimage[0x201] as usize)
        .clamp(0x268, 0x290)
        .min(bzimage.len());
    let hdr_slice = &bzimage[0x1F1..hdr_copy_end];
    let arena_cap = crate::mem::model_arena_cap_range().1;
    let service_mem_mib = if arena_cap >= (16 << 30) {
        3072
    } else if arena_cap >= (8 << 30) {
        2048
    } else {
        1024
    };
    let total_aps = crate::svm_smp::shared_pool_capacity_aps();
    let target_svc_vcpus = cranos_runtime::mp_table::gpu_service_vcpu_count(total_aps);
    let _dedicated_claim = if target_svc_vcpus >= 1 {
        Some(crate::svm_smp::reclaim_pool_aps_for_dedicated(target_svc_vcpus).await)
    } else {
        None
    };
    let svc_smp_handles: Vec<crate::smp::ApHandle> = if target_svc_vcpus >= 2
        && crate::svm_smp::try_acquire_smp_slot_for(crate::svm_smp::SmpSlot::GpuService)
    {
        let mut handles = Vec::with_capacity(target_svc_vcpus);
        for _ in 0..target_svc_vcpus {
            if let Some(h) = crate::smp::alloc_dedicated_ap() {
                handles.push(h);
            } else {
                break;
            }
        }
        if handles.len() >= 2 {
            crate::kprintln!(
                "[gpu-service] launching {}-vCPU SMP micro-VM on dedicated APs (vcpu0_apic={}, phys_cores={})",
                handles.len(),
                handles[0].apic_id,
                crate::smp::physical_cores(),
            );
            handles
        } else {
            for h in handles {
                crate::smp::cancel_unstarted_ap(h);
            }
            crate::svm_smp::release_smp_slot_for(crate::svm_smp::SmpSlot::GpuService);
            Vec::new()
        }
    } else {
        Vec::new()
    };
    drop(_dedicated_claim);
    let use_smp = svc_smp_handles.len() >= 2;
    let mp_tables = if use_smp {
        let leaf1 = ring0::cpuid_read(1, 0);
        Some(cranos_runtime::mp_table::build_mp_tables(
            svc_smp_handles.len(),
            leaf1.0,
            leaf1.3 | (1 << 9),
        )?)
    } else {
        None
    };
    crate::cpu::final_rate().await;
    let mut cmd_buf = [0u8; 1024];
    let cmd_len = with_gpu_service_cmdline_bytes(
        GPU_SERVICE_LINUX_CMDLINE,
        use_smp,
        crate::cpu::tsc_hz() / 1000,
        |b| {
            let n = b.len().min(1023);
            cmd_buf[..n].copy_from_slice(&b[..n]);
            n
        },
    );
    let cmd = &cmd_buf[..cmd_len];
    let (blk_ro, dedicated_ap, smp_vcpus) = if use_smp {
        AP_GPU_BLK_CHANNEL.reset();
        (
            blk_ro_file.proxy(&AP_GPU_BLK_CHANNEL, false),
            None,
            Some((
                crate::svm_smp::SmpVcpuReservation::new_for_slot(
                    crate::svm_smp::SmpSlot::GpuService,
                    svc_smp_handles,
                ),
                Some(blk_ro_file),
            )),
        )
    } else if let Some(ap_apic_id) = crate::smp::dedicated_ap_apic_id() {
        AP_GPU_BLK_CHANNEL.reset();
        crate::kprintln!(
            "[gpu-service] launching on dedicated AP core (apic_id={ap_apic_id}, phys_cores={})",
            crate::smp::physical_cores(),
        );
        (
            blk_ro_file.proxy(&AP_GPU_BLK_CHANNEL, true),
            Some((ap_apic_id, blk_ro_file)),
            None,
        )
    } else {
        (crate::svm_mmio::BlkBacking::File(blk_ro_file), None, None)
    };
    if crate::gpu_bridge::is_service_stopping_for(instance_id) {
        return Ok(());
    }
    crate::gpu_bridge::reset_service_serial();
    let res = unsafe {
        run_guest_sliced(
            GuestLaunch {
                mem_mib: service_mem_mib,
                load_gpa: LOAD_GPA,
                entry_gpa: LOAD_GPA + 0x200,
                initial_rdi: 0,
                initial_rsi: BOOT_PARAMS_GPA,
                initial_rsp: 0x0009_0000,
                linux_gdt: true,
                image: payload,
                input_events: &[],
                blk_ro,
                blk_rw: crate::svm_mmio::BlkBacking::Slice(&[]),
                console_rx: &[],
                max_exits: 8_000_000,
                deadline_ns: None,
                gpu_iommu: card.as_ref(),
                pci_passthrough: passthrough_funcs
                    .as_ref()
                    .map(|funcs| PciPassthroughMode::BareMetal(funcs)),
                gpu_service_ctrl: true,
                direct_gpu: false,
                dedicated_ap,
                smp_vcpus,
                venus_lease: None,
                local_venus: None,
            },
            |gbase, ram_bytes| {
                core::ptr::write_bytes((gbase + BOOT_PARAMS_GPA) as *mut u8, 0, 4096);
                core::ptr::copy_nonoverlapping(
                    hdr_slice.as_ptr(),
                    (gbase + BOOT_PARAMS_GPA + 0x1F1) as *mut u8,
                    hdr_slice.len(),
                );
                wr_u8(gbase + BOOT_PARAMS_GPA, 0x210, 0xFF);
                let lf = core::ptr::read_volatile((gbase + BOOT_PARAMS_GPA + 0x211) as *const u8);
                wr_u8(gbase + BOOT_PARAMS_GPA, 0x211, lf | 0x80);
                wr_u16(gbase + BOOT_PARAMS_GPA, 0x224, 0xFE00);
                wr_u32(gbase + BOOT_PARAMS_GPA, 0x228, CMDLINE_GPA as u32);
                let cap = GuestRamLayout::new(ram_bytes)
                    .low_bytes()
                    .min(if initrd_addr_max != 0 {
                        initrd_addr_max + 1
                    } else {
                        0x37FF_FFFF
                    });
                let gpa = cap.saturating_sub(initrd.len() as u64) & !0xFFFu64;
                if gpa > LOAD_GPA + payload.len() as u64 {
                    core::ptr::copy_nonoverlapping(
                        initrd.as_ptr(),
                        (gbase + gpa) as *mut u8,
                        initrd.len(),
                    );
                    wr_u32(gbase + BOOT_PARAMS_GPA, 0x218, gpa as u32);
                    wr_u32(gbase + BOOT_PARAMS_GPA, 0x21C, initrd.len() as u32);
                    wr_u32(gbase + BOOT_PARAMS_GPA, 0x0C0, (gpa >> 32) as u32);
                    wr_u32(
                        gbase + BOOT_PARAMS_GPA,
                        0x0C4,
                        (initrd.len() as u64 >> 32) as u32,
                    );
                }
                let lin = GuestMemTable::linear(gbase, ram_bytes);
                if let Some(ref mp) = mp_tables {
                    write_mp_tables_to_guest(&lin, mp);
                }
                write_linux_e820(&lin, BOOT_PARAMS_GPA, true);
                let clen = cmd.len().min(1023);
                core::ptr::copy_nonoverlapping(
                    cmd.as_ptr(),
                    (gbase + CMDLINE_GPA) as *mut u8,
                    clen,
                );
                wr_u8(gbase + CMDLINE_GPA, clen, 0);
            },
            |_, _| {},
            true,
            None,
        )
        .await?
    };
    if !crate::gpu_bridge::is_service_stopping() {
        let tail_start = res.serial_out.len().saturating_sub(1024);
        let tail = alloc::string::String::from_utf8_lossy(&res.serial_out[tail_start..]);
        crate::kprintln!(
            "[gpu-service] exited early exit={:#x} total_exits={} serial_tail={}",
            res.exit_code,
            res.total_exits,
            tail.trim_end(),
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub async fn workspace_job_with_volumes(
    kernel_path: &str,
    initrd_path: &str,
    blk_ro_path: Option<&str>,
    mem_mib: usize,
    disk_mib: usize,
    max_exits: u32,
    files: &[(&str, &[u8])],
    window: Option<Window>,
    builder_cache: Option<crate::builder_volumes::BuilderScratchDisk>,
    builder_toolchain: Option<crate::svm_mmio::GuestDiskFile>,
) -> Result<VmExecOutput, String> {
    workspace_job_with_blk_and_volumes(
        kernel_path,
        initrd_path,
        blk_ro_path,
        None,
        mem_mib,
        disk_mib,
        max_exits,
        files,
        window,
        None,
        None,
        1,
        None,
        None,
        None,
        None,
        builder_cache,
        builder_toolchain,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub async fn workspace_job(
    kernel_path: &str,
    initrd_path: &str,
    blk_ro_path: Option<&str>,
    mem_mib: usize,
    disk_mib: usize,
    max_exits: u32,
    files: &[(&str, &[u8])],
    window: Option<Window>,
) -> Result<VmExecOutput, String> {
    workspace_job_ex(
        kernel_path,
        initrd_path,
        blk_ro_path,
        mem_mib,
        disk_mib,
        max_exits,
        files,
        window,
        None,
        None,
        1,
        None,
        None,
        None,
        None,
    )
    .await
}

fn workspace_files(
    ws_disk: &[u8],
    res: &GuestRunResult,
    label: Option<&str>,
) -> Result<Vec<(String, Vec<u8>)>, String> {
    if res.captured_snapshot_us > 0 && res.shutdown == Some(0) {
        return Ok(alloc::vec![(
            String::from(".vm_status.txt"),
            b"0\n".to_vec()
        )]);
    }
    match res.exhausted {
        Some(stop) => Err(stop.reason(label, crate::cpu::tsc_hz())),
        None if label.is_some() => cranos_runtime::builder::decode_application(ws_disk, res.shutdown),
        None => cranos_runtime::builder::decode_output(ws_disk, res.shutdown),
    }
    .map_err(|e| {
        let serial_s = res.serial_out.len().saturating_sub(512);
        let serial_tail = alloc::string::String::from_utf8_lossy(&res.serial_out[serial_s..]);
        let trimmed_serial = serial_tail.trim();
        crate::kprintln!(
            "[guest-vm] decode_output err='{e}' exit={:#x} info1={:#x} info2={:#x} rip={:#x} exits={} serial_tail='{}'",
            res.exit_code,
            res.exit_info1,
            res.exit_info2,
            res.guest_rip,
            res.total_exits,
            serial_tail.trim_end(),
        );
        // The desktop shows the first line to the user of an application.
        if label.is_some() {
            return e;
        }
        let arena_after = mem::vm_arena_used_bytes();
        format_workspace_decode_err(e, arena_after, trimmed_serial)
    })
}

/// The guest tools of this kernel. A program guest takes them over the copies in its image.
pub static GUEST_TOOLS: cranos_runtime::guest_tools::GuestTools =
    cranos_runtime::guest_tools::GuestTools::new(include_bytes!(env!("CRANOS_GUEST_TOOLS_FILE")));

#[allow(clippy::too_many_arguments)]
async fn workspace_job_ex(
    kernel_path: &str,
    initrd_path: &str,
    blk_ro_path: Option<&str>,
    mem_mib: usize,
    disk_mib: usize,
    max_exits: u32,
    files: &[(&str, &[u8])],
    window: Option<Window>,
    venus_lease: Option<crate::gpu_bridge::VenusClientLease>,
    direct_gpu_hw: Option<(crate::iommu::IommuInfo, Vec<crate::iommu::PciFuncInfo>)>,
    requested_vcpus: u8,
    linux_affinity: Option<u8>,
    smp_snapshot_capture: Option<crate::svm_smp::SmpSnapshotCaptureCfg>,
    capture_command: Option<&str>,
    label: Option<&str>,
) -> Result<VmExecOutput, String> {
    workspace_job_with_blk(
        kernel_path,
        initrd_path,
        blk_ro_path,
        None,
        mem_mib,
        disk_mib,
        max_exits,
        files,
        window,
        venus_lease,
        direct_gpu_hw,
        requested_vcpus,
        linux_affinity,
        smp_snapshot_capture,
        capture_command,
        label,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn workspace_job_with_blk(
    kernel_path: &str,
    initrd_path: &str,
    blk_ro_path: Option<&str>,
    preopened_blk_ro: Option<crate::svm_mmio::GuestDiskFile>,
    mem_mib: usize,
    disk_mib: usize,
    max_exits: u32,
    files: &[(&str, &[u8])],
    window: Option<Window>,
    venus_lease: Option<crate::gpu_bridge::VenusClientLease>,
    direct_gpu_hw: Option<(crate::iommu::IommuInfo, Vec<crate::iommu::PciFuncInfo>)>,
    requested_vcpus: u8,
    linux_affinity: Option<u8>,
    smp_snapshot_capture: Option<crate::svm_smp::SmpSnapshotCaptureCfg>,
    capture_command: Option<&str>,
    label: Option<&str>,
) -> Result<VmExecOutput, String> {
    workspace_job_with_blk_and_volumes(
        kernel_path,
        initrd_path,
        blk_ro_path,
        preopened_blk_ro,
        mem_mib,
        disk_mib,
        max_exits,
        files,
        window,
        venus_lease,
        direct_gpu_hw,
        requested_vcpus,
        linux_affinity,
        smp_snapshot_capture,
        capture_command,
        label,
        None,
        None,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn workspace_job_with_blk_and_volumes(
    kernel_path: &str,
    initrd_path: &str,
    blk_ro_path: Option<&str>,
    preopened_blk_ro: Option<crate::svm_mmio::GuestDiskFile>,
    mem_mib: usize,
    disk_mib: usize,
    max_exits: u32,
    files: &[(&str, &[u8])],
    window: Option<Window>,
    venus_lease: Option<crate::gpu_bridge::VenusClientLease>,
    direct_gpu_hw: Option<(crate::iommu::IommuInfo, Vec<crate::iommu::PciFuncInfo>)>,
    requested_vcpus: u8,
    linux_affinity: Option<u8>,
    mut smp_snapshot_capture: Option<crate::svm_smp::SmpSnapshotCaptureCfg>,
    capture_command: Option<&str>,
    label: Option<&str>,
    builder_cache: Option<crate::builder_volumes::BuilderScratchDisk>,
    builder_toolchain: Option<crate::svm_mmio::GuestDiskFile>,
) -> Result<VmExecOutput, String> {
    let _caps = require_svm_caps()?;
    let assets_start_ns = crate::cpu::now_nanos();
    let (bzimage, k_cached) = read_guest_kernel(kernel_path).await?;
    let (mut initrd, i_cached) = read_vm_boot_asset(initrd_path, MAX_INITRD_BYTES).await?;
    let diskless = smp_snapshot_capture
        .as_ref()
        .is_some_and(|cfg| cfg.app_key == cranos_runtime::linux_base::KEY);
    if diskless
        && (window.is_some()
            || blk_ro_path.is_some()
            || direct_gpu_hw.is_some()
            || !files.is_empty()
            || GUEST_TOOLS.is_empty()
            || requested_vcpus < 2
            || kernel_path != guest_kernel::OWN
            || smp_snapshot_capture.as_ref().unwrap().image != linux_base::identity(&initrd).await)
    {
        return Err(String::from(
            "expected an empty Linux guest with matching boot files",
        ));
    }
    // A matching kept program has already had first choice.
    // A common checkpoint has no mounted disk, so it can use the ordinary workspace
    // protocol, including a file, a Wine command or a shared group's first launch.
    let linux_restore = if let Some(allowed) = linux_affinity {
        if !matches!(window, Some(Window::Application(..)))
            || kernel_path != guest_kernel::OWN
            || direct_gpu_hw.is_some()
            || diskless
        {
            return Err(String::from("invalid Linux clone request"));
        }
        Some(linux_base::restore(&initrd, mem_mib, requested_vcpus, allowed).await?)
    } else {
        None
    };
    crate::vm_snapshot_host::has_room_for_linux(mem_mib)?;
    // A build job has no programs. It keeps the files of its image.
    if linux_restore.is_none() && (window.is_some() || diskless) && !GUEST_TOOLS.is_empty() {
        initrd = alloc::sync::Arc::new(GUEST_TOOLS.append_to(&initrd));
    }
    let assets_ms = crate::cpu::now_nanos().saturating_sub(assets_start_ns) / 1_000_000;
    crate::kprintln!(
        "[{}] role=app kernel={} assets_ms={} kernel_cached={} initrd_cached={}",
        if linux_restore.is_some() {
            "guest-restore-ms"
        } else {
            "guest-boot-ms"
        },
        kernel_path,
        assets_ms,
        k_cached,
        i_cached,
    );
    let mut opened_blk_ro = match (preopened_blk_ro, blk_ro_path) {
        (Some(file), _) => Some(file),
        (None, Some(p)) if !p.is_empty() => {
            Some(crate::svm_mmio::GuestDiskFile::open_later(p).await?)
        }
        (None, _) => None,
    };
    if let (Some(file), Some(Window::Application(..)), Some(label)) =
        (&mut opened_blk_ro, &window, label)
    {
        file.begin_start(cranos_runtime::start_reads::key(label))
            .await;
    }
    if !diskless && let Some(cfg) = &smp_snapshot_capture {
        let current = match opened_blk_ro.as_mut() {
            Some(file) => read_later(|| file.snapshot_image()).await,
            None => None,
        };
        if !cfg.image.capture_after_open(current, false)? {
            smp_snapshot_capture = None;
        }
    }
    if bzimage.len() < 0x1000 || &bzimage[0x202..0x206] != b"HdrS" {
        return Err(String::from("invalid Linux bzImage"));
    }
    let setup_sects = if bzimage[0x1F1] == 0 {
        4
    } else {
        bzimage[0x1F1] as usize
    };
    let initrd_addr_max = u32::from_le_bytes([
        bzimage[0x22C],
        bzimage[0x22D],
        bzimage[0x22E],
        bzimage[0x22F],
    ]) as u64;
    let payload_off = (setup_sects + 1) * 512;
    if payload_off + 0x200 >= bzimage.len() {
        return Err(String::from("truncated Linux bzImage payload"));
    }
    let payload = &bzimage[payload_off..];
    let min_mib = ((0x0400_0000usize + initrd.len()) >> 20).max(128);
    let mem_mib = mem_mib.clamp(min_mib, cranos_runtime::guest_memory::MAX_GUEST_RAM_MIB);
    let max_exits = max_exits.clamp(10_000, 20_000_000);
    let disk_bytes = cranos_runtime::builder::required_workspace_disk_mib(files, disk_mib) << 20;
    let mut ws_disk = alloc::vec![0u8; disk_bytes];
    // Only start the guest snapshot supervisor if the host can capture this image.
    if smp_snapshot_capture.is_some()
        && let Some(cmd) = capture_command
    {
        let mut inputs = files.to_vec();
        let (_, body) = inputs
            .iter_mut()
            .find(|(path, _)| *path == ".cmd.sh")
            .ok_or("missing command for live snapshot")?;
        *body = cmd.as_bytes();
        pack_crws_disk(&inputs, &mut ws_disk)?;
    } else {
        pack_crws_disk(files, &mut ws_disk)?;
    }
    cranos_runtime::checkpoint().await;

    // Non-IOMMU multi-vCPU containers run on the shared preemptive AP vCPU pool across all
    // `MAX_SMP_APP_SLOTS` concurrent containers; Direct-GPU containers reserve pinned APs for
    // physical RTX MSI routing (reclaiming from the pool if needed).
    let direct_gpu = direct_gpu_hw.is_some();
    let _dedicated_claim = if requested_vcpus >= 2 && direct_gpu {
        Some(crate::svm_smp::reclaim_pool_aps_for_dedicated(requested_vcpus as usize).await)
    } else {
        None
    };
    let smp_reservation: Option<crate::svm_smp::SmpVcpuReservation> = if requested_vcpus >= 2
        && let Some(slot_idx) = crate::svm_smp::try_acquire_smp_app_slot()
    {
        if direct_gpu {
            let avail = crate::smp::available_dedicated_aps();
            let target_n =
                cranos_runtime::mp_table::clamp_vcpu_count(requested_vcpus as usize, avail);
            let mut handles = Vec::new();
            if target_n >= 2 {
                for _ in 0..target_n {
                    if let Some(h) = crate::smp::alloc_dedicated_ap() {
                        handles.push(h);
                    } else {
                        break;
                    }
                }
            }
            if handles.len() >= 2 {
                crate::kprintln!(
                    "[guest-smp] slot={} launching {}-vCPU Direct-GPU guest on dedicated APs (vcpu0_apic={})",
                    slot_idx,
                    handles.len(),
                    handles[0].apic_id,
                );
                Some(crate::svm_smp::SmpVcpuReservation::new_for_slot(
                    crate::svm_smp::SmpSlot::App(slot_idx),
                    handles,
                ))
            } else {
                for h in handles {
                    crate::smp::cancel_unstarted_ap(h);
                }
                crate::svm_smp::release_smp_app_slot(slot_idx);
                None
            }
        } else {
            let pool_cap = crate::svm_smp::shared_pool_capacity_aps();
            // The stored Linux has a fixed number of processors. They can share the cores of the pool.
            let target_n = if (linux_restore.is_some() || diskless) && pool_cap > 0 {
                requested_vcpus as usize
            } else {
                cranos_runtime::mp_table::clamp_vcpu_count(requested_vcpus as usize, pool_cap)
            };
            if target_n >= 2 {
                crate::kprintln!(
                    "[guest-smp] slot={} {} {}-vCPU Linux guest on shared AP pool (pool_cap={})",
                    slot_idx,
                    if linux_restore.is_some() {
                        "restoring"
                    } else {
                        "launching"
                    },
                    target_n,
                    pool_cap,
                );
                Some(crate::svm_smp::SmpVcpuReservation::new_pooled(
                    slot_idx, target_n,
                ))
            } else {
                crate::svm_smp::release_smp_app_slot(slot_idx);
                None
            }
        }
    } else {
        None
    };
    drop(_dedicated_claim);
    let use_smp = smp_reservation.is_some();
    let (blk_ro, smp_vcpus) = if let Some(reservation) = smp_reservation {
        let crate::svm_smp::SmpSlot::App(slot_idx) = reservation.slot() else {
            unreachable!("app reservation uses App slot");
        };
        let blk = match opened_blk_ro.as_ref() {
            Some(f) => f.proxy(&crate::svm_smp::SMP_APP_BLK_CHANNELS[slot_idx], false),
            None => crate::svm_mmio::BlkBacking::Slice(&[]),
        };
        (blk, Some((reservation, opened_blk_ro.take())))
    } else {
        let blk = match opened_blk_ro.take() {
            Some(f) => crate::svm_mmio::BlkBacking::File(f),
            None => crate::svm_mmio::BlkBacking::Slice(&[]),
        };
        (blk, None)
    };
    let smp_vcpu_count = smp_vcpus.as_ref().map_or(1usize, |(r, _)| r.len());
    if (diskless || linux_restore.is_some()) && smp_vcpu_count != requested_vcpus as usize {
        return Err(String::from("no processor slot for the Linux checkpoint"));
    }
    let mp_tables = if linux_restore.is_none() && smp_vcpu_count >= 2 {
        let leaf1 = ring0::cpuid_read(1, 0);
        Some(cranos_runtime::mp_table::build_mp_tables(
            smp_vcpu_count,
            leaf1.0,
            leaf1.3 | (1 << 9),
        )?)
    } else {
        None
    };

    // Match the TSC rate exposed by SVM. Keep Local APIC enabled when booting SMP or Direct-GPU.
    // Force `x2apic_phys` on SMP guests so Linux routes both IPIs and PCI MSIs using direct
    // physical APIC IDs (`DM = 0`) without requiring an emulated IOMMU IRQ-remapping table.
    // Defer clock wait until immediately before emitting TSC/LPJ parameters or resuming a VM.
    crate::cpu::final_rate().await;
    // Each program guest is a copy of the diskless one. Its kernel keeps this command line. Each letter of a
    // message on the serial port is two exits of the guest.
    let is_app = diskless || matches!(window, Some(Window::Application(..)));
    let calibrated_lpj = (crate::cpu::tsc_hz() / 250).clamp(1_000_000, 100_000_000);
    let base_cmd = if direct_gpu {
        GPU_SERVICE_LINUX_CMDLINE
    } else if use_smp {
        if is_app {
            PROGRAM_LINUX_CMDLINE
        } else {
            "earlyprintk=serial,ttyS0,115200 console=ttyS0,115200 nokaslr acpi=off noapic pci=off io_delay=none reboot=t tsc=reliable no_timer_check panic=-1 printk.devkmsg=on"
        }
    } else if is_app {
        PROGRAM_LINUX_CMDLINE_ONE_CPU
    } else {
        WORKSPACE_LINUX_CMDLINE
    };
    let base_cmd = build_linux_workspace_cmdline(
        base_cmd,
        use_smp,
        calibrated_lpj,
        crate::cpu::tsc_hz() / 1000,
    );
    let mut command_line = guest_kernel::command_line(kernel_path, &base_cmd)?;
    if diskless {
        command_line.push_str(" rdinit=/tools/cranos_snap_wait -- --linux-base");
    }
    let cmd = command_line.as_bytes();
    const BOOT_PARAMS_GPA: u64 = 0x0001_0000;
    const CMDLINE_GPA: u64 = 0x0002_0000;
    const LOAD_GPA: u64 = 0x0100_0000;
    let hdr_copy_end = (0x202usize + bzimage[0x201] as usize)
        .clamp(0x268, 0x290)
        .min(bzimage.len());
    let hdr_slice = &bzimage[0x1F1..hdr_copy_end];
    let initrd_premap = if linux_restore.is_none() && !direct_gpu && !initrd.is_empty() {
        let clamped_bytes = mem_mib.clamp(4, cranos_runtime::guest_memory::MAX_GUEST_RAM_MIB) << 20;
        let ram_bytes_est = clamped_bytes.div_ceil(2 << 20) * (2 << 20);
        let cap = GuestRamLayout::new(ram_bytes_est)
            .low_bytes()
            .min(if initrd_addr_max != 0 {
                initrd_addr_max + 1
            } else {
                0x37FF_FFFF
            });
        let gpa = cap.saturating_sub(initrd.len() as u64) & !0xFFFu64;
        (gpa > LOAD_GPA + payload.len() as u64).then_some((gpa, initrd.len()))
    } else {
        None
    };
    let res = unsafe {
        run_guest_sliced_ex(
            GuestLaunch {
                mem_mib,
                load_gpa: LOAD_GPA,
                entry_gpa: LOAD_GPA + 0x200,
                initial_rdi: 0,
                initial_rsi: BOOT_PARAMS_GPA,
                initial_rsp: 0x0009_0000,
                linux_gdt: true,
                image: payload,
                input_events: &[],
                blk_ro,
                blk_rw: crate::svm_mmio::BlkBacking::RamRw(&mut ws_disk),
                console_rx: &[],
                max_exits,
                deadline_ns: None,
                gpu_iommu: direct_gpu_hw.as_ref().map(|(info, _)| info),
                pci_passthrough: direct_gpu_hw
                    .as_ref()
                    .map(|(_, funcs)| PciPassthroughMode::BareMetal(funcs.as_slice())),
                gpu_service_ctrl: false,
                direct_gpu,
                dedicated_ap: None,
                smp_vcpus,
                venus_lease,
                local_venus: None,
            },
            |mem| {
                let _ = mem.zero_range(BOOT_PARAMS_GPA, 4096);
                let _ = mem.write_bytes(BOOT_PARAMS_GPA + 0x1F1, hdr_slice);
                let _ = mem.write_u8(BOOT_PARAMS_GPA + 0x210, 0xFF);
                let lf = mem.read_u8(BOOT_PARAMS_GPA + 0x211).unwrap_or(0);
                let _ = mem.write_u8(BOOT_PARAMS_GPA + 0x211, lf | 0x80);
                let _ = mem.write_u16(BOOT_PARAMS_GPA + 0x224, 0xFE00);
                let _ = mem.write_u32(BOOT_PARAMS_GPA + 0x228, CMDLINE_GPA as u32);
                let cap = mem.layout().low_bytes().min(if initrd_addr_max != 0 {
                    initrd_addr_max + 1
                } else {
                    0x37FF_FFFF
                });
                let gpa = cap.saturating_sub(initrd.len() as u64) & !0xFFFu64;
                if gpa > LOAD_GPA + payload.len() as u64 {
                    let _ = mem.write_bytes(gpa, &initrd);
                    let _ = mem.write_u32(BOOT_PARAMS_GPA + 0x218, gpa as u32);
                    let _ = mem.write_u32(BOOT_PARAMS_GPA + 0x21C, initrd.len() as u32);
                    let _ = mem.write_u32(BOOT_PARAMS_GPA + 0x0C0, (gpa >> 32) as u32);
                    let _ =
                        mem.write_u32(BOOT_PARAMS_GPA + 0x0C4, (initrd.len() as u64 >> 32) as u32);
                }
                if let Some(ref mp) = mp_tables {
                    write_mp_tables_to_guest(mem, mp);
                }
                write_linux_e820(mem, BOOT_PARAMS_GPA, direct_gpu);
                let clen = cmd.len().min(1023);
                let _ = mem.write_bytes(CMDLINE_GPA, &cmd[..clen]);
                let _ = mem.write_u8(CMDLINE_GPA + clen as u64, 0);
            },
            |_| {},
            true,
            window,
            RunGuestExtras {
                asked_ns: assets_start_ns,
                demand_premap: initrd_premap,
                storage_service: None,
                snapshot_capture: None,
                smp_snapshot_capture,
                snapshot_restore: linux_restore,
                builder_cache,
                builder_toolchain,
            },
        )
        .await?
    };
    let out_files = workspace_files(&ws_disk, &res, label)?;
    let arena_bytes_after = mem::vm_arena_used_bytes();
    Ok(VmExecOutput {
        exit_code: res.exit_code,
        total_exits: res.total_exits,
        blk_reads: res.virtio_blk_reads,
        arena_bytes_after,
        serial_out: res.serial_out,
        out_files,
    })
}

/// Runs a disposable 64-bit guest that paints a `64x64` RGBA8 app window in shared RAM,
/// presents it via `HC_WINDOW_PRESENT`, polls an injected input event via `HC_WINDOW_POLL_EVENT`,
/// checks that an out-of-bounds surface GPA is rejected (`u64::MAX`), and exits via `HC_SHUTDOWN`.
pub fn run_window_probe() -> Result<String, String> {
    let baseline = mem::vm_arena_used_bytes();
    const TEST_EVENT: u64 = 0x0001_0000_0000_0041;
    #[rustfmt::skip]
    const CODE: &[u8] = &[
        // Fill 64x64 = 4096 pixels at GPA 0x0010_0000 with [32, 160, 240, 255].
        0xBF, 0x00, 0x00, 0x10, 0x00,
        0xB8, 0x20, 0xA0, 0xF0, 0xFF,
        0xB9, 0x00, 0x10, 0x00, 0x00,
        0xFC,
        0xF3, 0xAB,
        // Paint 32x32 center box (x=16..48, y=16..48) with [240, 180, 48, 255].
        0xBF, 0x40, 0x10, 0x10, 0x00,
        0xB8, 0xF0, 0xB4, 0x30, 0xFF,
        0xBE, 0x20, 0x00, 0x00, 0x00,
        0xB9, 0x20, 0x00, 0x00, 0x00,
        0xF3, 0xAB,
        0x81, 0xC7, 0x80, 0x00, 0x00, 0x00,
        0xFF, 0xCE,
        0x75, 0xEF,
        // Valid HC_WINDOW_PRESENT (0xC4A0_0001) -> r8 = 0.
        0xB8, 0x01, 0x00, 0xA0, 0xC4,
        0xBB, 0x00, 0x00, 0x10, 0x00,
        0x48, 0xB9, 0x40, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x00,
        0xBA, 0x00, 0x01, 0x00, 0x00,
        0x0F, 0x01, 0xD9,
        0x49, 0x89, 0xC0,
        // HC_WINDOW_POLL_EVENT (0xC4A0_0002) -> r9 = TEST_EVENT.
        0xB8, 0x02, 0x00, 0xA0, 0xC4,
        0x0F, 0x01, 0xD9,
        0x49, 0x89, 0xC1,
        // Out-of-bounds HC_WINDOW_PRESENT (GPA 8 MiB > 4 MiB RAM) -> r10 = u64::MAX.
        0xB8, 0x01, 0x00, 0xA0, 0xC4,
        0xBB, 0x00, 0x00, 0x80, 0x00,
        0x48, 0xB9, 0x40, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x00,
        0xBA, 0x00, 0x01, 0x00, 0x00,
        0x0F, 0x01, 0xD9,
        0x49, 0x89, 0xC2,
        // Probe virtio-mmio v2 registers at GPA 0xD000_0000 via trapped VMEXIT_NPF.
        0xBF, 0x00, 0x00, 0x00, 0xD0,
        0x44, 0x8B, 0x1F,
        0x44, 0x8B, 0x67, 0x0C,
        0xC7, 0x47, 0x70, 0x01, 0x00, 0x00, 0x00,
        // HC_SHUTDOWN (0xC4A0_0003).
        0xB8, 0x03, 0x00, 0xA0, 0xC4,
        0x0F, 0x01, 0xD9,
        0xF4,
    ];
    let r = unsafe {
        run_guest_64_ex(
            GuestLaunch {
                mem_mib: 4,
                load_gpa: 0x8000,
                entry_gpa: 0x8000,
                initial_rdi: 0,
                initial_rsi: 0,
                initial_rsp: 0x000F_F000,
                linux_gdt: false,
                image: CODE,
                input_events: &[TEST_EVENT],
                blk_ro: crate::svm_mmio::BlkBacking::Slice(&[]),
                blk_rw: crate::svm_mmio::BlkBacking::Slice(&[]),
                console_rx: &[],
                max_exits: 64,
                deadline_ns: None,
                gpu_iommu: None,
                pci_passthrough: None,
                gpu_service_ctrl: false,
                direct_gpu: false,
                dedicated_ap: None,
                smp_vcpus: None,
                venus_lease: None,
                local_venus: None,
            },
            |gbase, _| map_virtio_mmio_guest_2m(gbase),
            |_, _| {},
        )
    }?;
    let arena_bytes_after = mem::vm_arena_used_bytes();
    let corner = r.window_rgba.get(0..4).unwrap_or(&[0; 4]);
    let center_off = (32 * 64 + 32) * 4;
    let center = r
        .window_rgba
        .get(center_off..center_off + 4)
        .unwrap_or(&[0; 4]);
    let hash = crate::nvgpu_3d::fnv1a64(&r.window_rgba);
    let ok = r.exit_code == VMEXIT_VMMCALL
        && r.window_presents == 1
        && r.window_rejected == 1
        && r.window_w == 64
        && r.window_h == 64
        && r.guest_r8 == 0
        && r.guest_r9 == TEST_EVENT
        && r.guest_r10 == u64::MAX
        && r.guest_r11 == 0x7472_6976
        && r.guest_r12 == 0x4352_414E
        && r.virtio_status == 1
        && r.mmio_exits == 3
        && corner == [32, 160, 240, 255]
        && center == [240, 180, 48, 255]
        && arena_bytes_after == baseline;
    let mut out = String::with_capacity(384);
    write_window_probe_json_into(
        &mut out,
        &WindowProbeJsonView {
            ok,
            window_w: r.window_w,
            window_h: r.window_h,
            window_presents: r.window_presents,
            window_rejected: r.window_rejected,
            present_rc: r.guest_r8,
            polled_event: r.guest_r9,
            oob_rejected: r.guest_r10 == u64::MAX,
            virtio_magic: r.guest_r11,
            virtio_vendor: r.guest_r12,
            virtio_status: r.virtio_status,
            mmio_exits: r.mmio_exits,
            corner,
            center,
            hash,
            arena_bytes_after,
        },
    );
    Ok(out)
}

unsafe fn map_virtio_mmio_guest_2m(gbase: u64) {
    let base = crate::svm_mmio::VIRTIO_MMIO_BASE;
    unsafe {
        wr_u64(gbase, 0x3000 + 3 * 8, 0x7000 | 0x03);
        let idx = ((base - 0xC000_0000) >> 21) as usize;
        wr_u64(gbase, 0x7000 + idx * 8, base | 0x83);
    }
}

/// Runs a disposable 4 MiB AMD `SVM` guest exercising `virtio-mmio` v2 split virtqueues on
/// `virtio-console` (`0xD000_0000` RX queue 0 + TX queue 1) and read-only `virtio-blk`
/// (`0xD000_1000` sector read + read-only write rejection + interrupt acknowledge).
pub fn run_virtio_probe() -> Result<String, String> {
    let baseline = mem::vm_arena_used_bytes();
    const TX_MSG: &[u8] = b"VIRTIO_CON_OK\n";
    const RX_MSG: &[u8] = b"HOST_RX";
    const BLK_SIG: &[u8] = b"CRANOS_BLK_OK_512!";

    let mut disk = alloc::vec![0u8; 1024];
    disk[512..512 + BLK_SIG.len()].copy_from_slice(BLK_SIG);

    let mut code = Vec::with_capacity(256);
    let mov_edi = |c: &mut Vec<u8>, v: u32| {
        c.push(0xBF);
        c.extend_from_slice(&v.to_le_bytes());
    };
    let wr_mmio = |c: &mut Vec<u8>, off: u32, val: u32| {
        c.extend_from_slice(&[0xC7, 0x87]);
        c.extend_from_slice(&off.to_le_bytes());
        c.extend_from_slice(&val.to_le_bytes());
    };
    let rd_mmio = |c: &mut Vec<u8>, reg: u8, off: u32| {
        c.extend_from_slice(&[0x44, 0x8B, 0x80 | ((reg - 8) << 3) | 7]);
        c.extend_from_slice(&off.to_le_bytes());
    };

    // Configure virtio-console (0xD000_0000): RX queue 0 + TX queue 1.
    mov_edi(&mut code, crate::svm_mmio::VIRTIO_MMIO_BASE as u32);
    wr_mmio(&mut code, 0x70, 0);
    wr_mmio(&mut code, 0x70, 15);
    wr_mmio(&mut code, 0x30, 0);
    wr_mmio(&mut code, 0x38, 16);
    wr_mmio(&mut code, 0x80, 0x24000);
    wr_mmio(&mut code, 0x90, 0x25000);
    wr_mmio(&mut code, 0xA0, 0x26000);
    wr_mmio(&mut code, 0x44, 1);
    wr_mmio(&mut code, 0x50, 0);
    wr_mmio(&mut code, 0x30, 1);
    wr_mmio(&mut code, 0x38, 16);
    wr_mmio(&mut code, 0x80, 0x20000);
    wr_mmio(&mut code, 0x90, 0x21000);
    wr_mmio(&mut code, 0xA0, 0x22000);
    wr_mmio(&mut code, 0x44, 1);
    wr_mmio(&mut code, 0x50, 1);
    rd_mmio(&mut code, 8, 0x60);
    wr_mmio(&mut code, 0x64, 1);

    // Configure read-only virtio-blk (0xD000_1000): queue 0 with sector 1 read + write reject.
    mov_edi(&mut code, crate::svm_mmio::VIRTIO_BLK_MMIO_BASE as u32);
    rd_mmio(&mut code, 9, 0x08);
    rd_mmio(&mut code, 10, 0x100);
    wr_mmio(&mut code, 0x70, 0);
    wr_mmio(&mut code, 0x70, 15);
    wr_mmio(&mut code, 0x30, 0);
    wr_mmio(&mut code, 0x38, 16);
    wr_mmio(&mut code, 0x80, 0x30000);
    wr_mmio(&mut code, 0x90, 0x31000);
    wr_mmio(&mut code, 0xA0, 0x32000);
    wr_mmio(&mut code, 0x44, 1);
    wr_mmio(&mut code, 0x50, 0);
    rd_mmio(&mut code, 11, 0x60);
    wr_mmio(&mut code, 0x64, 1);
    rd_mmio(&mut code, 12, 0x60);
    code.extend_from_slice(&[0xB8, 0x03, 0x00, 0xA0, 0xC4, 0x0F, 0x01, 0xD9, 0xF4]);

    let write_desc =
        |gbase: u64, table: u64, idx: u64, addr: u64, len: u32, flags: u16, next: u16| unsafe {
            let off = (table + idx * 16) as usize;
            wr_u64(gbase, off, addr);
            wr_u32(gbase, off + 8, len);
            wr_u16(gbase, off + 12, flags);
            wr_u16(gbase, off + 14, next);
        };

    let mut rx_used = 0u16;
    let mut tx_used = 0u16;
    let mut blk_used = 0u16;
    let mut rx_got = [0u8; RX_MSG.len()];
    let mut blk_got = [0u8; BLK_SIG.len()];
    let mut blk_st_in = 0xFFu8;
    let mut blk_st_out = 0xFFu8;

    let r = unsafe {
        run_guest_64_ex(
            GuestLaunch {
                mem_mib: 4,
                load_gpa: 0x8000,
                entry_gpa: 0x8000,
                initial_rdi: 0,
                initial_rsi: 0,
                initial_rsp: 0x000F_F000,
                linux_gdt: false,
                image: &code,
                input_events: &[],
                blk_ro: crate::svm_mmio::BlkBacking::Slice(&disk),
                blk_rw: crate::svm_mmio::BlkBacking::Slice(&[]),
                console_rx: RX_MSG,
                max_exits: 128,
                deadline_ns: None,
                gpu_iommu: None,
                pci_passthrough: None,
                gpu_service_ctrl: false,
                direct_gpu: false,
                dedicated_ap: None,
                smp_vcpus: None,
                venus_lease: None,
                local_venus: None,
            },
            |gbase, _| {
                map_virtio_mmio_guest_2m(gbase);
                core::ptr::write_bytes((gbase + 0x20000) as *mut u8, 0, 0x18000);
                // Console TX descriptor (queue 1).
                core::ptr::copy_nonoverlapping(
                    TX_MSG.as_ptr(),
                    (gbase + 0x23000) as *mut u8,
                    TX_MSG.len(),
                );
                write_desc(gbase, 0x20000, 0, 0x23000, TX_MSG.len() as u32, 0, 0);
                wr_u16(gbase, 0x21002, 1);
                // Console RX descriptor (queue 0).
                write_desc(gbase, 0x24000, 0, 0x27000, 16, 2, 0);
                wr_u16(gbase, 0x25002, 1);
                // Block IN request for sector 1 (head 0).
                wr_u32(gbase, 0x33000, 0);
                wr_u64(gbase, 0x33008, 1);
                wr_u8(gbase, 0x35000, 0xFF);
                write_desc(gbase, 0x30000, 0, 0x33000, 16, 1, 1);
                write_desc(gbase, 0x30000, 1, 0x34000, 512, 3, 2);
                write_desc(gbase, 0x30000, 2, 0x35000, 1, 2, 0);
                // Block OUT request for sector 0 (head 3, must return UNSUPP = 2).
                wr_u32(gbase, 0x33040, 1);
                wr_u64(gbase, 0x33048, 0);
                wr_u8(gbase, 0x35001, 0xFF);
                write_desc(gbase, 0x30000, 3, 0x33040, 16, 1, 4);
                write_desc(gbase, 0x30000, 4, 0x34200, 512, 1, 5);
                write_desc(gbase, 0x30000, 5, 0x35001, 1, 2, 0);
                wr_u16(gbase, 0x31004, 0);
                wr_u16(gbase, 0x31006, 3);
                wr_u16(gbase, 0x31002, 2);
            },
            |gbase, _| {
                tx_used = core::ptr::read_volatile((gbase + 0x22002) as *const u16);
                rx_used = core::ptr::read_volatile((gbase + 0x26002) as *const u16);
                blk_used = core::ptr::read_volatile((gbase + 0x32002) as *const u16);
                core::ptr::copy_nonoverlapping(
                    (gbase + 0x27000) as *const u8,
                    rx_got.as_mut_ptr(),
                    rx_got.len(),
                );
                core::ptr::copy_nonoverlapping(
                    (gbase + 0x34000) as *const u8,
                    blk_got.as_mut_ptr(),
                    blk_got.len(),
                );
                blk_st_in = core::ptr::read_volatile((gbase + 0x35000) as *const u8);
                blk_st_out = core::ptr::read_volatile((gbase + 0x35001) as *const u8);
            },
        )
    }?;
    let arena_bytes_after = mem::vm_arena_used_bytes();
    let ok = r.exit_code == VMEXIT_VMMCALL
        && r.virtio_console_out == TX_MSG
        && rx_got == RX_MSG
        && blk_got == BLK_SIG
        && rx_used == 1
        && tx_used == 1
        && blk_used == 2
        && blk_st_in == 0
        && blk_st_out == 2
        && r.virtio_blk_reads == 1
        && r.virtio_blk_writes_rejected == 1
        && r.virtio_notifies == 3
        && r.guest_r8 == 1
        && r.guest_r9 == 2
        && r.guest_r10 == 2
        && r.guest_r11 == 1
        && r.guest_r12 == 0
        && arena_bytes_after == baseline;
    let mut out = String::with_capacity(384);
    write_virtio_probe_json_into(
        &mut out,
        &VirtioProbeJsonView {
            ok,
            console_tx: &r.virtio_console_out,
            console_rx: &rx_got,
            blk_sig: &blk_got,
            rx_used,
            tx_used,
            blk_used,
            blk_status_in: blk_st_in,
            blk_status_out: blk_st_out,
            blk_dev_id: r.guest_r9,
            blk_sectors: r.guest_r10,
            blk_reads: r.virtio_blk_reads,
            blk_writes_rejected: r.virtio_blk_writes_rejected,
            con_irq: r.guest_r8,
            blk_irq_before: r.guest_r11,
            blk_irq_after: r.guest_r12,
            mmio_exits: r.mmio_exits,
            notifies: r.virtio_notifies,
            arena_bytes_after,
        },
    );
    Ok(out)
}

/// Runs a 64-bit long-mode guest inside a disposable 4 MiB upper-arena slice that writes
/// `"CRANOS64_OK\n"` to emulated `COM1` (`0x3F8`), paints a signature RGBA8 pixel into shared
/// guest RAM at GPA `0x0010_0000`, returns `0xC4A0_0064` via `vmmcall`, and verifies 100% RAM reclaim.
pub fn run_long_mode_probe() -> Result<String, String> {
    let baseline = mem::vm_arena_used_bytes();
    const CODE: [u8; 54] = [
        0x48, 0xC7, 0xC6, 0x40, 0x80, 0x00, 0x00, 0xAC, 0x84, 0xC0, 0x74, 0x14, 0x88, 0xC1, 0x66,
        0xBA, 0xFD, 0x03, 0xEC, 0xA8, 0x20, 0x74, 0xF7, 0x66, 0xBA, 0xF8, 0x03, 0x88, 0xC8, 0xEE,
        0xEB, 0xE7, 0x48, 0xC7, 0xC7, 0x00, 0x00, 0x10, 0x00, 0xC7, 0x07, 0x66, 0xCC, 0x33, 0xFF,
        0xB8, 0x64, 0x00, 0xA0, 0xC4, 0x0F, 0x01, 0xD9, 0xF4,
    ];
    const MSG: &[u8] = b"CRANOS64_OK\n\0";
    let mut img = [0u8; 0x60];
    img[..CODE.len()].copy_from_slice(&CODE);
    img[0x40..0x40 + MSG.len()].copy_from_slice(MSG);

    let r = run_guest_64(4, 0x8000, 0x8000, 0, &img, 256)?;
    let arena_bytes_after = mem::vm_arena_used_bytes();
    let serial = core::str::from_utf8(&r.serial_out).unwrap_or("");
    let ok = r.exit_code == VMEXIT_VMMCALL
        && r.guest_rax == 0xC4A0_0064
        && serial == "CRANOS64_OK\n"
        && r.io_exits == 24
        && r.shared_px == [0x66, 0xCC, 0x33, 0xFF]
        && r.arena_bytes_during == (4 << 20)
        && arena_bytes_after == baseline;
    let mut out = String::with_capacity(384);
    write_long_mode_probe_json_into(
        &mut out,
        &LongModeProbeJsonView {
            ok,
            exit_code: r.exit_code,
            guest_rax: r.guest_rax,
            guest_rip: r.guest_rip,
            total_exits: r.total_exits,
            io_exits: r.io_exits,
            serial,
            shared_px: r.shared_px,
            arena_mib_during: r.arena_bytes_during >> 20,
            arena_bytes_after,
        },
    );
    Ok(out)
}

/// Runs a disposable 4 MiB AMD `SVM` guest with a synthetic RAM-backed PCIe GPU (`00:01.0`,
/// `10de:1f14`, 64 KiB BAR0 + MSI-X table at `+0x2000`) verifying live Type-1 `0xCF8`/`0xCFC`
/// enumeration, AMD `MSR 0xC001_0058` + virtual ECAM (`0xF800_0000`), dynamic [`crate::npt::NptTable`]
/// BAR mapping & relocation diffs, native NPT reads outside the 4 KiB MSI-X trap hole, isolated
/// virtual MSI-X programming (leaving backing host MSI-X bytes untouched), and shared-page forwarding.
pub fn run_pci_passthrough_probe() -> Result<String, String> {
    use alloc::alloc::{Layout, alloc_zeroed};
    use alloc::boxed::Box;
    use cranos_runtime::pci_passthrough::{
        BarKind, BarSpec, MsixCapSpec, PCI_CAP_ID_MSIX, PassthroughFuncSpec, PciAddress,
    };

    #[repr(C, align(65536))]
    struct SynthBar64K([u8; 65536]);

    let baseline = mem::vm_arena_used_bytes();
    let ptr = unsafe { alloc_zeroed(Layout::new::<SynthBar64K>()) as *mut SynthBar64K };
    if ptr.is_null() {
        return Err(String::from("alloc synthetic 64 KiB PCI BAR failed"));
    }
    let mut bar_backing = unsafe { Box::from_raw(ptr) };
    bar_backing.0[0x0000..0x0004].copy_from_slice(&0x10DE_1F14u32.to_le_bytes());
    bar_backing.0[0x2000..0x2004].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
    bar_backing.0[0x2800..0x2804].copy_from_slice(&0xCAFE_BABEu32.to_le_bytes());
    let host_bar_pa = (&bar_backing.0 as *const [u8; 65536]) as u64;

    const MSIX_CAP_OFF: u8 = 0x68;
    let mut cfg = [0u8; 256];
    cfg[0x00..0x02].copy_from_slice(&0x10DEu16.to_le_bytes());
    cfg[0x02..0x04].copy_from_slice(&0x1F14u16.to_le_bytes());
    cfg[0x06..0x08].copy_from_slice(&(1u16 << 4).to_le_bytes()); // Capabilities List
    cfg[0x0B] = 0x03; // Display controller
    cfg[0x10..0x14].copy_from_slice(&(0xF300_0000u32 | 0x4).to_le_bytes()); // 64-bit Mem BAR0 lo
    cfg[0x14..0x18].copy_from_slice(&0u32.to_le_bytes()); // 64-bit Mem BAR0 hi
    cfg[0x34] = MSIX_CAP_OFF;
    cfg[MSIX_CAP_OFF as usize] = PCI_CAP_ID_MSIX;
    cfg[MSIX_CAP_OFF as usize + 1] = 0;
    cfg[MSIX_CAP_OFF as usize + 2..MSIX_CAP_OFF as usize + 4].copy_from_slice(&3u16.to_le_bytes()); // 4 entries
    cfg[MSIX_CAP_OFF as usize + 4..MSIX_CAP_OFF as usize + 8]
        .copy_from_slice(&0x2000u32.to_le_bytes());
    cfg[MSIX_CAP_OFF as usize + 8..MSIX_CAP_OFF as usize + 12]
        .copy_from_slice(&0x3000u32.to_le_bytes());

    let spec = PassthroughFuncSpec {
        guest_dev: 1,
        guest_func: 0,
        host_addr: PciAddress::new(7, 0, 0).expect("valid host PCI address"),
        vendor_id: 0x10DE,
        device_id: 0x1F14,
        revision_id: 0xA1,
        prog_if: 0,
        subclass: 0,
        class_code: 0x03,
        subsys_vendor_id: 0x10DE,
        subsys_id: 0x1F14,
        interrupt_pin: 1,
        bars: alloc::vec![BarSpec {
            index: 0,
            kind: BarKind::Mem64 {
                prefetchable: false
            },
            host_base: host_bar_pa,
            size: 65536,
        }],
        rom: None,
        msi: None,
        msix: Some(MsixCapSpec {
            cap_offset: MSIX_CAP_OFF,
            table_size: 4,
            table_bar: 0,
            table_offset: 0x2000,
            pba_bar: 0,
            pba_offset: 0x3000,
        }),
        config_snapshot: cfg,
    };

    #[rustfmt::skip]
    const CODE: &[u8] = &[
        // 1. Type-1 PCI read 00:00.0 reg 0 -> r8d (expect 0x1480_1022)
        0x66, 0xBA, 0xF8, 0x0C,
        0xB8, 0x00, 0x00, 0x00, 0x80,
        0xEF,
        0x66, 0xBA, 0xFC, 0x0C,
        0xED,
        0x41, 0x89, 0xC0,
        // 2. Type-1 PCI read 00:01.0 reg 0 -> r9d (expect 0x1F14_10DE)
        0x66, 0xBA, 0xF8, 0x0C,
        0xB8, 0x00, 0x08, 0x00, 0x80,
        0xEF,
        0x66, 0xBA, 0xFC, 0x0C,
        0xED,
        0x41, 0x89, 0xC1,
        // 3. RDMSR 0xC001_0058 (virtual ECAM base) -> r10d (expect 0xF800_0001)
        0xB9, 0x58, 0x00, 0x01, 0xC0,
        0x0F, 0x32,
        0x41, 0x89, 0xC2,
        // 4. ECAM read 00:01.0 reg 0 at 0xF800_8000 -> r11d (expect 0x1F14_10DE)
        0xBF, 0x00, 0x80, 0x00, 0xF8,
        0x44, 0x8B, 0x1F,
        // 5. Program 64-bit BAR0 guest base to 0x0000_0000_F300_0000 and enable Mem+BusMaster (0x0006)
        0xC7, 0x47, 0x10, 0x00, 0x00, 0x00, 0xF3,
        0xC7, 0x47, 0x14, 0x00, 0x00, 0x00, 0x00,
        0x66, 0xC7, 0x47, 0x04, 0x06, 0x00,
        // 6. Native NPT read BAR0[0] at 0xF300_0000 -> r12d (expect 0x10DE_1F14)
        0xBE, 0x00, 0x00, 0x00, 0xF3,
        0x44, 0x8B, 0x26,
        // 7. Trapped MSI-X read BAR0[0x2000] -> [0x0010_0000] (expect 0, NOT 0xDEAD_BEEF)
        0x8B, 0x86, 0x00, 0x20, 0x00, 0x00,
        0xBB, 0x00, 0x00, 0x10, 0x00,
        0x89, 0x03,
        // 8. Program virtual MSI-X entry 0 (addr=0xFEE0_0000, vec=0x45, unmasked) + enable MSI-X
        0xC7, 0x86, 0x00, 0x20, 0x00, 0x00, 0x00, 0x00, 0xE0, 0xFE,
        0xC7, 0x86, 0x08, 0x20, 0x00, 0x00, 0x45, 0x00, 0x00, 0x00,
        0xC7, 0x86, 0x0C, 0x20, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x66, 0xC7, 0x47, 0x6A, 0x00, 0x80,
        // 9. Shared-page non-MSI-X read BAR0[0x2800] -> [0x0010_0004] (expect 0xCAFE_BABE)
        0x8B, 0x86, 0x00, 0x28, 0x00, 0x00,
        0x89, 0x43, 0x04,
        // 10. Relocate BAR0 via ECAM to 0xF310_0000 and read [0xF310_0000] natively -> [0x0010_0008]
        0xC7, 0x47, 0x10, 0x00, 0x00, 0x10, 0xF3,
        0xBE, 0x00, 0x00, 0x10, 0xF3,
        0x8B, 0x06,
        0x89, 0x43, 0x08,
        // 11. HC_SHUTDOWN (0xC4A0_0003)
        0xB8, 0x03, 0x00, 0xA0, 0xC4,
        0x0F, 0x01, 0xD9,
        0xF4,
    ];

    let mut msix_initial = u32::MAX;
    let mut shared_reg = 0u32;
    let mut relocated_sig = 0u32;

    let spec2 = spec.clone();
    let r = unsafe {
        run_guest_64_ex(
            GuestLaunch {
                mem_mib: 4,
                load_gpa: 0x8000,
                entry_gpa: 0x8000,
                initial_rdi: 0,
                initial_rsi: 0,
                initial_rsp: 0x000F_F000,
                linux_gdt: false,
                image: CODE,
                input_events: &[],
                blk_ro: crate::svm_mmio::BlkBacking::Slice(&[]),
                blk_rw: crate::svm_mmio::BlkBacking::Slice(&[]),
                console_rx: &[],
                max_exits: 128,
                deadline_ns: None,
                gpu_iommu: None,
                pci_passthrough: Some(PciPassthroughMode::Synthetic(alloc::vec![spec])),
                gpu_service_ctrl: false,
                direct_gpu: false,
                dedicated_ap: None,
                smp_vcpus: None,
                venus_lease: None,
                local_venus: None,
            },
            |gbase, _| {
                // Identity-map guest 2 MiB windows covering BAR0 (0xF300_0000..0xF320_0000) and ECAM (0xF800_0000).
                wr_u64(gbase, 0x3000 + 3 * 8, 0x7000 | 0x03);
                let idx_bar = ((0xF300_0000u64 - 0xC000_0000u64) >> 21) as usize;
                let idx_ecam =
                    ((crate::pci_passthrough::VIRTUAL_ECAM_BASE - 0xC000_0000u64) >> 21) as usize;
                wr_u64(gbase, 0x7000 + idx_bar * 8, 0xF300_0000u64 | 0x83);
                wr_u64(
                    gbase,
                    0x7000 + idx_ecam * 8,
                    crate::pci_passthrough::VIRTUAL_ECAM_BASE | 0x83,
                );
            },
            |gbase, _| {
                msix_initial = core::ptr::read_volatile((gbase + SHARED_FB_GPA) as *const u32);
                shared_reg = core::ptr::read_volatile((gbase + SHARED_FB_GPA + 4) as *const u32);
                relocated_sig = core::ptr::read_volatile((gbase + SHARED_FB_GPA + 8) as *const u32);
            },
        )
    }?;

    // Exercise NPT PD/PDPT reclamation across distinct 1 GiB / 512 GiB BAR relocations AND
    // interrupt slot reconfiguration while pending bits are latched.
    let npt_reclaim_ok;
    let mut irq_reconfig_ok = false;
    let mut npt_pages_peak = 0usize;
    let npt_pages_after_teardown;
    {
        use cranos_runtime::pci_passthrough::AccessWidth;
        let dummy_ram = DisposableGuestRam::allocate(4 << 20)?;
        let mut npt =
            crate::npt::NptTable::new_guest_ram(dummy_ram.phys_base, dummy_ram.size_bytes)?;
        let ram_pages = npt.table_page_count();
        let mut rt = crate::pci_passthrough::GpuPassthroughRuntime::new_synthetic(
            alloc::vec![spec2],
            dummy_ram.size_bytes as u64,
            &mut npt,
            || {},
        )?;
        let ecam = crate::pci_passthrough::VIRTUAL_ECAM_BASE + 0x8000;
        // Enable Mem + BusMaster.
        rt.mmio_write(ecam + 0x04, AccessWidth::Word, 0x0006, &mut npt, || {})?;
        let mut first_reloc_pages = None;
        let mut bounded_reloc = true;
        // Relocate across 6 distinct 1 GiB regions (including a separate 512 GiB PML4 entry).
        for &gpa in &[
            0x0000_0001_0000_0000u64,
            0x0000_0001_4000_0000u64,
            0x0000_0001_8000_0000u64,
            0x0000_0001_C000_0000u64,
            0x0000_0002_0000_0000u64,
            0x0000_0080_0000_0000u64,
        ] {
            rt.mmio_write(ecam + 0x10, AccessWidth::Dword, gpa as u32, &mut npt, || {})?;
            rt.mmio_write(
                ecam + 0x14,
                AccessWidth::Dword,
                (gpa >> 32) as u32,
                &mut npt,
                || {},
            )?;
            let count = npt.table_page_count();
            npt_pages_peak = npt_pages_peak.max(count);
            if gpa < 0x0000_0080_0000_0000 {
                if let Some(prev) = first_reloc_pages {
                    if count != prev {
                        bounded_reloc = false;
                    }
                } else {
                    first_reloc_pages = Some(count);
                }
            }
        }
        // Program MSI-X entries 0 (vec 0x45) and 1 (vec 0x46) unmasked, enable MSI-X.
        let bar = 0x0000_0080_0000_0000u64 + 0x2000;
        for (entry, vec) in [(0u64, 0x45u32), (1u64, 0x46u32)] {
            rt.mmio_write(
                bar + entry * 16,
                AccessWidth::Dword,
                0xFEE0_0000,
                &mut npt,
                || {},
            )?;
            rt.mmio_write(
                bar + entry * 16 + 8,
                AccessWidth::Dword,
                vec,
                &mut npt,
                || {},
            )?;
            rt.mmio_write(
                bar + entry * 16 + 12,
                AccessWidth::Dword,
                0,
                &mut npt,
                || {},
            )?;
        }
        rt.mmio_write(ecam + 0x6A, AccessWidth::Word, 0x8000, &mut npt, || {})?;
        let slot0 = rt.msix_slot(0, 0);
        let slot1 = rt.msix_slot(0, 1);
        if let (Some(s0), Some(s1)) = (slot0, slot1) {
            // Latch pending interrupts on BOTH slot0 (0x45) and slot1 (0x46).
            rt.latch_synthetic_msi_slot(s0);
            rt.latch_synthetic_msi_slot(s1);
            // Mask entry 0 and enable entry 2 (vec 0x47), reusing s0 while s1 stays pinned.
            rt.mmio_write(bar + 12, AccessWidth::Dword, 1, &mut npt, || {})?;
            rt.mmio_write(bar + 32, AccessWidth::Dword, 0xFEE0_0000, &mut npt, || {})?;
            rt.mmio_write(bar + 40, AccessWidth::Dword, 0x47, &mut npt, || {})?;
            rt.mmio_write(bar + 44, AccessWidth::Dword, 0, &mut npt, || {})?;
            let slot1_after = rt.msix_slot(0, 1);
            let slot2_after = rt.msix_slot(0, 2);
            let first = rt.peek_pending_guest_vector();
            if let Some(v) = first {
                rt.ack_delivered_guest_vector(v);
            }
            let second = rt.peek_pending_guest_vector();
            // Now fire entry 2's slot AFTER reconfiguration and verify 0x47 delivers cleanly.
            let mut after_fire = None;
            if let Some(s2) = slot2_after {
                rt.latch_synthetic_msi_slot(s2);
                after_fire = rt.peek_pending_guest_vector();
                if let Some(v) = after_fire {
                    rt.ack_delivered_guest_vector(v);
                }
            }
            irq_reconfig_ok = slot1_after == Some(s1)
                && slot2_after == Some(s0)
                && first == Some(0x46)
                && second.is_none()
                && after_fire == Some(0x47);
        }
        rt.teardown(&mut npt, || {});
        npt_pages_after_teardown = npt.table_page_count();
        npt_reclaim_ok = bounded_reloc && npt_pages_after_teardown == ram_pages;
        drop(rt);
        drop(npt);
        drop(dummy_ram);
    }

    let host_msix_sentinel = u32::from_le_bytes([
        bar_backing.0[0x2000],
        bar_backing.0[0x2001],
        bar_backing.0[0x2002],
        bar_backing.0[0x2003],
    ]);
    drop(bar_backing);
    let arena_bytes_after = mem::vm_arena_used_bytes();
    let ok = r.exit_code == VMEXIT_VMMCALL
        && r.guest_r8 == 0x1480_1022
        && r.guest_r9 == 0x1F14_10DE
        && r.guest_r10 == crate::pci_passthrough::VIRTUAL_ECAM_MSR_VALUE
        && r.guest_r11 == 0x1F14_10DE
        && r.guest_r12 == 0x10DE_1F14
        && msix_initial == 0
        && shared_reg == 0xCAFE_BABE
        && relocated_sig == 0x10DE_1F14
        && host_msix_sentinel == 0xDEAD_BEEF
        && r.pci_msix_vector0 == Some(0x45)
        && r.pci_npt_syncs >= 2
        && r.pci_msix_traps >= 5
        && npt_reclaim_ok
        && irq_reconfig_ok
        && arena_bytes_after == baseline;
    let mut out = String::with_capacity(512);
    write_pci_passthrough_probe_json_into(
        &mut out,
        &PciProbeJsonView {
            ok,
            host_bridge: r.guest_r8,
            gpu_id_io: r.guest_r9,
            ecam_msr: r.guest_r10,
            gpu_id_ecam: r.guest_r11,
            bar0_sig: r.guest_r12,
            msix_initial,
            shared_reg,
            relocated_sig,
            host_msix_sentinel,
            msix_vector0: r.pci_msix_vector0.unwrap_or(0),
            npt_syncs: r.pci_npt_syncs,
            msix_traps: r.pci_msix_traps,
            npt_reclaim_ok,
            npt_pages_peak,
            npt_pages_after_teardown,
            irq_reconfig_ok,
            arena_bytes_after,
        },
    );
    Ok(out)
}

/// Runs a live nested-SVM end-to-end VirtIO-GPU 1.2 Venus (`capset 4`) + `SHM` + dynamic AMD NPT
/// probe: boots a 64-bit guest with `0xD000_3000` (`venus_queue`) + dynamic `NptTable`, maps a
/// 16 KiB host-visible blob into guest `SHM` (`0x4_0000_0000`), verifies zero-copy hardware AMD
/// NPT reads/writes directly through `0x4_0000_0000`, unmaps the blob with two-phase revocation
/// (`OP_CONFIRM_REVOCATION`), and verifies 100% arena reclamation.
pub fn run_venus_probe() -> Result<String, String> {
    use cranos_runtime::gpu_protocol::{
        Frame, FrameDecoder, FrameHeader, Opcode, ServiceBackingRegions, WireStatus,
    };
    use cranos_runtime::gpu_service::{ShmWindow, VENUS_GUEST_FEATURES, VIRTIO_GPU_CAPSET_VENUS};
    use cranos_runtime::npt_plan::PAGE_4K;
    use cranos_runtime::venus_bridge::{
        VIRTIO_GPU_BLOB_MEM_HOST3D, VIRTIO_GPU_CMD_CTX_CREATE, VIRTIO_GPU_CMD_GET_CAPSET_INFO,
        VIRTIO_GPU_CMD_RESOURCE_CREATE_BLOB, VIRTIO_GPU_CMD_RESOURCE_MAP_BLOB,
        VIRTIO_GPU_CMD_RESOURCE_UNMAP_BLOB, VIRTIO_GPU_RESP_OK_CAPSET_INFO,
        VIRTIO_GPU_RESP_OK_MAP_INFO, VIRTIO_GPU_RESP_OK_NODATA, VenusBridge,
    };

    let baseline = mem::vm_arena_used_bytes();
    let service_ram = DisposableGuestRam::allocate(4 << 20)?;
    const BLOB_PFN: u64 = 0x100; // +1 MiB inside service_ram
    const INIT_MAGIC: u64 = 0xCAFE_BABE_1337_C0DE;
    const WRITE_MAGIC: u64 = 0xDEAD_BEEF_4242_1234;
    const SHM_GPA: u64 = 0x4_0000_0000;
    const SHM_LEN: u64 = 16 << 20;

    unsafe {
        core::ptr::write_bytes(service_ram.phys_base as *mut u8, 0, service_ram.size_bytes);
        wr_u64(
            service_ram.phys_base,
            (BLOB_PFN * PAGE_4K) as usize,
            INIT_MAGIC,
        );
    }

    let regions = ServiceBackingRegions {
        service_ram_hpa: service_ram.phys_base,
        service_ram_bytes: service_ram.size_bytes as u64,
        gpu_bar1: None,
    };
    let mut bridge = VenusBridge::new(regions, 2)?;
    let mut revocations_confirmed = 0u32;

    let pump = |b: &mut VenusBridge, rev_count: &mut u32| {
        let reply = |op: Opcode, gen_id: u32, seq: u64, payload: Vec<u8>| -> Vec<u8> {
            Frame {
                header: FrameHeader {
                    opcode: op,
                    status_or_flags: WireStatus::Ok as u32,
                    payload_len: payload.len() as u32,
                    client_generation: gen_id,
                    seq,
                },
                payload,
            }
            .encode()
            .unwrap_or_default()
        };
        let tx = b.drain_service_tx(1 << 20);
        if tx.is_empty() {
            return;
        }
        let mut dec = FrameDecoder::new();
        if dec.push_bytes(&tx).is_err() {
            return;
        }
        let mut rx = Vec::new();
        while let Ok(Some(f)) = dec.next_frame() {
            let g = f.header.client_generation;
            let s = f.header.seq;
            match f.header.opcode {
                Opcode::Hello => {
                    let mut p = Vec::new();
                    for v in [4u32, 0, 16, 1] {
                        p.extend_from_slice(&v.to_le_bytes());
                    }
                    rx.extend_from_slice(&reply(Opcode::Hello, 0, s, p));
                }
                Opcode::ClientOpen => {
                    let mut p = Vec::new();
                    for v in [1001u32, 0, 16, 0] {
                        p.extend_from_slice(&v.to_le_bytes());
                    }
                    rx.extend_from_slice(&reply(Opcode::ClientOpen, g, s, p));
                }
                Opcode::CreateBlob => {
                    let mut p = Vec::new();
                    p.extend_from_slice(&1u32.to_le_bytes());
                    p.extend_from_slice(&0u32.to_le_bytes());
                    rx.extend_from_slice(&reply(Opcode::CreateBlob, g, s, p));
                }
                Opcode::MapBlob => {
                    let mut p = Vec::new();
                    p.extend_from_slice(&(4 * PAGE_4K).to_le_bytes());
                    p.extend_from_slice(&1u32.to_le_bytes()); // Cached
                    p.extend_from_slice(&1u32.to_le_bytes()); // 1 PFN run
                    p.extend_from_slice(&BLOB_PFN.to_le_bytes());
                    p.extend_from_slice(&4u64.to_le_bytes());
                    rx.extend_from_slice(&reply(Opcode::MapBlob, g, s, p));
                }
                Opcode::ConfirmRevocation => {
                    *rev_count = rev_count.saturating_add(1);
                    rx.extend_from_slice(&reply(Opcode::ConfirmRevocation, g, s, Vec::new()));
                }
                op => {
                    rx.extend_from_slice(&reply(op, g, s, Vec::new()));
                }
            }
        }
        let _ = b.push_service_rx(&rx);
    };

    pump(&mut bridge, &mut revocations_confirmed);
    let shm = ShmWindow::new(SHM_GPA, SHM_LEN)?;
    let grant = bridge.register_client(shm, 16 << 20, 1280, 720)?;
    pump(&mut bridge, &mut revocations_confirmed);

    // Emit 64-bit guest bytecode probing 0xD000_3000, issuing 5 controlq chains, accessing
    // mapped SHM at 0x4_0000_0000 directly through hardware AMD NPT, and unmapping cleanly.
    let mut code = Vec::new();
    let emit_wr32 = |c: &mut Vec<u8>, off: u32, val: u32| {
        // mov dword ptr [rdi + off], val
        c.extend_from_slice(&[0xC7, 0x87]);
        c.extend_from_slice(&off.to_le_bytes());
        c.extend_from_slice(&val.to_le_bytes());
    };
    let emit_rd32_to_rbx = |c: &mut Vec<u8>, src_off: u32, dst_off: u32| {
        // mov eax, dword ptr [rdi + src_off]; mov dword ptr [rbx + dst_off], eax
        c.extend_from_slice(&[0x8B, 0x87]);
        c.extend_from_slice(&src_off.to_le_bytes());
        c.extend_from_slice(&[0x89, 0x83]);
        c.extend_from_slice(&dst_off.to_le_bytes());
    };
    // mov edi, 0xD000_3000; mov ebx, 0x0010_0000
    code.extend_from_slice(&[0xBF, 0x00, 0x30, 0x00, 0xD0]);
    code.extend_from_slice(&[0xBB, 0x00, 0x00, 0x10, 0x00]);
    emit_rd32_to_rbx(&mut code, 0x008, 0); // dev_id -> +0
    emit_wr32(&mut code, 0x014, 0); // dev_feat_sel = 0
    emit_rd32_to_rbx(&mut code, 0x010, 4); // features -> +4
    emit_wr32(&mut code, 0x0AC, 1); // shm_sel = 1 (HOST_VISIBLE)
    emit_rd32_to_rbx(&mut code, 0x0B8, 8); // shm_base lo -> +8
    emit_rd32_to_rbx(&mut code, 0x0BC, 12); // shm_base hi -> +12
    emit_rd32_to_rbx(&mut code, 0x0B0, 16); // shm_len lo -> +16
    emit_rd32_to_rbx(&mut code, 0x0B4, 20); // shm_len hi -> +20
    emit_wr32(&mut code, 0x0AC, 0); // shm_sel = 0 (absent)
    emit_rd32_to_rbx(&mut code, 0x0B0, 24); // shm_absent -> +24
    emit_rd32_to_rbx(&mut code, 0x10C, 28); // num_capsets -> +28
    emit_rd32_to_rbx(&mut code, 0x110, 32); // blob_alignment -> +32

    // Init controlq (queue 0).
    emit_wr32(&mut code, 0x070, 0); // reset
    emit_wr32(&mut code, 0x070, 3); // ACK | DRIVER
    emit_wr32(&mut code, 0x024, 0);
    emit_wr32(&mut code, 0x020, VENUS_GUEST_FEATURES);
    emit_wr32(&mut code, 0x030, 0); // queue_sel = 0
    emit_wr32(&mut code, 0x038, 16); // queue_num = 16
    emit_wr32(&mut code, 0x080, 0x20000); // desc lo
    emit_wr32(&mut code, 0x084, 0);
    emit_wr32(&mut code, 0x090, 0x21000); // avail lo
    emit_wr32(&mut code, 0x094, 0);
    emit_wr32(&mut code, 0x0A0, 0x22000); // used lo
    emit_wr32(&mut code, 0x0A4, 0);
    emit_wr32(&mut code, 0x044, 1); // queue_ready = 1
    emit_wr32(&mut code, 0x070, 7); // DRIVER_OK

    // Submit chains 0..3 sequentially (GET_CAPSET_INFO, CTX_CREATE, CREATE_BLOB, MAP_BLOB):
    // mov edx, 0x21002
    code.extend_from_slice(&[0xBA, 0x02, 0x10, 0x02, 0x00]);
    for avail_idx in 1u16..=4u16 {
        // mov word ptr [rdx], avail_idx
        code.extend_from_slice(&[0x66, 0xC7, 0x02]);
        code.extend_from_slice(&avail_idx.to_le_bytes());
        emit_wr32(&mut code, 0x050, 0); // QueueNotify(0)
    }

    // Direct hardware AMD NPT read + write at mapped Venus SHM GPA 0x4_0000_0000!
    // mov rsi, SHM_GPA
    code.extend_from_slice(&[0x48, 0xBE]);
    code.extend_from_slice(&SHM_GPA.to_le_bytes());
    // mov rax, [rsi]; mov [rbx + 40], rax
    code.extend_from_slice(&[0x48, 0x8B, 0x06, 0x48, 0x89, 0x43, 40]);
    // mov rax, WRITE_MAGIC; mov [rsi], rax
    code.extend_from_slice(&[0x48, 0xB8]);
    code.extend_from_slice(&WRITE_MAGIC.to_le_bytes());
    code.extend_from_slice(&[0x48, 0x89, 0x06]);

    // Submit chain 4 (RESOURCE_UNMAP_BLOB) -> triggers NPT unmap + TLB flush + OP_CONFIRM_REVOCATION!
    code.extend_from_slice(&[0x66, 0xC7, 0x02, 0x05, 0x00]);
    emit_wr32(&mut code, 0x050, 0);

    // HC_SHUTDOWN
    code.extend_from_slice(&[0xB8, 0x03, 0x00, 0xA0, 0xC4, 0x0F, 0x01, 0xD9, 0xF4]);

    let write_desc = |gbase: u64, idx: usize, addr: u64, len: u32, flags: u16, next: u16| unsafe {
        let off = 0x20000 + idx * 16;
        wr_u64(gbase, off, addr);
        wr_u32(gbase, off + 8, len);
        wr_u16(gbase, off + 12, flags);
        wr_u16(gbase, off + 14, next);
    };
    let build_hdr = |cmd: u32, ctx_id: u32| -> [u8; 24] {
        let mut b = [0u8; 24];
        b[0..4].copy_from_slice(&cmd.to_le_bytes());
        b[16..20].copy_from_slice(&ctx_id.to_le_bytes());
        b
    };

    let mut out_dev_id = 0u32;
    let mut out_features = 0u32;
    let mut out_shm_base = 0u64;
    let mut out_shm_len = 0u64;
    let mut out_shm_absent = 0u32;
    let mut out_capsets = 0u32;
    let mut out_blob_align = 0u32;
    let mut out_guest_read = 0u64;
    let mut resp_codes = [0u32; 5];
    let mut used_idx = 0u16;

    let mut pump_cb = |b: &mut VenusBridge| {
        pump(b, &mut revocations_confirmed);
    };

    let r = unsafe {
        run_guest_64_ex(
            GuestLaunch {
                mem_mib: 4,
                load_gpa: 0x8000,
                entry_gpa: 0x8000,
                initial_rdi: 0,
                initial_rsi: 0,
                initial_rsp: 0x000F_F000,
                linux_gdt: false,
                image: &code,
                input_events: &[],
                blk_ro: crate::svm_mmio::BlkBacking::Slice(&[]),
                blk_rw: crate::svm_mmio::BlkBacking::Slice(&[]),
                console_rx: &[],
                max_exits: 256,
                deadline_ns: None,
                gpu_iommu: None,
                pci_passthrough: None,
                gpu_service_ctrl: false,
                direct_gpu: false,
                dedicated_ap: None,
                smp_vcpus: None,
                venus_lease: None,
                local_venus: Some((grant, shm, &mut bridge, &mut pump_cb)),
            },
            |gbase, _| {
                map_virtio_mmio_guest_2m(gbase);
                // Map guest virtual 0x4_0000_0000..+2MiB -> GPA 0x4_0000_0000 in guest page tables
                // (while AMD NPT leaves 0x4_0000_0000 unmapped until RESOURCE_MAP_BLOB).
                wr_u64(gbase, 0x3000 + 16 * 8, 0x6000 | 0x03);
                wr_u64(gbase, 0x6000, SHM_GPA | 0x83);

                core::ptr::write_bytes((gbase + 0x20000) as *mut u8, 0, 0x6000);
                // Chain 0: GET_CAPSET_INFO (index 0)
                let mut r0 = [0u8; 32];
                r0[..24].copy_from_slice(&build_hdr(VIRTIO_GPU_CMD_GET_CAPSET_INFO, 0));
                core::ptr::copy_nonoverlapping(r0.as_ptr(), (gbase + 0x23000) as *mut u8, r0.len());
                write_desc(gbase, 0, 0x23000, r0.len() as u32, 1, 1);
                write_desc(gbase, 1, 0x24000, 64, 2, 0);
                wr_u16(gbase, 0x21004, 0);

                // Chain 1: CTX_CREATE (ctx_id=1, capset=VENUS)
                let mut r1 = [0u8; 96];
                r1[..24].copy_from_slice(&build_hdr(VIRTIO_GPU_CMD_CTX_CREATE, 1));
                r1[24..28].copy_from_slice(&5u32.to_le_bytes());
                r1[28..32].copy_from_slice(&VIRTIO_GPU_CAPSET_VENUS.to_le_bytes());
                r1[32..37].copy_from_slice(b"probe");
                core::ptr::copy_nonoverlapping(r1.as_ptr(), (gbase + 0x23100) as *mut u8, r1.len());
                write_desc(gbase, 2, 0x23100, r1.len() as u32, 1, 3);
                write_desc(gbase, 3, 0x24100, 64, 2, 0);
                wr_u16(gbase, 0x21006, 2);

                // Chain 2: RESOURCE_CREATE_BLOB (res_id=10, HOST3D, 16 KiB)
                let mut r2 = [0u8; 56];
                r2[..24].copy_from_slice(&build_hdr(VIRTIO_GPU_CMD_RESOURCE_CREATE_BLOB, 1));
                r2[24..28].copy_from_slice(&10u32.to_le_bytes());
                r2[28..32].copy_from_slice(&VIRTIO_GPU_BLOB_MEM_HOST3D.to_le_bytes());
                r2[32..36].copy_from_slice(&1u32.to_le_bytes());
                r2[48..56].copy_from_slice(&(4 * PAGE_4K).to_le_bytes());
                core::ptr::copy_nonoverlapping(r2.as_ptr(), (gbase + 0x23200) as *mut u8, r2.len());
                write_desc(gbase, 4, 0x23200, r2.len() as u32, 1, 5);
                write_desc(gbase, 5, 0x24200, 64, 2, 0);
                wr_u16(gbase, 0x21008, 4);

                // Chain 3: RESOURCE_MAP_BLOB (res_id=10, offset=0)
                let mut r3 = [0u8; 40];
                r3[..24].copy_from_slice(&build_hdr(VIRTIO_GPU_CMD_RESOURCE_MAP_BLOB, 1));
                r3[24..28].copy_from_slice(&10u32.to_le_bytes());
                core::ptr::copy_nonoverlapping(r3.as_ptr(), (gbase + 0x23300) as *mut u8, r3.len());
                write_desc(gbase, 6, 0x23300, r3.len() as u32, 1, 7);
                write_desc(gbase, 7, 0x24300, 64, 2, 0);
                wr_u16(gbase, 0x2100A, 6);

                // Chain 4: RESOURCE_UNMAP_BLOB (res_id=10)
                let mut r4 = [0u8; 32];
                r4[..24].copy_from_slice(&build_hdr(VIRTIO_GPU_CMD_RESOURCE_UNMAP_BLOB, 1));
                r4[24..28].copy_from_slice(&10u32.to_le_bytes());
                core::ptr::copy_nonoverlapping(r4.as_ptr(), (gbase + 0x23400) as *mut u8, r4.len());
                write_desc(gbase, 8, 0x23400, r4.len() as u32, 1, 9);
                write_desc(gbase, 9, 0x24400, 64, 2, 0);
                wr_u16(gbase, 0x2100C, 8);
            },
            |gbase, _| {
                let fb = gbase + SHARED_FB_GPA;
                out_dev_id = core::ptr::read_volatile(fb as *const u32);
                out_features = core::ptr::read_volatile((fb + 4) as *const u32);
                out_shm_base = core::ptr::read_volatile((fb + 8) as *const u64);
                out_shm_len = core::ptr::read_volatile((fb + 16) as *const u64);
                out_shm_absent = core::ptr::read_volatile((fb + 24) as *const u32);
                out_capsets = core::ptr::read_volatile((fb + 28) as *const u32);
                out_blob_align = core::ptr::read_volatile((fb + 32) as *const u32);
                out_guest_read = core::ptr::read_volatile((fb + 40) as *const u64);
                used_idx = core::ptr::read_volatile((gbase + 0x22002) as *const u16);
                for (i, slot) in resp_codes.iter_mut().enumerate() {
                    *slot = core::ptr::read_volatile(
                        (gbase + 0x24000 + (i as u64) * 0x100) as *const u32,
                    );
                }
            },
        )
    }?;
    // Pump final OP_CONFIRM_REVOCATION queued by RESOURCE_UNMAP_BLOB completion.
    pump(&mut bridge, &mut revocations_confirmed);
    let host_read_back = unsafe { rd_u64(service_ram.phys_base, (BLOB_PFN * PAGE_4K) as usize) };
    let active_spans_after = bridge.active_page_span_count();
    let pending_unmaps_after = bridge.pending_unmap_span_count();
    drop(service_ram);
    let arena_bytes_after = mem::vm_arena_used_bytes();

    let ok = r.exit_code == VMEXIT_VMMCALL
        && out_dev_id == 16
        && out_features == VENUS_GUEST_FEATURES
        && out_shm_base == SHM_GPA
        && out_shm_len == SHM_LEN
        && out_shm_absent == u32::MAX
        && out_capsets == 1
        && out_blob_align == 4096
        && used_idx == 5
        && resp_codes
            == [
                VIRTIO_GPU_RESP_OK_CAPSET_INFO,
                VIRTIO_GPU_RESP_OK_NODATA,
                VIRTIO_GPU_RESP_OK_NODATA,
                VIRTIO_GPU_RESP_OK_MAP_INFO,
                VIRTIO_GPU_RESP_OK_NODATA,
            ]
        && out_guest_read == INIT_MAGIC
        && host_read_back == WRITE_MAGIC
        && revocations_confirmed == 1
        && active_spans_after == 0
        && pending_unmaps_after == 0
        && arena_bytes_after == baseline;

    let mut out = String::with_capacity(512);
    write_venus_probe_json_into(
        &mut out,
        &VenusProbeJsonView {
            ok,
            dev_id: out_dev_id,
            features: out_features,
            shm_base: out_shm_base,
            shm_len: out_shm_len,
            shm_absent: out_shm_absent,
            capsets: out_capsets,
            blob_align: out_blob_align,
            used_idx,
            guest_read_shm: out_guest_read,
            host_read_back,
            revocations_confirmed,
            active_spans_after,
            pending_unmaps_after,
            arena_bytes_after,
        },
    );
    Ok(out)
}

const STORAGE_GUEST_INITRD_PATH: &str = "vol0:/cranos/initrd-storage.cpio";
const STORAGE_GUEST_INITRD_ESP_PATH: &str = "/EFI/cranos/STORAGE.CPO";
const STICK_GUEST_MIB: usize = 256;

struct StorageSessionGuard(&'static Service, u64);

impl Drop for StorageSessionGuard {
    fn drop(&mut self) {
        self.0.end(self.1);
    }
}

/// The disks that a storage guest gets.
#[derive(Clone, Copy)]
pub enum StorageGuest {
    /// All disks inside the computer.
    Computer,
    /// The USB disk with this number and nothing else. See [`crate::sticks`].
    Stick { place: usize, number: usize },
}

/// Cooperatively boots the isolated single-owner multi-FS `storage-service` micro-VM on the
/// shared AP vCPU pool, leasing physical partitions exclusively and serving POSIX `VFS2` RPCs.
pub async fn run_storage_service_vm(guest: StorageGuest) -> Result<(), String> {
    if !crate::smp::lapic_timer_ready() {
        return Err(String::from(
            "storage-service requires host LAPIC preemption timer",
        ));
    }
    let (bzimage, k_cached) = read_guest_kernel(guest_kernel::OWN).await?;
    let (initrd, i_cached) =
        match read_vm_boot_asset(STORAGE_GUEST_INITRD_PATH, MAX_INITRD_BYTES).await {
            Ok(b) => b,
            Err(_) => read_vm_boot_asset(STORAGE_GUEST_INITRD_ESP_PATH, MAX_INITRD_BYTES).await?,
        };
    if bzimage.len() < 0x1000 || &bzimage[0x202..0x206] != b"HdrS" {
        return Err(String::from("invalid storage-service bzImage"));
    }
    let setup_sects = if bzimage[0x1F1] == 0 {
        4
    } else {
        bzimage[0x1F1] as usize
    };
    let initrd_addr_max = u32::from_le_bytes([
        bzimage[0x22C],
        bzimage[0x22D],
        bzimage[0x22E],
        bzimage[0x22F],
    ]) as u64;
    let payload_off = (setup_sects + 1) * 512;
    if payload_off + 0x200 >= bzimage.len() {
        return Err(String::from("truncated storage-service bzImage payload"));
    }
    let payload = &bzimage[payload_off..];
    let hdr_copy_end = (0x202usize + bzimage[0x201] as usize)
        .clamp(0x268, 0x290)
        .min(bzimage.len());
    let hdr_slice = &bzimage[0x1F1..hdr_copy_end];

    // Demand paging backs only the used part of the memory. The guest of a stick gets a smaller cache,
    // because it holds the files of one slow disk.
    let (service, (generation, slots), mem_mib) = match guest {
        StorageGuest::Computer => (
            main_service(),
            crate::storage_bridge::begin_service_session().await?,
            1024usize,
        ),
        StorageGuest::Stick { place, number } => (
            stick_service(place),
            crate::storage_bridge::begin_stick_session(place, number),
            STICK_GUEST_MIB,
        ),
    };
    let _session_guard = StorageSessionGuard(service, generation);
    if slots.is_empty() {
        return Err(match guest {
            StorageGuest::Computer => {
                String::from("no eligible physical partitions for storage-service")
            }
            StorageGuest::Stick { .. } => String::from("The USB stick is not there any more."),
        });
    }
    let Some(slot_idx) = crate::svm_smp::try_acquire_smp_app_slot() else {
        return Err(String::from("all SMP pool slots are busy"));
    };
    let vcpu_count = 2usize;
    let reservation = crate::svm_smp::SmpVcpuReservation::new_pooled(slot_idx, vcpu_count);
    let leaf1 = ring0::cpuid_read(1, 0);
    let mp_tables =
        cranos_runtime::mp_table::build_mp_tables(vcpu_count, leaf1.0, leaf1.3 | (1 << 9))?;
    crate::cpu::final_rate().await;

    let mut raw_cmdline = String::with_capacity(256);
    write_storage_service_cmdline_into(
        &mut raw_cmdline,
        crate::cpu::tsc_hz() / 1000,
        slots.iter().map(|s| s.mmio_base),
    );
    let command_line = guest_kernel::command_line(guest_kernel::OWN, &raw_cmdline)?;
    crate::kprintln!(
        "[storage-service] launching gen={} parts={} k_cached={} i_cached={} pool_slot={}",
        generation,
        slots.len(),
        k_cached,
        i_cached,
        slot_idx,
    );

    const BOOT_PARAMS_GPA: u64 = 0x0001_0000;
    const CMDLINE_GPA: u64 = 0x0002_0000;
    const LOAD_GPA: u64 = 0x0100_0000;
    let ram_bytes = (mem_mib << 20) as u64;
    let initrd_cap = ram_bytes.min(if initrd_addr_max != 0 {
        initrd_addr_max + 1
    } else {
        0x37FF_FFFF
    });
    let initrd_gpa = initrd_cap.saturating_sub(initrd.len() as u64) & !0xFFFu64;
    let initrd_premap =
        (initrd_gpa > LOAD_GPA + payload.len() as u64).then_some((initrd_gpa, initrd.len()));
    let cmd = command_line.as_bytes();

    let res = unsafe {
        run_guest_sliced_ex(
            GuestLaunch {
                mem_mib,
                load_gpa: LOAD_GPA,
                entry_gpa: LOAD_GPA + 0x200,
                initial_rdi: 0,
                initial_rsi: BOOT_PARAMS_GPA,
                initial_rsp: 0x0009_0000,
                linux_gdt: true,
                image: payload,
                input_events: &[],
                blk_ro: crate::svm_mmio::BlkBacking::Slice(&[]),
                blk_rw: crate::svm_mmio::BlkBacking::Slice(&[]),
                console_rx: &[],
                max_exits: u32::MAX,
                deadline_ns: None,
                gpu_iommu: None,
                pci_passthrough: None,
                gpu_service_ctrl: false,
                direct_gpu: false,
                dedicated_ap: None,
                smp_vcpus: Some((reservation, None)),
                venus_lease: None,
                local_venus: None,
            },
            |mem| {
                let _ = mem.zero_range(BOOT_PARAMS_GPA, 4096);
                let _ = mem.write_bytes(BOOT_PARAMS_GPA + 0x1F1, hdr_slice);
                let _ = mem.write_u8(BOOT_PARAMS_GPA + 0x210, 0xFF);
                let lf = mem.read_u8(BOOT_PARAMS_GPA + 0x211).unwrap_or(0);
                let _ = mem.write_u8(BOOT_PARAMS_GPA + 0x211, lf | 0x80);
                let _ = mem.write_u16(BOOT_PARAMS_GPA + 0x224, 0xFE00);
                let _ = mem.write_u32(BOOT_PARAMS_GPA + 0x228, CMDLINE_GPA as u32);
                if let Some((gpa, _)) = initrd_premap {
                    let _ = mem.write_bytes(gpa, &initrd);
                    let _ = mem.write_u32(BOOT_PARAMS_GPA + 0x218, gpa as u32);
                    let _ = mem.write_u32(BOOT_PARAMS_GPA + 0x21C, initrd.len() as u32);
                    let _ = mem.write_u32(BOOT_PARAMS_GPA + 0x0C0, (gpa >> 32) as u32);
                    let _ =
                        mem.write_u32(BOOT_PARAMS_GPA + 0x0C4, (initrd.len() as u64 >> 32) as u32);
                }
                write_mp_tables_to_guest(mem, &mp_tables);
                write_linux_e820(mem, BOOT_PARAMS_GPA, false);
                let clen = cmd.len().min(1023);
                let _ = mem.write_bytes(CMDLINE_GPA, &cmd[..clen]);
                let _ = mem.write_u8(CMDLINE_GPA + clen as u64, 0);
            },
            |_| {},
            true,
            None,
            RunGuestExtras {
                asked_ns: 0,
                demand_premap: initrd_premap,
                storage_service: Some((service, slots)),
                snapshot_capture: None,
                smp_snapshot_capture: None,
                snapshot_restore: None,
                ..Default::default()
            },
        )
        .await?
    };
    let tail_s = res.serial_out.len().saturating_sub(1024);
    crate::kprintln!(
        "[storage-service] exited gen={} exit={:#x} serial='{}'",
        generation,
        res.exit_code,
        alloc::string::String::from_utf8_lossy(&res.serial_out[tail_s..]).trim_end(),
    );
    Ok(())
}

/// Boots a warm Shared Container Host VM for `share_group` running `/mnt/cranos_zygote`
/// so apps configured with `+share=<group>` spawn via Linux CoW `fork()` in `<50 ms`.
pub async fn run_zygote_group_vm(
    group: &str,
    image: &str,
    use_venus: bool,
    use_web: bool,
    id: cranos_runtime::surface::Binding,
) -> Result<(), String> {
    let entry = cranos_runtime::linux_app::Entry::new(
        String::from(image),
        String::from("zygote"),
        format_joined_3("Shared: ", group, ""),
        use_web,
        false,
        false,
        None,
        if use_venus {
            Some(cranos_runtime::render::Backend::Venus)
        } else {
            None
        },
        false,
        false,
        None,
        None,
        None,
        0, // dynamic auto RAM
        0, // dynamic auto vCPUs
    )
    .and_then(|e| e.with_policy(true, Vec::new(), Some(String::from(group))))
    .map_err(String::from)?;
    let host_caps = cranos_runtime::zygote::ZygoteHostCaps::from_entry(&entry);
    let _guard =
        crate::zygote_bridge::register_group_vm(group, image, id, host_caps, false, false)?;
    run_installed_with_handoff(&entry, id, None).await
}

/// Boots a real 64-bit Linux kernel + initramfs in 1-vCPU sparse mode and captures a
/// SHA-256-verified `CRANSNP2` [`crate::vm_snapshot_host::LiveVmSnapshot`] when guest
/// userspace invokes `VMMCALL(HC_SNAPSHOT_READY)`.
pub async fn capture_linux_snapshot_http(
    name: &str,
    kernel_path: Option<&str>,
    initrd_path: Option<&str>,
    blk_ro_path: Option<&str>,
    mem_mib: usize,
    timeout_ms: u64,
) -> Result<String, String> {
    let _caps = require_svm_caps()?;
    let kpath = match kernel_path {
        Some(p) if !p.is_empty() => p,
        _ => guest_kernel::OWN,
    };
    let ipath = match initrd_path {
        Some(p) if !p.is_empty() => p,
        _ => "/EFI/cranos/SNAPINIT.CPO",
    };
    let t_start = crate::cpu::now_nanos();
    let (bzimage, _) = read_guest_kernel(kpath).await?;
    let (initrd, _) = read_vm_boot_asset(ipath, MAX_INITRD_BYTES).await?;
    if bzimage.len() < 0x1000 || &bzimage[0x202..0x206] != b"HdrS" {
        return Err(String::from("invalid Linux bzImage for snapshot capture"));
    }
    let setup_sects = if bzimage[0x1F1] == 0 {
        4
    } else {
        bzimage[0x1F1] as usize
    };
    let initrd_addr_max = u32::from_le_bytes([
        bzimage[0x22C],
        bzimage[0x22D],
        bzimage[0x22E],
        bzimage[0x22F],
    ]) as u64;
    let payload_off = (setup_sects + 1) * 512;
    if payload_off + 0x200 >= bzimage.len() {
        return Err(String::from("truncated Linux bzImage payload"));
    }
    let payload = &bzimage[payload_off..];
    let hdr_copy_end = (0x202usize + bzimage[0x201] as usize)
        .clamp(0x268, 0x290)
        .min(bzimage.len());
    let hdr_slice = &bzimage[0x1F1..hdr_copy_end];
    let blk_ro = match blk_ro_path {
        Some(p) if !p.is_empty() => {
            crate::svm_mmio::BlkBacking::File(crate::svm_mmio::GuestDiskFile::open_later(p).await?)
        }
        _ => crate::svm_mmio::BlkBacking::Slice(&[]),
    };
    let mem_mib = mem_mib.clamp(192, cranos_runtime::guest_memory::MAX_GUEST_RAM_MIB);
    crate::cpu::final_rate().await;
    let calibrated_lpj = (crate::cpu::tsc_hz() / 250).clamp(1_000_000, 100_000_000);
    let mut raw_cmdline = String::with_capacity(256);
    write_snapshot_capture_cmdline_into(
        &mut raw_cmdline,
        calibrated_lpj,
        crate::cpu::tsc_hz() / 1000,
    );
    let command_line = guest_kernel::command_line(kpath, &raw_cmdline)?;
    let cmd = command_line.as_bytes();
    const BOOT_PARAMS_GPA: u64 = 0x0001_0000;
    const CMDLINE_GPA: u64 = 0x0002_0000;
    const LOAD_GPA: u64 = 0x0100_0000;
    let ram_bytes_est = (mem_mib << 20).div_ceil(2 << 20) * (2 << 20);
    let cap = GuestRamLayout::new(ram_bytes_est)
        .low_bytes()
        .min(if initrd_addr_max != 0 {
            initrd_addr_max + 1
        } else {
            0x37FF_FFFF
        });
    let initrd_gpa = cap.saturating_sub(initrd.len() as u64) & !0xFFFu64;
    let initrd_premap =
        (initrd_gpa > LOAD_GPA + payload.len() as u64).then_some((initrd_gpa, initrd.len()));

    let res = unsafe {
        run_guest_sliced_ex(
            GuestLaunch {
                mem_mib,
                load_gpa: LOAD_GPA,
                entry_gpa: LOAD_GPA + 0x200,
                initial_rdi: 0,
                initial_rsi: BOOT_PARAMS_GPA,
                initial_rsp: 0x0009_0000,
                linux_gdt: true,
                image: payload,
                input_events: &[],
                blk_ro,
                blk_rw: crate::svm_mmio::BlkBacking::Slice(&[]),
                console_rx: &[],
                max_exits: 8_000_000,
                deadline_ns: Some(
                    crate::cpu::now_nanos()
                        .saturating_add(timeout_ms.clamp(1_000, 180_000) * 1_000_000),
                ),
                gpu_iommu: None,
                pci_passthrough: None,
                gpu_service_ctrl: false,
                direct_gpu: false,
                dedicated_ap: None,
                smp_vcpus: None,
                venus_lease: None,
                local_venus: None,
            },
            |mem| {
                let _ = mem.zero_range(BOOT_PARAMS_GPA, 4096);
                let _ = mem.write_bytes(BOOT_PARAMS_GPA + 0x1F1, hdr_slice);
                let _ = mem.write_u8(BOOT_PARAMS_GPA + 0x210, 0xFF);
                let lf = mem.read_u8(BOOT_PARAMS_GPA + 0x211).unwrap_or(0);
                let _ = mem.write_u8(BOOT_PARAMS_GPA + 0x211, lf | 0x80);
                let _ = mem.write_u16(BOOT_PARAMS_GPA + 0x224, 0xFE00);
                let _ = mem.write_u32(BOOT_PARAMS_GPA + 0x228, CMDLINE_GPA as u32);
                if let Some((gpa, _)) = initrd_premap {
                    let _ = mem.write_bytes(gpa, &initrd);
                    let _ = mem.write_u32(BOOT_PARAMS_GPA + 0x218, gpa as u32);
                    let _ = mem.write_u32(BOOT_PARAMS_GPA + 0x21C, initrd.len() as u32);
                    let _ = mem.write_u32(BOOT_PARAMS_GPA + 0x0C0, (gpa >> 32) as u32);
                    let _ =
                        mem.write_u32(BOOT_PARAMS_GPA + 0x0C4, (initrd.len() as u64 >> 32) as u32);
                }
                write_linux_e820(mem, BOOT_PARAMS_GPA, false);
                let clen = cmd.len().min(1023);
                let _ = mem.write_bytes(CMDLINE_GPA, &cmd[..clen]);
                let _ = mem.write_u8(CMDLINE_GPA + clen as u64, 0);
            },
            |_| {},
            true,
            None,
            RunGuestExtras {
                asked_ns: 0,
                demand_premap: initrd_premap,
                storage_service: None,
                snapshot_capture: Some(String::from(name)),
                smp_snapshot_capture: None,
                snapshot_restore: None,
                ..Default::default()
            },
        )
        .await?
    };

    let total_ms = crate::cpu::now_nanos().saturating_sub(t_start) / 1_000_000;
    let snap = crate::vm_snapshot_host::get_snapshot(name)
        .ok_or_else(|| format_snapshot_missing_err(name, res.exit_code, &res.serial_out))?;
    let cookie_gpa = snap
        .manifest
        .platform
        .as_ref()
        .map_or(0u64, |p| p.cookie_gpa);
    let vcpu_rip = snap.manifest.vcpus.first().map_or(0u64, |v| v.rip);
    let mut out = String::with_capacity(256 + res.serial_out.len().min(1024));
    write_snapshot_capture_json_into(
        &mut out,
        &SnapshotCaptureJsonView {
            name: &snap.name,
            total_ms,
            capture_us: res.captured_snapshot_us,
            chunks: snap.chunk_frames.len(),
            footprint_mib: snap.chunk_frames.len() * 2,
            ram_mib: snap.manifest.mem_mib as usize,
            cookie_gpa,
            vcpu_rip,
            exits: u64::from(res.total_exits),
            serial_out: &res.serial_out,
        },
    );
    Ok(out)
}

/// Restores a real 64-bit Linux `CRANSNP2` snapshot via sub-millisecond hardware 2 MiB AMD NPT
/// CoW fork (optionally round-tripping through `CRANDSK2` persistent disk format first), injects
/// a fresh per-clone [`cranos_runtime::vm_snapshot::SnapshotCookie`], runs the clone to shutdown,
/// and verifies the original immutable snapshot chunks remain 100% unmodified.
pub async fn restore_linux_snapshot_http(
    name: &str,
    open_url: &str,
    open_file: &str,
    blk_ro_path: Option<&str>,
    disk_roundtrip: bool,
    timeout_ms: u64,
) -> Result<String, String> {
    let orig_snap = crate::vm_snapshot_host::get_snapshot(name)
        .ok_or_else(|| format_joined_3("unknown snapshot '", name, "'"))?;
    let tsc_hz = crate::cpu::tsc_hz().max(1);
    let tsc_to_us = |dt: u64| -> u64 { ((dt as u128) * 1_000_000u128 / (tsc_hz as u128)) as u64 };

    let mut disk_bytes_len = 0usize;
    let mut disk_encode_us = 0u64;
    let mut disk_decode_us = 0u64;
    let active_snap = if disk_roundtrip {
        let t0 = unsafe { core::arch::x86_64::_rdtsc() };
        let bytes = orig_snap.to_disk_bytes()?;
        disk_encode_us = tsc_to_us(unsafe { core::arch::x86_64::_rdtsc() }.wrapping_sub(t0));
        disk_bytes_len = bytes.len();
        let t1 = unsafe { core::arch::x86_64::_rdtsc() };
        let reloaded = crate::vm_snapshot_host::LiveVmSnapshot::from_disk_bytes(&bytes)?;
        disk_decode_us = tsc_to_us(unsafe { core::arch::x86_64::_rdtsc() }.wrapping_sub(t1));
        reloaded
    } else {
        Arc::clone(&orig_snap)
    };

    // The clone must change no chunk of the snapshot.
    let chunks_before = orig_snap.manifest_with_hashes().chunks;
    let restore_gen = orig_snap.clones_spawned.load(Ordering::Relaxed) + 1;
    let cookie = crate::vm_snapshot_host::make_fresh_cookie(restore_gen, open_url, open_file);
    let blk_ro = match blk_ro_path {
        Some(p) if !p.is_empty() => {
            crate::svm_mmio::BlkBacking::File(crate::svm_mmio::GuestDiskFile::open_later(p).await?)
        }
        _ => crate::svm_mmio::BlkBacking::Slice(&[]),
    };
    let t_run0 = unsafe { core::arch::x86_64::_rdtsc() };
    let res = unsafe {
        run_guest_sliced_ex(
            GuestLaunch {
                mem_mib: active_snap.manifest.mem_mib as usize,
                load_gpa: 0x0100_0000,
                entry_gpa: 0x0100_0200,
                initial_rdi: 0,
                initial_rsi: 0,
                initial_rsp: 0,
                linux_gdt: true,
                image: &[],
                input_events: &[],
                blk_ro,
                blk_rw: crate::svm_mmio::BlkBacking::Slice(&[]),
                console_rx: &[],
                max_exits: 4_000_000,
                deadline_ns: Some(
                    crate::cpu::now_nanos()
                        .saturating_add(timeout_ms.clamp(1_000, 180_000) * 1_000_000),
                ),
                gpu_iommu: None,
                pci_passthrough: None,
                gpu_service_ctrl: false,
                direct_gpu: false,
                dedicated_ap: None,
                smp_vcpus: None,
                venus_lease: None,
                local_venus: None,
            },
            |_| {},
            |_| {},
            true,
            None,
            RunGuestExtras {
                asked_ns: 0,
                demand_premap: None,
                storage_service: None,
                snapshot_capture: None,
                smp_snapshot_capture: None,
                snapshot_restore: Some((Arc::clone(&active_snap), cookie.clone())),
                ..Default::default()
            },
        )
        .await?
    };
    let total_us = tsc_to_us(unsafe { core::arch::x86_64::_rdtsc() }.wrapping_sub(t_run0));
    if disk_roundtrip {
        orig_snap.clones_spawned.fetch_add(1, Ordering::Relaxed);
        orig_snap.record_cow_faults(res.cow_faults);
    }
    let snapshot_intact = orig_snap.manifest_with_hashes().chunks == chunks_before;

    let ok = res.shutdown == Some(0) && snapshot_intact && !res.timed_out;
    let mut out = String::with_capacity(384 + res.serial_out.len().min(2048));
    write_snapshot_restore_json_into(
        &mut out,
        &SnapshotRestoreJsonView {
            ok,
            name,
            restore_gen,
            fork_us: res.fork_us,
            total_us,
            cow_faults: res.cow_faults,
            demand_faults: res.demand_faults,
            exits: u64::from(res.total_exits),
            shutdown: res.shutdown,
            timed_out: res.timed_out,
            disk_roundtrip,
            disk_bytes: disk_bytes_len,
            disk_encode_us,
            disk_decode_us,
            snapshot_intact,
            epoch_secs: cookie.epoch_secs,
            rng0: cookie.rng64[0],
            serial_out: &res.serial_out,
        },
    );
    Ok(out)
}

pub fn status_json() -> String {
    let c = probe();
    let vendor = core::str::from_utf8(&c.vendor).unwrap_or("unknown");
    let smp_exits = crate::svm_smp::exit_stats_snap();
    let service_exits = service_exit_stats_snap();
    let page_waits = crate::svm_smp::page_waits_snap();
    let vcpu_pool = crate::svm_smp::vcpu_pool_stats_json();
    let storage_service = crate::storage_bridge::status_json();
    let zygote = crate::zygote_bridge::status_json();
    let snapshots = crate::vm_snapshot_host::status_json();
    let cap = 768 + vcpu_pool.len() + storage_service.len() + zygote.len() + snapshots.len();
    let mut out = String::with_capacity(cap);
    write_svm_status_json_into(
        &mut out,
        &SvmStatusView {
            vendor,
            is_amd: c.is_amd,
            svm_supported: c.svm_supported,
            svmdis: c.svmdis,
            svm_lock: c.svm_lock,
            rev: c.rev,
            nasid: c.nasid,
            npt: c.npt,
            lbr_virt: c.lbr_virt,
            nrips: c.nrips,
            vmcb_clean: c.vmcb_clean,
            flush_by_asid: c.flush_by_asid,
            decode_assists: c.decode_assists,
            ready_for_vmrun: c.svm_supported && !c.svmdis && c.npt && c.nasid >= 2,
            vm_arena_used_bytes: mem::vm_arena_used_bytes(),
            sparse_guest_ram_bytes: mem::sparse_guest_ram_bytes(),
            probe_runs: PROBE_RUNS.load(Ordering::Relaxed),
            last_exit_code: LAST_EXIT_CODE.load(Ordering::Relaxed),
            last_guest_rax: LAST_GUEST_RAX.load(Ordering::Relaxed),
            last_window_w: LAST_WINDOW_W.load(Ordering::Relaxed),
            last_window_h: LAST_WINDOW_H.load(Ordering::Relaxed),
            last_window_presents: LAST_WINDOW_PRESENTS.load(Ordering::Relaxed),
            smp_exits,
            service_exits,
            page_waits,
            vcpu_pool_json: &vcpu_pool,
            storage_service_json: &storage_service,
            zygote_json: &zygote,
            vm_snapshots_json: &snapshots,
        },
    );
    out
}
