use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU64};

use cranos_runtime::clock_rate::Moment;
use cranos_runtime::frame_pool::SparseVmId;
use cranos_runtime::guest_apics::{Apic, Apics};
use cranos_runtime::guest_tcp::LocalTcpServer;
use cranos_runtime::npt_plan::PAGE_2M;
use cranos_runtime::win_snapshot::{
    BinWriter, StoredProcessor, WIN_VMCB_SAVE_BYTES, WinChunkDesc, WinClockAnchor,
    WinSnapshotManifest, WinSourceFingerprint, WinVcpuState,
};

use super::super::api::{BOCHS_FB_FRAMES, UefiExecBox};
use super::super::disks::UefiDiskSet;
use super::super::processors::{Processor, Processors};
use super::state::{STORED, StoredGuest};
use crate::kprintln;
use crate::mem;
use crate::npt::NptTable;
use crate::svm::{SAVE_ES, SAVE_RAX, SAVE_RSP, SAVE_SPEC_CTRL, rd_u64};
use crate::sync::SpinMutex;

pub(in crate::svm_uefi) struct Stopped<'a> {
    pub vm_id: SparseVmId,
    pub npt: &'a NptTable,
    pub exec: &'a UefiExecBox,
    pub first: &'a Processor,
    // The other ones stand still between two instructions.
    pub all: &'a Processors,
    pub apics: &'a Apics,
    pub picture: &'a [u64; BOCHS_FB_FRAMES],
    pub picture_gpa: u64,
    pub varstore: Vec<u8>,
    // The time of the copy, for each clock of the guest.
    pub now: Moment,
    pub agent: Option<LocalTcpServer>,
}

pub(in crate::svm_uefi) fn keep(
    guest: Stopped<'_>,
    disk: &mut UefiDiskSet,
    source: WinSourceFingerprint,
    quiet: bool,
) -> Result<(), String> {
    let Stopped {
        exec,
        first,
        apics,
        now,
        ..
    } = guest;
    let vmcb = first.vmcb;
    let kernel_devices = {
        let mut blob = BinWriter::new();
        exec.legacy.save(&mut blob);
        first.mtrrs.save(&mut blob);
        let (ier, lcr, mcr, scr) = exec.uart.snapshot_state();
        blob.put_raw(&[ier, lcr, mcr, scr]);
        blob.into_vec()
    };
    let mapped = guest.npt.mapped_chunks();
    let piece = |index: usize, gpa: u64| WinChunkDesc {
        chunk_idx: index as u32,
        gpa,
        byte_len: PAGE_2M as u32,
        sha256: [0; 32],
    };
    let mut ram = Vec::with_capacity(mapped.len());
    let mut ram_chunks = Vec::with_capacity(mapped.len());
    for (index, gpa, hpa) in mapped {
        ram.push((index, hpa));
        ram_chunks.push(piece(index, gpa));
    }
    let mut picture = Vec::with_capacity(guest.picture.len());
    for (index, &frame) in guest.picture.iter().enumerate() {
        picture.push((index, frame));
    }
    let mut fb_chunks = Vec::with_capacity(BOCHS_FB_FRAMES);
    for index in 0..BOCHS_FB_FRAMES {
        fb_chunks.push(piece(index, guest.picture_gpa + index as u64 * PAGE_2M));
    }
    let manifest = WinSnapshotManifest {
        source,
        clock: WinClockAnchor {
            guest_tsc: unsafe { crate::guest_clock::guest_tsc(vmcb, now.tsc) },
            guest_elapsed_ns: exec.hyperv.elapsed_ns(now.ns),
            tsc_hz: unsafe { crate::guest_clock::guest_hz(vmcb) },
        },
        vcpu: unsafe { registers(first, &apics[0]) },
        lapic: apics[0].lapic.snapshot_state(now.tsc),
        bochs_fb_gpa: guest.picture_gpa,
        fw_varstore: guest.varstore,
        pci_blob: exec.pci.encode_snapshot(),
        vbe_blob: exec.vbe.encode_snapshot(),
        nvme_blob: exec.nvme.encode_snapshot(),
        xhci_blob: exec.xhci.encode_snapshot(),
        e1000_blob: exec.e1000.encode_snapshot(),
        eth_bridge_blob: exec.eth_bridge.encode_snapshot(),
        ioapic_blob: exec.ioapic.encode_snapshot(),
        hpet_blob: exec.hpet.encode_snapshot(now.ns),
        acpi_pm_blob: exec.acpi_pm.encode_snapshot(now.ns),
        cmos_blob: exec.cmos.encode_snapshot(),
        hyperv_blob: exec.hyperv.encode_snapshot(now.ns),
        ps2_blob: exec.legacy.ps2.encode_snapshot(),
        fw_cfg_blob: exec.fw_cfg.encode_snapshot(),
        legacy_misc_blob: kernel_devices,
        ram_chunks,
        fb_chunks,
        cow_pages: Vec::new(),
    };
    let mut frames = Vec::with_capacity(ram.len() + picture.len());
    frames.extend_from_slice(&ram);
    frames.extend_from_slice(&picture);
    if !mem::keep_guest_frames(guest.vm_id, &frames) {
        return Err(String::from(
            "a part of the memory belongs to somebody else",
        ));
    }
    let mut others = Vec::with_capacity(apics.count().saturating_sub(1));
    for id in 1..apics.count() {
        // SAFETY: see `Stopped::all`. The caller holds the lock of the guest.
        let (p, apic) = (unsafe { &*guest.all.at(id) }, &apics[id]);
        let mut mtrrs = BinWriter::new();
        p.mtrrs.save(&mut mtrrs);
        others.push(StoredProcessor {
            registers: unsafe { registers(p, apic) },
            lapic: apic.lapic.snapshot_state(now.tsc),
            mtrrs: mtrrs.into_vec(),
            start: apic.start,
            nmi: apic.nmi,
            assist_page: p.assist_page,
        });
    }
    let copy = Arc::new(StoredGuest {
        manifest,
        others,
        ram,
        picture,
        disks: disk.take_changes(),
        read: Arc::default(),
        network_card: exec.pci.has_network_card(),
        agent: guest.agent,
        quiet,
        start_pages: SpinMutex::default(),
        record: SpinMutex::new(None),
        saved: AtomicBool::new(false),
        starts: AtomicU64::new(0),
    });
    kprintln!("[uefi] stored the guest: {}", copy.describe());
    // The old copy gives its memory back after the lock is free.
    let old = STORED.lock().replace(copy);
    drop(old);
    Ok(())
}

#[inline]
pub(super) fn host_has_v_spec_ctrl() -> bool {
    (core::arch::x86_64::__cpuid(0x8000_000A).edx & (1 << 20)) != 0
}

unsafe fn registers(p: &Processor, apic: &Apic) -> WinVcpuState {
    let (vmcb, regs) = (p.vmcb, &p.regs);
    let spec_ctrl = if host_has_v_spec_ctrl() {
        unsafe { rd_u64(vmcb, SAVE_SPEC_CTRL) }
    } else {
        p.spec_ctrl
    };
    WinVcpuState {
        rax: unsafe { rd_u64(vmcb, SAVE_RAX) },
        rbx: regs.rbx,
        rcx: regs.rcx,
        rdx: regs.rdx,
        rsi: regs.rsi,
        rdi: regs.rdi,
        rbp: regs.rbp,
        rsp: unsafe { rd_u64(vmcb, SAVE_RSP) },
        r8: regs.r8,
        r9: regs.r9,
        r10: regs.r10,
        r11: regs.r11,
        r12: regs.r12,
        r13: regs.r13,
        r14: regs.r14,
        r15: regs.r15,
        vmcb_save: unsafe { save_area(vmcb) }.to_vec(),
        xcr0: p.xcr0,
        xsave: p.guest_xs.as_bytes().to_vec(),
        tsc_aux: p.tsc_aux,
        spec_ctrl,
        apic_base_msr: apic.base,
        lapic_irr: apic.irr,
        halted: p.hlt.is_halted(),
    }
}

pub(super) unsafe fn save_area<'a>(vmcb: u64) -> &'a mut [u8] {
    unsafe {
        core::slice::from_raw_parts_mut((vmcb as usize + SAVE_ES) as *mut u8, WIN_VMCB_SAVE_BYTES)
    }
}
