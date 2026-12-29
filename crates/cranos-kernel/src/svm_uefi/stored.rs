//! The stored guest. CranOS stops a started Windows between two instructions and keeps its memory, its processor,
//! its devices and its changed disk blocks. Each new container goes on from this copy.
//!
//! A container reads the memory and the disk blocks of the copy. A write makes a private piece first,
//! so the copy never changes and two containers never see each other. No firmware and no Windows
//! starts for a container. A reset inside a container starts the firmware on the disk of the container.
//!
//! The copy fits only the disk from which it came, because the memory of the guest holds parts of its
//! file system. [`find`] compares the [`WinSourceFingerprint`] before each start.
//!
//! The copy lies in RAM. It can hold the logins of a person, so it goes to a disk only encrypted, see [`disk`].

use alloc::string::String;
use alloc::sync::{Arc, Weak};
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use cranos_runtime::clock_rate::Moment;
use cranos_runtime::frame_pool::SparseVmId;
use cranos_runtime::guest_tcp::LocalTcpServer;
use cranos_runtime::kernel_io_pass2_fs_hda_uefi_hotpath::{
    write_disk_no_stamp_err_into, write_stored_guest_proc_mismatch_err_into,
    write_win_snapshot_error_into,
};
use cranos_runtime::kernel_llm_loader_audio_idt_hotpath::WinSnapshotSha256;
use cranos_runtime::kernel_mmio_snap_tls_hotpath::{
    StoredGuestStatusView, disk_rev_tag_path, encode_hex_16_stack, push_own_disk_tag_into,
    write_disk_rev_tag_into, write_prefixed_err_into, write_stored_guest_describe_into,
    write_stored_guest_status_json_into,
};
use cranos_runtime::kernel_pass3_svm_uefi_hw_hotpath::with_stored_guest_describe;
use cranos_runtime::npt_plan::PAGE_2M;
use cranos_runtime::page_copies::{PageSet, StartPages};
use cranos_runtime::virtual_nvme::{FrozenCowLayer, VirtualNvme};
use cranos_runtime::win_platform::{
    AcpiPm, BochsVbe, HyperVState, Ps2Controller, VirtualCmos, VirtualHpet,
};
use cranos_runtime::win_snapshot::{
    BinReader, BinWriter, StoredProcessor, TemplateOrigin, WIN_GUEST_LAYOUT_VERSION,
    WIN_VMCB_SAVE_BYTES, WinChunkDesc, WinClockAnchor, WinSnapshotError, WinSnapshotManifest,
    WinSourceFingerprint, WinVcpuState, sha256_bytes,
};

use cranos_runtime::windows_container::partitions;

use super::api::*;
use super::disks::*;
use super::platform::*;
use super::processors::*;
use crate::kprintln;
use crate::mem;
use crate::npt::NptTable;
use crate::svm::GuestRegs;
use crate::svm::SAVE_ES;
use crate::svm::SAVE_RAX;
use crate::svm::SAVE_RSP;
use crate::svm::SAVE_SPEC_CTRL;
use crate::svm::VMCB_INT_CTL;
use crate::svm::rd_u32;
use crate::svm::rd_u64;
use crate::svm::wr_u32;
use crate::svm::wr_u64;
use crate::sync::SpinMutex;
use cranos_runtime::guest_apics::Apic;
use cranos_runtime::guest_apics::Apics;
use cranos_runtime::guest_eth::GuestEthBridge;
use cranos_runtime::ioapic::VirtualIoapic;
use cranos_runtime::read_blocks::ReadBlocks;
use cranos_runtime::virtual_e1000::VirtualE1000;
use cranos_runtime::virtual_pci::VirtualPciBus;
use cranos_runtime::virtual_xhci::VirtualXhci;

pub(super) mod disk;

static STORED: SpinMutex<Option<Arc<StoredGuest>>> = SpinMutex::new(None);
static LEAVING: SpinMutex<Weak<StoredGuest>> = SpinMutex::new(Weak::new());

pub(super) struct StoredGuest {
    manifest: WinSnapshotManifest,
    others: Vec<StoredProcessor>,
    ram: Vec<(usize, u64)>,
    picture: Vec<(usize, u64)>,
    disks: Vec<Arc<FrozenCowLayer>>,
    read: Arc<SpinMutex<ReadBlocks>>,
    network_card: bool,
    agent: Option<LocalTcpServer>,
    quiet: bool,
    start_pages: SpinMutex<StartPages>,
    record: SpinMutex<Option<[u8; 32]>>,
    saved: AtomicBool,
    starts: AtomicU64,
}

impl Drop for StoredGuest {
    fn drop(&mut self) {
        mem::release_kept_guest_frames(&self.ram);
        mem::release_kept_guest_frames(&self.picture);
    }
}

pub(super) struct Stopped<'a> {
    pub vm_id: SparseVmId,
    pub npt: &'a NptTable,
    pub exec: &'a UefiExecBox,
    pub first: &'a Processor,
    /// The other ones stand still between two instructions.
    pub all: &'a Processors,
    pub apics: &'a Apics,
    pub picture: &'a [u64; BOCHS_FB_FRAMES],
    pub picture_gpa: u64,
    pub varstore: Vec<u8>,
    /// The time of the copy, for each clock of the guest.
    pub now: Moment,
    pub agent: Option<LocalTcpServer>,
}

pub(super) fn source_of(
    firmware_sha256: [u8; 32],
    disk: &UefiDiskSet,
    ram_bytes: usize,
) -> Result<WinSourceFingerprint, String> {
    // A disk that CranOS makes itself can stand behind the disk image.
    let [
        GuestDisk {
            source,
            total_sectors,
            ..
        },
        own @ ..,
    ] = disk.namespaces.as_slice()
    else {
        return Err(String::from("the guest has no disk"));
    };
    let (path, stamp) = match source {
        DiskSource::File { path, file } => (path.as_str(), file.stamp().map_err(String::from)),
        DiskSource::Raw {
            disk_idx,
            hw_identity,
        } => (hw_identity.as_str(), disk_stamp(*disk_idx)),
        DiskSource::Memory { .. } => {
            return Err(String::from("the guest has only disks of CranOS"));
        }
    };
    let mut own_disks = if own.is_empty() {
        String::new()
    } else {
        String::with_capacity(own.len().saturating_mul(80))
    };
    for disk in own {
        let DiskSource::Memory { name, sha256, .. } = &disk.source else {
            return Err(String::from("only a guest with one own disk can be stored"));
        };
        push_own_disk_tag_into(&mut own_disks, name, sha256);
    }
    let stamp = stamp.map_err(|err| {
        let mut msg = String::with_capacity(28 + path.len() + err.len());
        write_disk_no_stamp_err_into(&mut msg, path, &err);
        msg
    })?;
    let mut disk_rev_tag = String::with_capacity(own_disks.len() + path.len() + stamp.len() + 4);
    write_disk_rev_tag_into(&mut disk_rev_tag, &own_disks, path, &stamp);
    Ok(WinSourceFingerprint {
        firmware_sha256,
        disk_rev_tag,
        total_sectors: *total_sectors,
        mem_mib: (ram_bytes >> 20) as u32,
        guest_layout_version: WIN_GUEST_LAYOUT_VERSION,
        // Nobody can prove that a started Windows holds nothing private.
        origin: TemplateOrigin::OwnerPersonalWindows,
    })
}

fn disk_stamp(disk: usize) -> Result<String, String> {
    let mut table = [0; 512];
    let mut first = |sector: u64, to: &mut [u8; 512]| {
        let read = crate::nvme::read_bytes(disk, sector * 512, to).is_ok();
        if sector == 1 {
            table = *to;
        }
        read
    };
    let starts = partitions(&mut first)?;
    let mut hasher = WinSnapshotSha256::new();
    hasher.update(&table);
    for start in starts {
        if let Some(pages) = crate::ntfs::restart_pages(disk, start) {
            hasher.update(&pages);
        }
    }
    let sum = hasher.finalize();
    let head: [u8; 16] = core::array::from_fn(|i| sum[i]);
    let hex = encode_hex_16_stack(&head);
    Ok(String::from(core::str::from_utf8(&hex).unwrap_or("")))
}

pub(super) fn find(
    firmware_sha256: [u8; 32],
    disk: &UefiDiskSet,
    ram_bytes: usize,
    wish: &UefiVmLaunchConfig,
) -> Result<Option<Arc<StoredGuest>>, String> {
    let Some(copy) = STORED.lock().clone() else {
        return Ok(None);
    };
    if copy.agent.is_some() != wish.agent_mode {
        return Err(String::from("only one of them has the agent of CranOS"));
    }
    // The system in the memory has drivers for its cards. A card cannot appear or go.
    if copy.network_card != (wish.network != GuestNetwork::NoCard) {
        return Err(String::from("only one of them has a network card"));
    }
    if wish
        .processors
        .is_some_and(|count| count != copy.processors())
    {
        let mut msg = String::with_capacity(64);
        write_stored_guest_proc_mismatch_err_into(&mut msg, copy.processors());
        return Err(msg);
    }
    let wanted = source_of(firmware_sha256, disk, ram_bytes)?;
    match copy.manifest.source.validate_for_restore(&wanted, false) {
        Ok(()) => {
            copy.starts.fetch_add(1, Ordering::Relaxed);
            Ok(Some(copy))
        }
        Err(why) => {
            // A changed disk never becomes the old one again.
            if matches!(
                why,
                WinSnapshotError::DiskRevisionMismatch | WinSnapshotError::DiskSizeMismatch
            ) && disk_rev_tag_path(&copy.manifest.source.disk_rev_tag)
                == disk_rev_tag_path(&wanted.disk_rev_tag)
            {
                forget();
            }
            let mut msg = String::with_capacity(96);
            write_win_snapshot_error_into(&mut msg, &why);
            Err(msg)
        }
    }
}

pub(super) fn keep(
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
fn host_has_v_spec_ctrl() -> bool {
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

impl StoredGuest {
    pub(super) fn processors(&self) -> usize {
        1 + self.others.len()
    }

    pub(super) fn disks(&self) -> &[Arc<FrozenCowLayer>] {
        &self.disks
    }

    pub(super) fn read_blocks(&self) -> Arc<SpinMutex<ReadBlocks>> {
        self.read.clone()
    }

    fn changed_pages(&self) -> usize {
        self.disks.iter().map(|disk| disk.page_count()).sum()
    }

    pub(super) fn agent(&self) -> Option<LocalTcpServer> {
        self.agent.clone()
    }

    pub(super) fn varstore(&self) -> &[u8] {
        &self.manifest.fw_varstore
    }

    pub(super) fn picture_gpa(&self) -> u64 {
        self.manifest.bochs_fb_gpa
    }

    pub(super) fn memory(&self, vm_id: SparseVmId) -> Result<NptTable, String> {
        let bytes = (self.manifest.source.mem_mib as usize) << 20;
        let mut table = NptTable::new_guest_ram_cow_snapshot(bytes, &self.ram)?.with_small_copies();
        let known = self.start_pages.lock().known();
        table.copy_before_start(&known, || mem::alloc_sparse_guest_frame(vm_id));
        Ok(table)
    }

    // Prepares `start_pages` CoW copies and the Bochs framebuffer on the BSP using wide parallel
    // waves with time-budgeted checkpoints (`>= 4 ms`) so desktop/audio responsiveness stays
    // bounded without paying excessive yield latency across 14+ small waves.
    pub(super) async fn memory_parallel(
        &self,
        vm_id: SparseVmId,
    ) -> Result<(NptTable, [u64; BOCHS_FB_FRAMES]), String> {
        const WAVE_BYTES: usize = 128 << 20;
        const PARALLEL_MIN_BYTES: usize = 2 << 20;
        const MAX_COPY_WORKERS: usize = 8;
        const YIELD_BUDGET_NS: u64 = 4_000_000;

        let bytes = (self.manifest.source.mem_mib as usize) << 20;
        let mut table = NptTable::new_guest_ram_cow_snapshot(bytes, &self.ram)?.with_small_copies();
        let known = self.start_pages.lock().known();
        let mut runs =
            table.prepare_copy_before_start(&known, || mem::alloc_sparse_guest_frame(vm_id));
        let mut fb_frames = [0u64; BOCHS_FB_FRAMES];
        for slot in &mut fb_frames {
            *slot = mem::alloc_sparse_guest_frame(vm_id)
                .ok_or_else(|| String::from("out of 2 MiB frames for Bochs VBE framebuffer"))?;
        }
        for (&(_, from), &to) in self.picture.iter().zip(&fb_frames) {
            runs.push(crate::npt::CopyRun {
                src: from,
                dst: to,
                len: PAGE_2M as usize,
            });
        }
        if runs.is_empty() {
            return Ok((table, fb_frames));
        }
        let mut last_yield_ns = crate::cpu::now_nanos();
        let mut start = 0usize;
        while start < runs.len() {
            let mut end = start;
            let mut wave_bytes = 0usize;
            while end < runs.len() {
                let next_bytes = wave_bytes.saturating_add(runs[end].len);
                if end > start && next_bytes > WAVE_BYTES {
                    break;
                }
                wave_bytes = next_bytes;
                end += 1;
            }
            let wave = &runs[start..end];
            let workers = crate::smp::parallel_worker_snapshot()
                .unreserved_cores
                .min(MAX_COPY_WORKERS);
            if workers >= 2 && wave.len() >= 2 && wave_bytes >= PARALLEL_MIN_BYTES {
                let cursor = AtomicUsize::new(0);
                let batch = (wave.len() / (workers * 8)).clamp(1, 16);
                crate::smp::parallel_run(workers, &|_, _| {
                    loop {
                        let first = cursor.fetch_add(batch, Ordering::Relaxed);
                        if first >= wave.len() {
                            break;
                        }
                        let stop = (first + batch).min(wave.len());
                        for &run in &wave[first..stop] {
                            unsafe { crate::npt::copy_run_nt_unfenced(run) };
                        }
                    }
                    crate::npt::nt_store_fence();
                });
            } else {
                for &run in wave {
                    unsafe { crate::npt::copy_run_nt_unfenced(run) };
                }
                crate::npt::nt_store_fence();
            }
            start = end;
            if start < runs.len()
                && crate::cpu::now_nanos().saturating_sub(last_yield_ns) >= YIELD_BUDGET_NS
            {
                cranos_runtime::checkpoint().await;
                last_yield_ns = crate::cpu::now_nanos();
            }
        }
        core::sync::atomic::fence(Ordering::SeqCst);
        Ok((table, fb_frames))
    }

    pub(super) fn learn(&self, changed: PageSet) {
        let mut pages = self.start_pages.lock();
        if !disk::has_pages() {
            pages.save_again();
        }
        pages.learn(changed);
    }

    pub(super) unsafe fn draw_picture(&self, frames: &[u64; BOCHS_FB_FRAMES]) {
        for (&(_, from), &to) in self.picture.iter().zip(frames) {
            unsafe { crate::npt::copy_page_2m_unfenced(to, from) };
        }
        crate::npt::nt_store_fence();
    }

    pub(super) fn load_devices(&self, exec: &mut UefiExecBox, now: Moment) -> Result<(), String> {
        self.try_load_devices(exec, now).map_err(damaged)
    }

    fn try_load_devices(&self, exec: &mut UefiExecBox, now: Moment) -> Result<(), &'static str> {
        let copy = &self.manifest;
        exec.pci = VirtualPciBus::decode_snapshot(&copy.pci_blob)?;
        exec.vbe = BochsVbe::decode_snapshot(&copy.vbe_blob)?;
        exec.nvme = VirtualNvme::decode_snapshot(&copy.nvme_blob)?;
        exec.xhci = VirtualXhci::decode_snapshot(&copy.xhci_blob)?;
        exec.eth_bridge = GuestEthBridge::decode_snapshot(&copy.eth_bridge_blob)?;
        exec.ioapic = VirtualIoapic::decode_snapshot(&copy.ioapic_blob)?;
        exec.hpet = VirtualHpet::decode_snapshot(&copy.hpet_blob, now.ns)?;
        exec.acpi_pm = AcpiPm::decode_snapshot(&copy.acpi_pm_blob, now.ns)?;
        exec.cmos = VirtualCmos::decode_snapshot(&copy.cmos_blob)?;
        // The guest keeps the rate of its counter, see `guest_clock`.
        exec.hyperv = HyperVState::decode_snapshot(&copy.hyperv_blob, now.ns, copy.clock.tsc_hz)?;
        exec.fw_cfg.apply_snapshot(&copy.fw_cfg_blob)?;
        let mut blob = BinReader::new(&copy.legacy_misc_blob);
        exec.legacy.load(&mut blob)?;
        exec.legacy.ps2 = Ps2Controller::decode_snapshot(&copy.ps2_blob)?;
        // `load_processor` reads this part again.
        ShadowMtrrs::new().load(&mut blob)?;
        let [ier, lcr, mcr, scr] = blob.take_array()?;
        exec.uart.restore_state(ier, lcr, mcr, scr);
        blob.finish()?;
        // The network of the container can be up or down, whatever the stored guest had.
        let link_up = exec.e1000.link_up();
        exec.e1000 = VirtualE1000::decode_snapshot(&copy.e1000_blob)?;
        if exec.e1000.link_up() != link_up {
            exec.e1000.set_link_up(link_up);
        }
        Ok(())
    }

    pub(super) unsafe fn load_processor(
        &self,
        processor: &mut Processor,
        apic: &mut Apic,
        now: Moment,
    ) -> Result<(), String> {
        let vmcb = processor.vmcb;
        let clock = &self.manifest.clock;
        let (cpu, lapic) = match processor.id {
            0 => {
                let mut blob = BinReader::new(&self.manifest.legacy_misc_blob);
                LegacyPcState::new()
                    .load(&mut blob)
                    .and_then(|()| processor.mtrrs.load(&mut blob))
                    .map_err(damaged)?;
                (&self.manifest.vcpu, &self.manifest.lapic)
            }
            id => {
                let other = &self.others[id - 1];
                processor
                    .mtrrs
                    .load(&mut BinReader::new(&other.mtrrs))
                    .map_err(damaged)?;
                processor.assist_page = other.assist_page;
                (apic.start, apic.nmi) = (other.start, other.nmi);
                (&other.registers, &other.lapic)
            }
        };
        apic.lapic.restore_state(lapic, now.tsc);
        processor.regs = GuestRegs {
            rbx: cpu.rbx,
            rcx: cpu.rcx,
            rdx: cpu.rdx,
            rsi: cpu.rsi,
            rdi: cpu.rdi,
            rbp: cpu.rbp,
            r8: cpu.r8,
            r9: cpu.r9,
            r10: cpu.r10,
            r11: cpu.r11,
            r12: cpu.r12,
            r13: cpu.r13,
            r14: cpu.r14,
            r15: cpu.r15,
        };
        processor.guest_xs.load_bytes(&cpu.xsave);
        unsafe {
            save_area(vmcb).copy_from_slice(&cpu.vmcb_save);
            if host_has_v_spec_ctrl() && rd_u64(vmcb, SAVE_SPEC_CTRL) == 0 && cpu.spec_ctrl != 0 {
                wr_u64(vmcb, SAVE_SPEC_CTRL, cpu.spec_ctrl);
            }
            // The loop takes the task priority from the control block before each entry.
            let priority = (lapic.tpr >> 4) & 0xF;
            wr_u32(
                vmcb,
                VMCB_INT_CTL,
                (rd_u32(vmcb, VMCB_INT_CTL) & !0xFF) | priority,
            );
            // One moment and one clock for all processors.
            crate::guest_clock::resume(vmcb, clock.guest_tsc, clock.tsc_hz, now.tsc);
        }
        processor.xcr0 = cpu.xcr0;
        processor.tsc_aux = cpu.tsc_aux;
        processor.spec_ctrl = cpu.spec_ctrl;
        processor.vmcb_clean = 0;
        apic.base = cpu.apic_base_msr;
        apic.irr = cpu.lapic_irr;
        if cpu.halted {
            processor.hlt.on_vmexit_hlt();
        }
        Ok(())
    }

    fn describe(&self) -> String {
        let mut out = String::with_capacity(80 + self.manifest.source.disk_rev_tag.len());
        write_stored_guest_describe_into(
            &mut out,
            self.processors(),
            self.ram.len(),
            self.manifest.source.mem_mib,
            self.changed_pages(),
            &self.manifest.source.disk_rev_tag,
        );
        out
    }

    fn hash(&self) -> [u8; 32] {
        let mut hasher = WinSnapshotSha256::new();
        for &(_, frame) in self.ram.iter().chain(&self.picture) {
            let bytes =
                unsafe { core::slice::from_raw_parts(frame as *const u8, PAGE_2M as usize) };
            hasher.update(&sha256_bytes(bytes));
        }
        for (index, page) in self.disks.iter().flat_map(|disk| disk.pages()) {
            hasher.update(&index.to_le_bytes());
            hasher.update(&sha256_bytes(page));
        }
        hasher.finalize()
    }
}

fn damaged(why: &'static str) -> String {
    let mut out = String::with_capacity(29 + why.len());
    write_prefixed_err_into(&mut out, "the stored guest is damaged: ", why);
    out
}

unsafe fn save_area<'a>(vmcb: u64) -> &'a mut [u8] {
    unsafe {
        core::slice::from_raw_parts_mut((vmcb as usize + SAVE_ES) as *mut u8, WIN_VMCB_SAVE_BYTES)
    }
}

pub fn is_there() -> bool {
    STORED.lock().is_some()
}

pub fn is_quiet() -> bool {
    STORED.lock().as_ref().is_some_and(|copy| copy.quiet)
}

pub(super) fn is_current(count: usize) -> bool {
    STORED
        .lock()
        .as_ref()
        .is_some_and(|copy| copy.quiet && copy.processors() == count)
}

pub(super) fn processors() -> Option<usize> {
    STORED.lock().as_ref().map(|copy| copy.processors())
}

pub(super) fn current() -> Option<Arc<StoredGuest>> {
    STORED.lock().clone()
}

/// The memory that [`forget_unused`] can give to another program.
pub fn unused_bytes() -> u64 {
    let saving = disk::is_saving();
    let stored = STORED.lock();
    let unused = stored
        .as_ref()
        .filter(|copy| Arc::strong_count(copy) == 1 + saving as usize);
    unused.map_or(0, |copy| copy.ram.len() as u64 * PAGE_2M)
}

/// Gives the memory of the copy to another program, but not while a container runs from it.
pub fn forget_unused() -> bool {
    let saving = disk::is_saving();
    let unused = STORED
        .lock()
        .take_if(|copy| Arc::strong_count(copy) == 1 + saving as usize);
    if let Some(copy) = unused.as_ref().filter(|_| saving) {
        *LEAVING.lock() = Arc::downgrade(copy);
        disk::cancel();
    }
    unused.is_some() || LEAVING.lock().strong_count() > 0
}

/// Like [`forget_unused`] for a copy that comes back from the disk.
pub fn forget_saved() -> bool {
    disk::is_saved() && forget_unused()
}

/// Drops the copy and deletes it from the disk. A container that runs from it keeps its memory until its end.
pub fn forget() -> bool {
    let old = STORED.lock().take();
    let on_disk = disk::delete();
    old.is_some() || on_disk
}

pub fn status_json(with_hash: bool) -> String {
    let copy = STORED.lock().clone();
    let mut out = String::with_capacity(if copy.is_some() { 384 } else { 32 });
    match copy {
        None => write_stored_guest_status_json_into(&mut out, None),
        Some(copy) => {
            let start_pages = copy.start_pages.lock().known().count();
            let ram_bytes = copy.ram.len() as u64 * PAGE_2M;
            let changed_pages = copy.changed_pages();
            let disk_bytes = changed_pages as u64 * 4096;
            let starts = copy.starts.load(Ordering::Relaxed);
            let hash = with_hash.then(|| copy.hash());
            let disk_state = disk::state();
            with_stored_guest_describe(
                copy.processors(),
                copy.ram.len(),
                copy.manifest.source.mem_mib,
                changed_pages,
                &copy.manifest.source.disk_rev_tag,
                |about| {
                    let view = StoredGuestStatusView {
                        about,
                        processors: copy.processors(),
                        ram_bytes,
                        disk_bytes,
                        quiet: copy.quiet,
                        disk: disk_state,
                        start_pages,
                        starts,
                        hash,
                    };
                    write_stored_guest_status_json_into(&mut out, Some(&view));
                },
            );
        }
    }
    out
}
