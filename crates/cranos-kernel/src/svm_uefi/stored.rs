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
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use cranos_runtime::clock_rate::Moment;
use cranos_runtime::frame_pool::SparseVmId;
use cranos_runtime::guest_tcp::LocalTcpServer;
use cranos_runtime::kernel_io_pass2_fs_hda_uefi_hotpath::{
    write_disk_no_stamp_err_into, write_stored_guest_proc_mismatch_err_into,
    write_win_snapshot_error_into,
};
use cranos_runtime::kernel_pass3_svm_uefi_hw_hotpath::with_stored_guest_describe;
use cranos_runtime::kernel_llm_loader_audio_idt_hotpath::WinSnapshotSha256;
use cranos_runtime::kernel_mmio_snap_tls_hotpath::{
    StoredGuestStatusView, disk_rev_tag_path, encode_hex_16_stack, push_own_disk_tag_into,
    write_disk_rev_tag_into, write_prefixed_err_into, write_stored_guest_describe_into,
    write_stored_guest_status_json_into,
};
use cranos_runtime::npt_plan::PAGE_2M;
use cranos_runtime::page_copies::{PageSet, StartPages};
use cranos_runtime::virtual_nvme::{FrozenCowLayer, VirtualNvme};
use cranos_runtime::win_platform::{AcpiPm, BochsVbe, HyperVState, Ps2Controller, VirtualCmos, VirtualHpet};
use cranos_runtime::win_snapshot::{
    BinReader, BinWriter, TemplateOrigin, WIN_GUEST_LAYOUT_VERSION, WIN_VMCB_SAVE_BYTES, WinChunkDesc,
    StoredProcessor, WinClockAnchor, WinSnapshotError, WinSnapshotManifest, WinSourceFingerprint, WinVcpuState,
    sha256_bytes,
};

use cranos_runtime::windows_container::partitions;

use super::*;
use crate::svm::SAVE_ES;

pub(super) mod disk;

static STORED: SpinMutex<Option<Arc<StoredGuest>>> = SpinMutex::new(None);
/// A copy without a use whose memory is not free yet, because its save ends first.
static LEAVING: SpinMutex<Weak<StoredGuest>> = SpinMutex::new(Weak::new());

pub(super) struct StoredGuest {
    manifest: WinSnapshotManifest,
    /// The processors after the first one, which lies in `manifest`.
    others: Vec<StoredProcessor>,
    ram: Vec<(usize, u64)>,
    picture: Vec<(usize, u64)>,
    disks: Vec<Arc<FrozenCowLayer>>,
    /// What the containers read from the image, since CranOS has this copy in its memory.
    read: Arc<SpinMutex<ReadBlocks>>,
    network_card: bool,
    /// The connection of the agent, for a guest with the agent of CranOS.
    agent: Option<LocalTcpServer>,
    /// Windows had ended the work after its start.
    quiet: bool,
    /// What its containers changed after their start.
    start_pages: SpinMutex<StartPages>,
    /// The hash of the record of this copy on the disk.
    record: SpinMutex<Option<[u8; 32]>>,
    /// The copy is on the disk, or its save had its turn.
    saved: AtomicBool,
    starts: AtomicU64,
}

impl Drop for StoredGuest {
    fn drop(&mut self) {
        mem::release_kept_guest_frames(&self.ram);
        mem::release_kept_guest_frames(&self.picture);
    }
}

/// The parts of a stopped guest that its loop owns.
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

/// Names everything on which the memory of a guest depends.
pub(super) fn source_of(
    firmware: &[u8],
    disk: &UefiDiskSet,
    ram_bytes: usize,
) -> Result<WinSourceFingerprint, String> {
    // A disk that CranOS makes itself can stand behind the disk image.
    let [GuestDisk { source, total_sectors, .. }, own @ ..] = disk.namespaces.as_slice() else {
        return Err(String::from("the guest has no disk"));
    };
    let (path, stamp) = match source {
        DiskSource::File { path, file } => (path.as_str(), file.stamp().map_err(String::from)),
        DiskSource::Raw { disk_idx, hw_identity } => (hw_identity.as_str(), disk_stamp(*disk_idx)),
        DiskSource::Memory { .. } => return Err(String::from("the guest has only disks of CranOS")),
    };
    let mut own_disks = if own.is_empty() {
        String::new()
    } else {
        String::with_capacity(own.len().saturating_mul(80))
    };
    for disk in own {
        let DiskSource::Memory { name, bytes } = &disk.source else {
            return Err(String::from("only a guest with one own disk can be stored"));
        };
        let sum = sha256_bytes(bytes);
        push_own_disk_tag_into(&mut own_disks, name, &sum);
    }
    let stamp = stamp.map_err(|err| {
        let mut msg = String::with_capacity(28 + path.len() + err.len());
        write_disk_no_stamp_err_into(&mut msg, path, &err);
        msg
    })?;
    let mut disk_rev_tag =
        String::with_capacity(own_disks.len() + path.len() + stamp.len() + 4);
    write_disk_rev_tag_into(&mut disk_rev_tag, &own_disks, path, &stamp);
    Ok(WinSourceFingerprint {
        firmware_sha256: sha256_bytes(firmware),
        disk_rev_tag,
        total_sectors: *total_sectors,
        mem_mib: (ram_bytes >> 20) as u32,
        guest_layout_version: WIN_GUEST_LAYOUT_VERSION,
        // Nobody can prove that a started Windows holds nothing private.
        origin: TemplateOrigin::OwnerPersonalWindows,
    })
}

/// Names the content of a whole disk with Windows. Windows changes it when it works with one of its volumes.
/// CranOS must give the disk no other writer, because the drivers of other systems do not use these pages.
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

/// Returns the copy when it fits the wanted guest, or the reason why it does not fit.
pub(super) fn find(
    firmware: &[u8],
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
    if wish.processors.is_some_and(|count| count != copy.processors()) {
        let mut msg = String::with_capacity(64);
        write_stored_guest_proc_mismatch_err_into(&mut msg, copy.processors());
        return Err(msg);
    }
    let wanted = source_of(firmware, disk, ram_bytes)?;
    match copy.manifest.source.validate_for_restore(&wanted, false) {
        Ok(()) => {
            copy.starts.fetch_add(1, Ordering::Relaxed);
            Ok(Some(copy))
        }
        Err(why) => {
            // A changed disk never becomes the old one again.
            if matches!(why, WinSnapshotError::DiskRevisionMismatch | WinSnapshotError::DiskSizeMismatch)
                && disk_rev_tag_path(&copy.manifest.source.disk_rev_tag)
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

/// Makes the copy from a guest that never runs again. Nothing is copied: the memory and the disk layer
/// change their owner. After an error the guest is unchanged and can go on.
///
/// The guest is between two instructions and has no event on its way, so no request of a
/// device is half done. The devices work inside the loop of the guest, and nobody else writes there.
pub(super) fn keep(
    guest: Stopped<'_>,
    disk: &mut UefiDiskSet,
    source: WinSourceFingerprint,
    quiet: bool,
) -> Result<(), String> {
    let Stopped { exec, first, apics, now, .. } = guest;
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
    let picture: Vec<_> = guest.picture.iter().copied().enumerate().collect();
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
        fb_chunks: (0..BOCHS_FB_FRAMES)
            .map(|index| piece(index, guest.picture_gpa + index as u64 * PAGE_2M))
            .collect(),
        cow_pages: Vec::new(),
    };
    let mut frames = Vec::with_capacity(ram.len() + picture.len());
    frames.extend_from_slice(&ram);
    frames.extend_from_slice(&picture);
    if !mem::keep_guest_frames(guest.vm_id, &frames) {
        return Err(String::from("a part of the memory belongs to somebody else"));
    }
    let others = (1..apics.count()).map(|id| {
        // SAFETY: see `Stopped::all`. The caller holds the lock of the guest.
        let (p, apic) = (unsafe { &*guest.all.at(id) }, &apics[id]);
        let mut mtrrs = BinWriter::new();
        p.mtrrs.save(&mut mtrrs);
        StoredProcessor {
            registers: unsafe { registers(p, apic) },
            lapic: apic.lapic.snapshot_state(now.tsc),
            mtrrs: mtrrs.into_vec(),
            start: apic.start,
            nmi: apic.nmi,
            assist_page: p.assist_page,
        }
    });
    let copy = Arc::new(StoredGuest {
        manifest,
        others: others.collect(),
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

/// The registers of a processor between two instructions.
unsafe fn registers(p: &Processor, apic: &Apic) -> WinVcpuState {
    let (vmcb, regs) = (p.vmcb, &p.regs);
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
        spec_ctrl: p.spec_ctrl,
        apic_base_msr: apic.base,
        lapic_irr: apic.irr,
        halted: p.hlt.is_halted(),
    }
}

impl StoredGuest {
    pub(super) fn processors(&self) -> usize {
        1 + self.others.len()
    }

    /// The changed blocks of the stored guest, for each disk. A container writes above them.
    pub(super) fn disks(&self) -> &[Arc<FrozenCowLayer>] {
        &self.disks
    }

    pub(super) fn read_blocks(&self) -> Arc<SpinMutex<ReadBlocks>> {
        self.read.clone()
    }

    fn changed_pages(&self) -> usize {
        self.disks.iter().map(|disk| disk.page_count()).sum()
    }

    /// The connection of the agent at the end of the stored guest.
    pub(super) fn agent(&self) -> Option<LocalTcpServer> {
        self.agent.clone()
    }

    pub(super) fn varstore(&self) -> &[u8] {
        &self.manifest.fw_varstore
    }

    pub(super) fn picture_gpa(&self) -> u64 {
        self.manifest.bochs_fb_gpa
    }

    /// The memory of a new container. It holds the pieces of the copy without the right to write, and own copies
    /// of the pages that the containers before it changed. Nobody stores a container again, so it can copy small
    /// groups of pages.
    pub(super) fn memory(&self, vm_id: SparseVmId) -> Result<NptTable, String> {
        let bytes = (self.manifest.source.mem_mib as usize) << 20;
        let mut table = NptTable::new_guest_ram_cow_snapshot(bytes, &self.ram)?.with_small_copies();
        let known = self.start_pages.lock().known();
        table.copy_before_start(&known, || mem::alloc_sparse_guest_frame(vm_id));
        Ok(table)
    }

    /// A container changed these pages after its start.
    pub(super) fn learn(&self, changed: PageSet) {
        let mut pages = self.start_pages.lock();
        if !disk::has_pages() {
            pages.save_again();
        }
        pages.learn(changed);
    }

    /// # Safety
    /// `frames` are memory of the caller.
    pub(super) unsafe fn draw_picture(&self, frames: &[u64; BOCHS_FB_FRAMES]) {
        for (&(_, from), &to) in self.picture.iter().zip(frames) {
            unsafe { core::ptr::copy_nonoverlapping(from as *const u8, to as *mut u8, PAGE_2M as usize) };
        }
    }

    /// Puts the devices back. Their clocks go on where they stopped.
    pub(super) fn load_devices(
        &self,
        exec: &mut UefiExecBox,
        now: Moment,
    ) -> Result<(), String> {
        self.try_load_devices(exec, now).map_err(damaged)
    }

    fn try_load_devices(
        &self,
        exec: &mut UefiExecBox,
        now: Moment,
    ) -> Result<(), &'static str> {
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

    /// Puts the processor back as it was.
    ///
    /// # Safety
    /// The control block of `processor` is the one of a guest that has not run yet. Its control fields are set.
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
                LegacyPcState::new().load(&mut blob).and_then(|()| processor.mtrrs.load(&mut blob)).map_err(damaged)?;
                (&self.manifest.vcpu, &self.manifest.lapic)
            }
            id => {
                let other = &self.others[id - 1];
                processor.mtrrs.load(&mut BinReader::new(&other.mtrrs)).map_err(damaged)?;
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
            // The loop takes the task priority from the control block before each entry.
            let priority = (lapic.tpr >> 4) & 0xF;
            wr_u32(vmcb, VMCB_INT_CTL, (rd_u32(vmcb, VMCB_INT_CTL) & !0xFF) | priority);
            // One moment and one clock for all processors.
            crate::guest_clock::resume(vmcb, clock.guest_tsc, clock.tsc_hz, now.tsc);
        }
        processor.xcr0 = cpu.xcr0;
        processor.tsc_aux = cpu.tsc_aux;
        processor.spec_ctrl = cpu.spec_ctrl;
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

    /// One number for all bytes of the copy. A test proves with it that no container writes here.
    fn hash(&self) -> [u8; 32] {
        let mut hasher = WinSnapshotSha256::new();
        for &(_, frame) in self.ram.iter().chain(&self.picture) {
            let bytes = unsafe { core::slice::from_raw_parts(frame as *const u8, PAGE_2M as usize) };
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

/// The part of a control block that holds the registers of the guest.
unsafe fn save_area<'a>(vmcb: u64) -> &'a mut [u8] {
    unsafe { core::slice::from_raw_parts_mut((vmcb as usize + SAVE_ES) as *mut u8, WIN_VMCB_SAVE_BYTES) }
}

pub fn is_there() -> bool {
    STORED.lock().is_some()
}

pub fn is_quiet() -> bool {
    STORED.lock().as_ref().is_some_and(|copy| copy.quiet)
}

/// The copy needs no better one. `count`: the processors of the next Windows.
pub(super) fn is_current(count: usize) -> bool {
    STORED.lock().as_ref().is_some_and(|copy| copy.quiet && copy.processors() == count)
}

/// The number of processors of the copy.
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
    let unused = stored.as_ref().filter(|copy| Arc::strong_count(copy) == 1 + saving as usize);
    unused.map_or(0, |copy| copy.ram.len() as u64 * PAGE_2M)
}

/// Gives the memory of the copy to another program, but not while a container runs from it.
pub fn forget_unused() -> bool {
    let saving = disk::is_saving();
    let unused = STORED.lock().take_if(|copy| Arc::strong_count(copy) == 1 + saving as usize);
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
