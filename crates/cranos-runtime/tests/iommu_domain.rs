use std::cell::RefCell;
use std::rc::Rc;

use cranos_runtime::iommu_domain::{
    ADDR_MASK_4K, BootDisplayEvidence, DMAR_TYPE_DRHD, DMAR_TYPE_RMRR, DRIVER_DMA_IOVA_BASE,
    DRIVER_MSI_SLOT_COUNT, DRIVER_PCI_DOMID, DmarDeviceScope, DmarDrhd, DmarRmrr, DmarTable,
    DriverMsiSlotTable, DriverTeardownAction, FlrResult, IommuEventLog, IommuHardware,
    IsolationSession, LegacyDrainEvidence, MAX_DRIVER_IOPT_BYTES, MAX_IOPT_BYTES, MSI_CTRL_64BIT,
    MSI_CTRL_ENABLE, MSI_CTRL_PVM, MSIX_CTRL_ENABLE, MsiAttachError, PAGE_SIZE_2M, PAGE_SIZE_4K,
    PCI_CAP_ID_MSI, PCI_CAP_ID_MSIX, PCI_CMD_BUS_MASTER, PCI_CMD_INTX_DISABLE, PCI_CMD_IO_SPACE,
    PCI_CMD_MEM_SPACE, PciDeviceTarget, PciFuncInfo, PciFunctionReservationTable, PciMmioBarInfo,
    PciMsiConfigIo, QuarantineReason, RamDisposition, ReadWindow, TeardownReset, VTD_AW_39BIT,
    VTD_AW_48BIT, VTD_PASSTHROUGH_DOMID, VtdRegSnapshot, attach_and_verify_pci_msi,
    branch_iopt_entry, build_pci_msi_program, classify_driver_drain_evidence,
    disable_and_verify_pci_msi, dmar_rmrr_conflicts_bdf, driver_teardown_action,
    is_io_page_fault_for, isolated_v1_dte, leaf_2m_pde, leaf_4k_pte, parse_dmar,
    parse_pci_msi_capability, passthrough_dte, quiesce_pci_command, select_vtd_drhd_index_for_bdf,
    validate_driver_dma_span, validate_driver_pci_target,
    validate_driver_pci_target_with_boot_display, validate_driver_zero_dma_span,
    validate_guest_span, validate_vtd_driver_dma_hpa_width, validate_vtd_unit_for_driver_isolation,
    vtd_context_passthrough, vtd_context_slpt, vtd_frcd_matches_devid, vtd_gcmd_base_from_gsts,
    vtd_root_entry, vtd_slpt_branch, vtd_slpt_leaf_4k,
};

#[derive(Clone, Debug, PartialEq, Eq)]
enum Event {
    Quiesce(u8),
    ProgramEnable(u64, usize),
    Flush(Vec<u16>),
    FlrSilenced(u8),
    PassthroughDtes(Vec<u16>),
    ClearIoPt,
    Window(Option<ReadWindow>),
    RestoreIommu,
    WriteCmd(u8, u16),
    QuarantineRam(u64, usize, QuarantineReason),
    ReleaseLock,
}

#[derive(Default)]
struct FakeState {
    enabled: bool,
    busy_locked: bool,
    quiesce_results: Vec<bool>,
    flush_results: Vec<bool>,
    flr_fail_funcs: Vec<u8>,
    flr_tp_fail_funcs: Vec<u8>,
    event_log: IommuEventLog,
    cmds: [u16; 8],
    quarantined_spans: Vec<(u64, usize, QuarantineReason)>,
    events: Vec<Event>,
}

struct FakeHw {
    state: Rc<RefCell<FakeState>>,
}

impl FakeHw {
    fn acquire(state: Rc<RefCell<FakeState>>) -> Result<Self, String> {
        let mut st = state.borrow_mut();
        if st.busy_locked {
            return Err(String::from("AMD-Vi isolation domain locked/quarantined"));
        }
        st.busy_locked = true;
        drop(st);
        Ok(Self { state })
    }
}

impl IommuHardware for FakeHw {
    fn is_enabled(&self) -> bool {
        self.state.borrow().enabled
    }

    fn read_pci_command(&mut self, func: PciFuncInfo) -> u16 {
        self.state.borrow().cmds[func.func as usize]
    }

    fn write_pci_command(&mut self, func: PciFuncInfo, cmd: u16) {
        let mut st = self.state.borrow_mut();
        st.cmds[func.func as usize] = cmd;
        st.events.push(Event::WriteCmd(func.func, cmd));
    }

    fn quiesce_dma(&mut self, func: PciFuncInfo) -> bool {
        let mut st = self.state.borrow_mut();
        let cur = st.cmds[func.func as usize];
        st.cmds[func.func as usize] = quiesce_pci_command(cur);
        st.events.push(Event::Quiesce(func.func));
        if st.quiesce_results.is_empty() {
            true
        } else {
            st.quiesce_results.remove(0)
        }
    }

    fn flr_func_silenced(&mut self, func: PciFuncInfo) -> Result<FlrResult, String> {
        let mut st = self.state.borrow_mut();
        st.cmds[func.func as usize] = PCI_CMD_INTX_DISABLE;
        st.events.push(Event::FlrSilenced(func.func));
        if st.flr_fail_funcs.contains(&func.func) {
            return Err(format!("FLR failed on func {}", func.func));
        }
        let tp_ok = !st.flr_tp_fail_funcs.contains(&func.func);
        Ok(FlrResult {
            vendor: func.vendor,
            device: func.device,
            elapsed_ms: 110,
            trans_pending_cleared: tp_ok,
        })
    }

    fn program_and_enable(
        &mut self,
        _funcs: &[PciFuncInfo],
        guest_hpa: u64,
        guest_bytes: usize,
    ) -> Result<(), String> {
        let mut st = self.state.borrow_mut();
        st.enabled = true;
        st.events.push(Event::ProgramEnable(guest_hpa, guest_bytes));
        Ok(())
    }

    fn flush_devids_sync(&mut self, devids: &[u16]) -> bool {
        let mut st = self.state.borrow_mut();
        st.events.push(Event::Flush(devids.to_vec()));
        if st.flush_results.is_empty() {
            true
        } else {
            st.flush_results.remove(0)
        }
    }

    fn write_passthrough_dtes(&mut self, devids: &[u16]) {
        self.state
            .borrow_mut()
            .events
            .push(Event::PassthroughDtes(devids.to_vec()));
    }

    fn read_event_log(&self) -> IommuEventLog {
        self.state.borrow().event_log
    }

    fn write_read_window(&mut self, window: Option<ReadWindow>) -> Result<(), String> {
        self.state.borrow_mut().events.push(Event::Window(window));
        Ok(())
    }

    fn clear_io_page_tables(&mut self) {
        self.state.borrow_mut().events.push(Event::ClearIoPt);
    }

    fn restore_iommu_registers(&mut self) {
        let mut st = self.state.borrow_mut();
        st.enabled = false;
        st.events.push(Event::RestoreIommu);
    }

    fn quarantine_ram(&mut self, guest_hpa: u64, guest_bytes: usize, reason: QuarantineReason) {
        let mut st = self.state.borrow_mut();
        st.quarantined_spans.push((guest_hpa, guest_bytes, reason));
        st.events
            .push(Event::QuarantineRam(guest_hpa, guest_bytes, reason));
    }

    fn release_busy_lock(&mut self) {
        let mut st = self.state.borrow_mut();
        st.busy_locked = false;
        st.events.push(Event::ReleaseLock);
    }
}

fn rtx2070_slot_funcs() -> Vec<PciFuncInfo> {
    vec![
        PciFuncInfo {
            bus: 7,
            dev: 0,
            func: 0,
            vendor: 0x10de,
            device: 0x1f14,
            flr_supported: true,
        },
        PciFuncInfo {
            bus: 7,
            dev: 0,
            func: 1,
            vendor: 0x10de,
            device: 0x10f9,
            flr_supported: true,
        },
        PciFuncInfo {
            bus: 7,
            dev: 0,
            func: 2,
            vendor: 0x10de,
            device: 0x1ada,
            flr_supported: true,
        },
        PciFuncInfo {
            bus: 7,
            dev: 0,
            func: 3,
            vendor: 0x10de,
            device: 0x1adb,
            flr_supported: false,
        },
    ]
}

fn host_cmd() -> u16 {
    PCI_CMD_IO_SPACE | PCI_CMD_MEM_SPACE | PCI_CMD_BUS_MASTER
}

#[test]
fn attach_fails_closed_when_completion_wait_times_out() {
    let state = Rc::new(RefCell::new(FakeState {
        flush_results: vec![false, true], // attach times out; rollback flush succeeds
        cmds: [host_cmd(); 8],
        ..Default::default()
    }));

    let err = IsolationSession::attach(
        FakeHw::acquire(state.clone()).unwrap(),
        rtx2070_slot_funcs(),
        0x1_0000_0000,
        256 << 20,
    )
    .err()
    .expect("timed out COMPLETION_WAIT must fail closed");
    assert!(err.contains("COMPLETION_WAIT"));

    let st = state.borrow();
    assert!(!st.enabled, "AMD-Vi must be disabled after clean rollback");
    assert!(!st.busy_locked);
    assert!(st.quarantined_spans.is_empty());
    assert!(st.events.contains(&Event::ClearIoPt));
    assert!(st.events.contains(&Event::RestoreIommu));
    assert_eq!(st.events.last(), Some(&Event::ReleaseLock));
    for &cmd in &st.cmds[..4] {
        assert_eq!(cmd, host_cmd());
    }
}

#[test]
fn attach_quarantines_domain_and_ram_if_rollback_flush_also_fails() {
    let state = Rc::new(RefCell::new(FakeState {
        flush_results: vec![false, false],
        cmds: [host_cmd(); 8],
        ..Default::default()
    }));

    let err = IsolationSession::attach(
        FakeHw::acquire(state.clone()).unwrap(),
        rtx2070_slot_funcs(),
        0x1_0000_0000,
        256 << 20,
    )
    .err()
    .expect("failed rollback must quarantine");
    assert!(err.contains("quarantined"));

    let st = state.borrow();
    assert!(
        st.enabled,
        "AMD-Vi must remain enabled when rollback flush fails"
    );
    assert!(
        st.busy_locked,
        "domain lock must remain poisoned until reboot"
    );
    assert!(!st.events.contains(&Event::ClearIoPt));
    assert!(!st.events.contains(&Event::RestoreIommu));
    assert!(!st.events.contains(&Event::ReleaseLock));
    assert_eq!(
        st.quarantined_spans,
        vec![(
            0x1_0000_0000,
            256 << 20,
            QuarantineReason::AttachRollbackFailed
        )]
    );
    for &cmd in &st.cmds[..4] {
        assert_eq!(cmd, PCI_CMD_INTX_DISABLE);
    }
    drop(st);
    assert!(
        FakeHw::acquire(state).is_err(),
        "poisoned domain must reject reuse"
    );
}

#[test]
fn attach_aborts_before_iommu_touch_if_quiesce_fails() {
    let state = Rc::new(RefCell::new(FakeState {
        quiesce_results: vec![true, false], // function 1 fails to drain pending transactions
        cmds: [host_cmd(); 8],
        ..Default::default()
    }));

    let err = IsolationSession::attach(
        FakeHw::acquire(state.clone()).unwrap(),
        rtx2070_slot_funcs(),
        0x1_0000_0000,
        256 << 20,
    )
    .err()
    .expect("unquiesced DMA must abort attach");
    assert!(err.contains("07:00.1"));

    let st = state.borrow();
    assert!(!st.enabled);
    assert!(!st.busy_locked);
    assert!(st.quarantined_spans.is_empty());
    assert!(
        !st.events
            .iter()
            .any(|e| matches!(e, Event::ProgramEnable(_, _)))
    );
    assert_eq!(st.events.last(), Some(&Event::ReleaseLock));
    // Function 0 quiesced cleanly and was restored; wedged function 1 stays silenced.
    assert_eq!(st.cmds[0], host_cmd());
    assert_eq!(st.cmds[1] & PCI_CMD_BUS_MASTER, 0);
}

#[test]
fn teardown_and_drop_quiesce_and_flr_all_funcs_before_passthrough_and_clear_iopt() {
    let state = Rc::new(RefCell::new(FakeState {
        cmds: [host_cmd(); 8],
        ..Default::default()
    }));

    {
        let _guard = IsolationSession::attach(
            FakeHw::acquire(state.clone()).unwrap(),
            rtx2070_slot_funcs(),
            0x2_0000_0000,
            512 << 20,
        )
        .expect("healthy attach succeeds");
    }

    let st = state.borrow();
    assert!(!st.enabled);
    assert!(!st.busy_locked);
    assert!(st.quarantined_spans.is_empty());
    let expected_devids = vec![0x0700, 0x0701, 0x0702, 0x0703];
    let teardown_start = st
        .events
        .iter()
        .position(|e| matches!(e, Event::Flush(_)))
        .unwrap()
        + 1;
    assert_eq!(
        &st.events[teardown_start..],
        &[
            Event::Quiesce(0),
            Event::Quiesce(1),
            Event::Quiesce(2),
            Event::Quiesce(3),
            Event::FlrSilenced(0),
            Event::FlrSilenced(1),
            Event::FlrSilenced(2),
            Event::PassthroughDtes(expected_devids.clone()),
            Event::Flush(expected_devids),
            Event::ClearIoPt,
            Event::RestoreIommu,
            Event::WriteCmd(0, host_cmd()),
            Event::WriteCmd(1, host_cmd()),
            Event::WriteCmd(2, host_cmd()),
            Event::WriteCmd(3, host_cmd()),
            Event::ReleaseLock,
        ]
    );
}

#[test]
fn drop_after_failed_dma_drain_quarantines_ram_and_blocks_passthrough_or_reuse() {
    // 4 attach quiesces succeed, then teardown quiesce on func 2 fails to drain DMA.
    let state = Rc::new(RefCell::new(FakeState {
        quiesce_results: vec![true, true, true, true, true, true, false, true],
        cmds: [host_cmd(); 8],
        ..Default::default()
    }));

    {
        let _guard = IsolationSession::attach(
            FakeHw::acquire(state.clone()).unwrap(),
            rtx2070_slot_funcs(),
            0x2_0000_0000,
            512 << 20,
        )
        .expect("attach succeeds");
        // Drop triggers teardown without caller inspecting the summary.
    }

    let st = state.borrow();
    assert!(
        st.enabled,
        "AMD-Vi must stay enabled after failed DMA drain"
    );
    assert!(
        st.busy_locked,
        "domain lock must remain held to block reuse"
    );
    assert!(
        !st.events
            .iter()
            .any(|e| matches!(e, Event::PassthroughDtes(_))),
        "failed DMA drain must never restore passthrough DTEs"
    );
    assert!(!st.events.contains(&Event::ClearIoPt));
    assert!(!st.events.contains(&Event::RestoreIommu));
    assert!(!st.events.contains(&Event::ReleaseLock));
    assert_eq!(
        st.quarantined_spans,
        vec![(
            0x2_0000_0000,
            512 << 20,
            QuarantineReason::TeardownQuiesceFailed
        )]
    );
    for &cmd in &st.cmds[..4] {
        assert_eq!(cmd, PCI_CMD_INTX_DISABLE);
    }
    drop(st);
    assert!(
        FakeHw::acquire(state).is_err(),
        "quarantined domain must prevent reuse"
    );
}

#[test]
fn failed_flr_quarantines_ram_and_never_restores_passthrough_dtes() {
    let state = Rc::new(RefCell::new(FakeState {
        cmds: [host_cmd(); 8],
        flr_fail_funcs: vec![2],
        ..Default::default()
    }));

    let guard = IsolationSession::attach(
        FakeHw::acquire(state.clone()).unwrap(),
        rtx2070_slot_funcs(),
        0x2_0000_0000,
        256 << 20,
    )
    .expect("attach succeeds");

    let outcome = guard.release_with_reset(TeardownReset::FlrSupportedFuncs);
    let summary = outcome.summary;
    assert!(summary.attach_wait_ok);
    assert!(!summary.detach_wait_ok);
    assert!(summary.quiesce_ok);
    assert_eq!(summary.flr_attempted, 3);
    assert!(!summary.flr_ok);
    assert!(!summary.cmd_restored);
    assert_eq!(summary.ram_disposition, RamDisposition::Quarantine);
    assert_eq!(
        summary.quarantine_reason,
        Some(QuarantineReason::TeardownFlrFailed)
    );
    assert_eq!(outcome.flr_outcomes.len(), 3);
    assert_eq!(outcome.flr_outcomes[2].func.func, 2);
    assert!(outcome.flr_outcomes[2].result.is_err());

    let st = state.borrow();
    assert!(st.enabled);
    assert!(st.busy_locked);
    assert!(
        !st.events
            .iter()
            .any(|e| matches!(e, Event::PassthroughDtes(_)))
    );
    assert!(!st.events.contains(&Event::ClearIoPt));
    assert!(!st.events.contains(&Event::RestoreIommu));
    assert!(!st.events.contains(&Event::ReleaseLock));
    assert_eq!(
        st.quarantined_spans,
        vec![(
            0x2_0000_0000,
            256 << 20,
            QuarantineReason::TeardownFlrFailed
        )]
    );
    for &cmd in &st.cmds[..4] {
        assert_eq!(cmd, PCI_CMD_INTX_DISABLE);
    }
}

#[test]
fn failed_detach_completion_wait_quarantines_ram_without_clearing_iopt_or_unlocking() {
    let state = Rc::new(RefCell::new(FakeState {
        flush_results: vec![true, false], // attach wait ok; detach wait times out
        cmds: [host_cmd(); 8],
        ..Default::default()
    }));

    let guard = IsolationSession::attach(
        FakeHw::acquire(state.clone()).unwrap(),
        rtx2070_slot_funcs(),
        0x3_0000_0000,
        128 << 20,
    )
    .expect("attach succeeds");

    let outcome = guard.release_with_reset(TeardownReset::QuiesceOnly);
    assert!(!outcome.summary.detach_wait_ok);
    assert!(!outcome.summary.cmd_restored);
    assert_eq!(outcome.summary.ram_disposition, RamDisposition::Quarantine);
    assert_eq!(
        outcome.summary.quarantine_reason,
        Some(QuarantineReason::DetachWaitTimedOut)
    );

    let st = state.borrow();
    assert!(
        st.enabled,
        "AMD-Vi must stay enabled if detach COMPLETION_WAIT times out"
    );
    assert!(
        st.busy_locked,
        "lock must stay held if detach COMPLETION_WAIT times out"
    );
    assert!(!st.events.contains(&Event::ClearIoPt));
    assert!(!st.events.contains(&Event::RestoreIommu));
    assert!(!st.events.contains(&Event::ReleaseLock));
    assert_eq!(
        st.quarantined_spans,
        vec![(
            0x3_0000_0000,
            128 << 20,
            QuarantineReason::DetachWaitTimedOut
        )]
    );
}

#[test]
fn teardown_quiesce_only_skips_flr_and_restores_cmd_when_clean() {
    let state = Rc::new(RefCell::new(FakeState {
        cmds: [host_cmd(); 8],
        ..Default::default()
    }));

    let guard = IsolationSession::attach(
        FakeHw::acquire(state.clone()).unwrap(),
        rtx2070_slot_funcs(),
        0x2_0000_0000,
        256 << 20,
    )
    .expect("attach succeeds");

    let outcome = guard.release_with_reset(TeardownReset::QuiesceOnly);
    let summary = outcome.summary;
    assert!(summary.quiesce_ok);
    assert_eq!(summary.flr_attempted, 0);
    assert!(summary.flr_ok);
    assert!(summary.cmd_restored);
    assert_eq!(summary.ram_disposition, RamDisposition::Reusable);
    assert_eq!(summary.quarantine_reason, None);
    assert!(outcome.flr_outcomes.is_empty());
    assert!(
        !state
            .borrow()
            .events
            .iter()
            .any(|e| matches!(e, Event::FlrSilenced(_)))
    );
}

#[test]
fn span_validation_and_descriptor_encodings_support_up_to_16gib() {
    assert_eq!(validate_guest_span(0x1_0000_0000, PAGE_SIZE_2M).unwrap(), 1);
    assert_eq!(
        validate_guest_span(0x1_0000_0000, MAX_IOPT_BYTES).unwrap(),
        8192
    );
    assert!(validate_guest_span(0x1_0000_1000, PAGE_SIZE_2M).is_err());
    assert!(validate_guest_span(0x1_0000_0000, PAGE_SIZE_2M / 2).is_err());
    assert!(validate_guest_span(0x1_0000_0000, MAX_IOPT_BYTES + PAGE_SIZE_2M).is_err());
    assert!(validate_guest_span(u64::MAX - 0x1F_FFFF, PAGE_SIZE_2M).is_err());

    let pt = passthrough_dte();
    let iso = isolated_v1_dte(0xDEAD_0000, 1);
    assert_eq!(pt[1] & 0xFFFF, 0x00FF);
    assert_eq!(iso[1] & 0xFFFF, 1);
    assert_eq!((iso[0] >> 9) & 0x7, 4);
    let pde = leaf_2m_pde(0x1_2340_0000);
    assert_eq!(pde & 0x000F_FFFF_FFE0_0000, 0x1_2340_0000);
    assert_eq!((pde >> 9) & 0x7, 0);
    assert_eq!(pde & 0x001F_F000, 0);
    assert_ne!(pde & (1 << 60), 0); // FC (Force Coherent)
    assert_ne!(pde & (1 << 61), 0); // IR
    assert_ne!(pde & (1 << 62), 0); // IW
}

#[test]
fn a_read_window_has_no_writable_entry_and_only_whole_pages() {
    const PAGE: u64 = PAGE_SIZE_2M as u64;
    let window = ReadWindow::new(0x1_2340_0000, (40 << 30) + PAGE).expect("40 GiB and one page");
    let entries: Vec<_> = window.entries().collect();
    assert_eq!(entries.len(), 40 * 512 + 1);
    assert_eq!((entries[511].0, entries[511].1), (0, 511));
    assert_eq!((entries[512].0, entries[512].1), (1, 0));
    assert_eq!((entries[40 * 512].0, entries[40 * 512].1), (40, 0));
    for (i, (_, _, entry)) in entries.into_iter().enumerate() {
        let writable = leaf_2m_pde(0x1_2340_0000 + i as u64 * PAGE);
        assert_eq!(
            entry,
            writable & !(1 << 62),
            "entry {i} is a leaf without the right to write"
        );
    }

    assert!(ReadWindow::new(PAGE, 64 << 30).is_some());
    for (hpa, bytes) in [
        (PAGE, 0),
        (PAGE, PAGE / 2),
        (PAGE / 2, PAGE),
        (PAGE, PAGE + 4096),
        (PAGE, (64 << 30) + PAGE),
        (1 << 52, PAGE),
        (u64::MAX - PAGE + 1, PAGE),
    ] {
        assert_eq!(ReadWindow::new(hpa, bytes), None, "{hpa:#x} + {bytes:#x}");
    }
}

#[test]
fn a_read_window_ends_only_after_the_answer_of_the_iommu() {
    let state = Rc::new(RefCell::new(FakeState {
        cmds: [host_cmd(); 8],
        ..Default::default()
    }));
    let mut session = IsolationSession::attach(
        FakeHw::acquire(state.clone()).unwrap(),
        rtx2070_slot_funcs(),
        0x1_0000_0000,
        256 << 20,
    )
    .unwrap();
    let devids: Vec<u16> = rtx2070_slot_funcs().iter().map(|f| f.devid()).collect();
    let window = ReadWindow::new(0x4_0000_0000, 20 << 30).unwrap();
    let events = || std::mem::take(&mut state.borrow_mut().events);
    let answers = |results: &[bool]| state.borrow_mut().flush_results = results.to_vec();

    events();
    assert!(session.close_read_window(), "nothing to close");
    assert_eq!(events(), []);
    session.open_read_window(window).unwrap();
    assert_eq!(
        events(),
        [Event::Window(Some(window)), Event::Flush(devids.clone())]
    );
    assert!(
        session.open_read_window(window).is_err(),
        "one window at a time"
    );
    assert_eq!(events(), []);

    // The card may still know the old entries, so the memory is not free.
    answers(&[false]);
    assert!(!session.close_read_window());
    assert!(session.open_read_window(window).is_err());
    assert!(session.close_read_window());
    let close = [Event::Window(None), Event::Flush(devids.clone())];
    assert_eq!(events(), [close.clone(), close.clone()].concat());

    // The open fails, but its own end gets an answer. So the memory is free and the next open works.
    answers(&[false, true]);
    assert!(session.open_read_window(window).is_err());
    events();
    assert!(session.close_read_window());
    assert_eq!(events(), []);
    // No answer at all: the memory stays with the card.
    answers(&[false, false, false]);
    assert!(session.open_read_window(window).is_err());
    assert!(!session.close_read_window());
    answers(&[]);
    assert!(session.close_read_window());
    session.open_read_window(window).unwrap();
    events();

    // The card does not stop. The IOMMU stays on, but the way to the window goes.
    state.borrow_mut().quiesce_results = vec![false];
    let outcome = session.release_with_reset(TeardownReset::QuiesceOnly);
    assert_eq!(outcome.summary.ram_disposition, RamDisposition::Quarantine);
    let events = events();
    assert!(events.contains(&Event::Window(None)));
    assert!(!events.contains(&Event::ClearIoPt));
}

#[test]
fn primary_flr_passthrough_excludes_non_flr_siblings_and_fails_closed_without_flr() {
    use cranos_runtime::iommu_domain::primary_flr_passthrough_funcs;

    let slot = rtx2070_slot_funcs();
    let passed = primary_flr_passthrough_funcs(&slot).expect("primary RTX 2070 func 0 has FLR");
    assert_eq!(passed.len(), 1);
    assert_eq!(passed[0].devid(), 0x0700);
    assert!(passed[0].flr_supported);

    assert!(primary_flr_passthrough_funcs(&slot[1..]).is_err());

    let mut no_flr_slot = slot;
    no_flr_slot[0].flr_supported = false;
    let err = primary_flr_passthrough_funcs(&no_flr_slot)
        .expect_err("non-FLR primary function must be rejected");
    assert!(err.contains("FLReset+"));
}

fn finalize_acpi_checksum(tbl: &mut [u8]) {
    let len = tbl.len() as u32;
    tbl[4..8].copy_from_slice(&len.to_le_bytes());
    tbl[9] = 0;
    let sum = tbl.iter().fold(0u8, |acc, &b| acc.wrapping_add(b));
    tbl[9] = 0u8.wrapping_sub(sum);
}

#[test]
fn parse_dmar_decodes_drhd_rmrr_scopes_and_rejects_malformed_tables() {
    let mut tbl = vec![0u8; 48];
    tbl[0..4].copy_from_slice(b"DMAR");
    tbl[36] = 38; // HAW = 39-bit
    tbl[37] = 0x03; // INTR_REMAP | X2APIC_OPT_OUT

    // DRHD entry (include_pci_all = true, reg_base = 0xfed9_0000, 1 IOAPIC device scope)
    let mut drhd = vec![0u8; 16 + 8];
    drhd[0..2].copy_from_slice(&DMAR_TYPE_DRHD.to_le_bytes());
    let drhd_len = drhd.len() as u16;
    drhd[2..4].copy_from_slice(&drhd_len.to_le_bytes());
    drhd[4] = 0x01; // INCLUDE_PCI_ALL
    drhd[5] = 0x00; // 4 KiB
    drhd[6..8].copy_from_slice(&0u16.to_le_bytes());
    drhd[8..16].copy_from_slice(&0xFED9_0000u64.to_le_bytes());
    // Device scope: type=3 (IOAPIC), len=8, enum_id=0, start_bus=0, path=[(31, 0)]
    drhd[16] = 3;
    drhd[17] = 8;
    drhd[20] = 0;
    drhd[21] = 0;
    drhd[22] = 31;
    drhd[23] = 0;
    tbl.extend_from_slice(&drhd);

    // RMRR entry with PCI endpoint scope [(0x14, 0)]
    let mut rmrr = vec![0u8; 24 + 8];
    rmrr[0..2].copy_from_slice(&DMAR_TYPE_RMRR.to_le_bytes());
    let rmrr_len = rmrr.len() as u16;
    rmrr[2..4].copy_from_slice(&rmrr_len.to_le_bytes());
    rmrr[6..8].copy_from_slice(&0u16.to_le_bytes());
    rmrr[8..16].copy_from_slice(&0x7F00_0000u64.to_le_bytes());
    rmrr[16..24].copy_from_slice(&0x7F0F_FFFFu64.to_le_bytes());
    rmrr[24] = 1;
    rmrr[25] = 8;
    rmrr[29] = 0;
    rmrr[30] = 0x14;
    rmrr[31] = 0;
    tbl.extend_from_slice(&rmrr);
    finalize_acpi_checksum(&mut tbl);

    let dmar = parse_dmar(&tbl).expect("valid DMAR parses");
    assert_eq!(dmar.len, tbl.len());
    assert_eq!(dmar.host_addr_width, 39);
    assert!(dmar.intr_remap && dmar.x2apic_opt_out);
    assert_eq!(dmar.drhds.len(), 1);
    assert!(dmar.drhds[0].include_pci_all);
    assert_eq!(dmar.drhds[0].size_bytes, 4096);
    assert_eq!(dmar.drhds[0].register_base, 0xFED9_0000);
    assert_eq!(dmar.drhds[0].scopes[0].path, vec![(31, 0)]);
    assert_eq!(dmar.rmrrs.len(), 1);
    assert_eq!(dmar.rmrrs[0].base_addr, 0x7F00_0000);
    assert_eq!(dmar.rmrrs[0].limit_addr, 0x7F0F_FFFF);
    assert_eq!(dmar.rmrrs[0].scopes[0].path, vec![(0x14, 0)]);

    // VT-d MMIO register snapshot decoding
    let regs = VtdRegSnapshot {
        ver: 0x10,
        cap: 0x2 | (0x04 << 8) | (47 << 16), // ND=2 -> 256 domains, SAGAW=48-bit, MGAW=48-bit
        ecap: (1 << 1) | (1 << 3),           // QI | IR
        gsts: 1 << 31,                       // TES
    };
    assert_eq!((regs.ver_major(), regs.ver_minor()), (1, 0));
    assert_eq!(regs.ndoms(), 256);
    assert_eq!(regs.sagaw(), 0x04);
    assert_eq!(regs.mgaw(), 48);
    assert!(regs.qi_supported() && regs.ir_supported() && regs.translation_enabled());

    // Bad checksum rejected
    let mut bad_ck = tbl.clone();
    bad_ck[9] ^= 1;
    assert!(parse_dmar(&bad_ck).is_err());

    // Bad signature rejected
    let mut bad_sig = tbl.clone();
    bad_sig[0..4].copy_from_slice(b"IVRS");
    finalize_acpi_checksum(&mut bad_sig);
    assert!(parse_dmar(&bad_sig).is_err());

    // Unaligned DRHD MMIO base rejected
    let mut bad_base = tbl.clone();
    bad_base[48 + 8..48 + 16].copy_from_slice(&0xFED9_0004u64.to_le_bytes());
    finalize_acpi_checksum(&mut bad_base);
    assert!(parse_dmar(&bad_base).is_err());

    // Inverted RMRR range rejected
    let mut bad_rmrr = tbl.clone();
    let r_off = 48 + drhd.len();
    bad_rmrr[r_off + 8..r_off + 16].copy_from_slice(&0x8000_0000u64.to_le_bytes());
    bad_rmrr[r_off + 16..r_off + 24].copy_from_slice(&0x7000_0000u64.to_le_bytes());
    finalize_acpi_checksum(&mut bad_rmrr);
    assert!(parse_dmar(&bad_rmrr).is_err());

    // Empty DMAR (no DRHD units) rejected
    let mut no_drhd = vec![0u8; 48];
    no_drhd[0..4].copy_from_slice(b"DMAR");
    no_drhd[36] = 38;
    finalize_acpi_checksum(&mut no_drhd);
    assert!(parse_dmar(&no_drhd).is_err());
}

#[test]
fn driver_4k_domain_descriptors_target_filter_and_fault_silencing() {
    assert_eq!(
        validate_driver_dma_span(0x2000_0000, PAGE_SIZE_4K).unwrap(),
        1
    );
    assert_eq!(
        validate_driver_dma_span(0x2000_0000, MAX_DRIVER_IOPT_BYTES).unwrap(),
        MAX_DRIVER_IOPT_BYTES / PAGE_SIZE_4K
    );
    assert_eq!(validate_driver_dma_span(ADDR_MASK_4K, PAGE_SIZE_4K), Ok(1));
    assert_eq!(leaf_4k_pte(ADDR_MASK_4K) & ADDR_MASK_4K, ADDR_MASK_4K);
    assert!(validate_driver_dma_span(ADDR_MASK_4K + PAGE_SIZE_4K as u64, PAGE_SIZE_4K).is_err());
    assert!(validate_driver_dma_span(ADDR_MASK_4K, 2 * PAGE_SIZE_4K).is_err());
    assert!(validate_driver_dma_span(0x2000_0100, PAGE_SIZE_4K).is_err());
    assert!(validate_driver_dma_span(0x2000_0000, 0).is_err());
    assert!(validate_driver_dma_span(0x2000_0000, 2048).is_err());
    assert!(validate_driver_dma_span(0x2000_0000, MAX_DRIVER_IOPT_BYTES + PAGE_SIZE_4K).is_err());
    assert!(validate_driver_dma_span(u64::MAX - 0xFFF, PAGE_SIZE_4K).is_err());
    assert_ne!(DRIVER_DMA_IOVA_BASE, 0);

    // IO_PAGE_FAULT matcher requires exact event code 0x02 AND matching requester DeviceID.
    assert!(is_io_page_fault_for([0x0020, 0x200a_0000, 0, 0], 0x0020));
    assert!(!is_io_page_fault_for([0x0020, 0x100a_0000, 0, 0], 0x0020));
    assert!(!is_io_page_fault_for([0x0028, 0x200a_0000, 0, 0], 0x0020));

    let br = branch_iopt_entry(0x0012_3000, 1);
    assert_eq!(br & 0x000F_FFFF_FFFF_F000, 0x0012_3000);
    assert_eq!((br >> 9) & 0x7, 1);
    let pte = leaf_4k_pte(0x0045_6000);
    assert_eq!(pte & 0x000F_FFFF_FFFF_F000, 0x0045_6000);
    assert_eq!((pte >> 9) & 0x7, 0);
    assert_ne!(pte & (1 << 60), 0); // FC
    assert_ne!(pte & (1 << 61), 0); // IR
    assert_ne!(pte & (1 << 62), 0); // IW

    // QEMU edu (class 0x00/0xFF misc) is accepted when unclaimed; boot-critical/host classes rejected.
    let edu = PciDeviceTarget {
        bus: 0,
        dev: 4,
        func: 0,
        vendor: 0x1234,
        device: 0x11E8,
        class_code: 0x00,
        subclass: 0xFF,
        prog_if: 0,
        flr_supported: false,
    };
    assert!(validate_driver_pci_target(edu, &[(0, 2, 0)]).is_ok());
    assert!(validate_driver_pci_target(edu, &[(0, 4, 0)]).is_err());
    for (cls, sub) in [
        (0x01, 0x01), // legacy IDE
        (0x03, 0x00), // VGA/GPU
        (0x06, 0x04), // PCI bridge
        (0x08, 0x06), // IOMMU
        (0x0C, 0x03), // xHCI
        (0x0C, 0x05), // SMBus
    ] {
        let mut forbidden = edu;
        forbidden.class_code = cls;
        forbidden.subclass = sub;
        assert!(validate_driver_pci_target(forbidden, &[]).is_err());
    }
    // Unclaimed secondary PCIe storage (e.g., VirtIO-blk 1af4:1042) is permitted, while
    // kernel-claimed NVMe/AHCI controllers are rejected by BDF ownership.
    let mut vblk = edu;
    vblk.vendor = 0x1AF4;
    vblk.device = 0x1042;
    vblk.class_code = 0x01;
    vblk.subclass = 0x00;
    assert!(validate_driver_pci_target(vblk, &[(0, 2, 0), (0, 31, 2)]).is_ok());

    // Default `validate_driver_pci_target` refuses ALL displays (including virtio-gpu, VGA, and
    // unknown non-VGA physical adapters) until affirmative boot-display separation is proven.
    let mut vgpu = edu;
    vgpu.bus = 1;
    vgpu.dev = 0;
    vgpu.func = 0;
    vgpu.vendor = 0x1AF4;
    vgpu.device = 0x1050;
    vgpu.class_code = 0x03;
    vgpu.subclass = 0x80;
    assert!(validate_driver_pci_target(vgpu, &[]).is_err());

    let qemu_boot = BootDisplayEvidence {
        gop_fb_phys: 0x8000_0000,
        gop_fb_bytes: 1920 * 1080 * 4,
        gop_in_ram: false,
    };
    let qemu_bars = [
        PciMmioBarInfo {
            bus: 0,
            dev: 1,
            func: 0,
            is_display: true,
            mem_enabled: true,
            is_64: false,
            bar_base: 0x8000_0000,
            bar_size: None,
        },
        PciMmioBarInfo {
            bus: 1,
            dev: 0,
            func: 0,
            is_display: true,
            mem_enabled: true,
            is_64: false,
            bar_base: 0x8100_0000,
            bar_size: None,
        },
    ];
    // Secondary virtio-gpu (1af4:1050) allowed when distinct active boot display matches exact
    // GOP BAR base.
    assert!(validate_driver_pci_target_with_boot_display(vgpu, &[], qemu_boot, &qemu_bars).is_ok());
    // Kernel-claimed virtio-gpu BDF is still rejected.
    assert!(
        validate_driver_pci_target_with_boot_display(vgpu, &[(1, 0, 0)], qemu_boot, &qemu_bars)
            .is_err()
    );
    // Unsized lower display BAR at 0x8000_0000 CANNOT prove ownership of an offset GOP at
    // 0x9f00_0000 (e.g. if the BAR only spans 16 MiB and target sits at 0xa000_0000).
    let offset_boot = BootDisplayEvidence {
        gop_fb_phys: 0x9F00_0000,
        gop_fb_bytes: 8 << 20,
        gop_in_ram: false,
    };
    let unsized_gap_bars = [
        PciMmioBarInfo {
            bus: 0,
            dev: 1,
            func: 0,
            is_display: true,
            mem_enabled: true,
            is_64: false,
            bar_base: 0x8000_0000,
            bar_size: None,
        },
        PciMmioBarInfo {
            bus: 1,
            dev: 0,
            func: 0,
            is_display: true,
            mem_enabled: true,
            is_64: false,
            bar_base: 0xA000_0000,
            bar_size: None,
        },
    ];
    assert!(
        validate_driver_pci_target_with_boot_display(vgpu, &[], offset_boot, &unsized_gap_bars)
            .is_err()
    );
    // Same offset with verified 16 MiB BAR size is rejected, while verified 1 GiB aperture
    // covering BAR + 512 MiB succeeds.
    let small_verified_bars = [PciMmioBarInfo {
        bar_size: Some(16 << 20),
        ..unsized_gap_bars[0]
    }];
    assert!(
        validate_driver_pci_target_with_boot_display(vgpu, &[], offset_boot, &small_verified_bars)
            .is_err()
    );
    let large_aperture_boot = BootDisplayEvidence {
        gop_fb_phys: 0x8000_0000 + (512 << 20),
        gop_fb_bytes: 8 << 20,
        gop_in_ram: false,
    };
    let large_aperture_bars = [
        PciMmioBarInfo {
            bus: 0,
            dev: 1,
            func: 0,
            is_display: true,
            mem_enabled: true,
            is_64: true,
            bar_base: 0x8000_0000,
            bar_size: Some(1 << 30),
        },
        PciMmioBarInfo {
            bus: 1,
            dev: 0,
            func: 0,
            is_display: true,
            mem_enabled: true,
            is_64: true,
            bar_base: 0xC000_0000,
            bar_size: Some(16 << 10),
        },
    ];
    assert!(
        validate_driver_pci_target_with_boot_display(
            vgpu,
            &[],
            large_aperture_boot,
            &large_aperture_bars
        )
        .is_ok()
    );
    // Intervening PCI BAR between lower display BAR and GOP framebuffer fails closed even with size.
    let split_bars = [
        large_aperture_bars[0],
        PciMmioBarInfo {
            bus: 0,
            dev: 3,
            func: 0,
            is_display: false,
            mem_enabled: true,
            is_64: false,
            bar_base: 0x8100_0000,
            bar_size: None,
        },
    ];
    assert!(
        validate_driver_pci_target_with_boot_display(vgpu, &[], large_aperture_boot, &split_bars)
            .is_err()
    );
    // Missing framebuffer info, RAM-backed GOP (e.g. sole virtio-gpu), or disabled/unreadable BAR
    // ALL fail closed.
    assert!(
        validate_driver_pci_target_with_boot_display(
            vgpu,
            &[],
            BootDisplayEvidence {
                gop_fb_phys: 0,
                gop_fb_bytes: 0,
                gop_in_ram: false,
            },
            &qemu_bars,
        )
        .is_err()
    );
    assert!(
        validate_driver_pci_target_with_boot_display(
            vgpu,
            &[],
            BootDisplayEvidence {
                gop_fb_phys: 0x8000_0000,
                gop_fb_bytes: 8 << 20,
                gop_in_ram: true,
            },
            &qemu_bars,
        )
        .is_err()
    );
    let unreadable_bars = [PciMmioBarInfo {
        bus: 0,
        dev: 1,
        func: 0,
        is_display: true,
        mem_enabled: false,
        is_64: false,
        bar_base: 0x8000_0000,
        bar_size: None,
    }];
    assert!(
        validate_driver_pci_target_with_boot_display(vgpu, &[], qemu_boot, &unreadable_bars)
            .is_err()
    );
    // Unrelated non-VGA physical adapters (NVIDIA/AMD/Intel 0x03:0x02 or 0x03:0x80) remain refused
    // even when boot display evidence is present.
    let mut other_gpu = vgpu;
    other_gpu.vendor = 0x1002;
    other_gpu.device = 0x73DF;
    assert!(
        validate_driver_pci_target_with_boot_display(other_gpu, &[], qemu_boot, &qemu_bars)
            .is_err()
    );
    let mut nv_3d = vgpu;
    nv_3d.bus = 7;
    nv_3d.vendor = 0x10DE;
    nv_3d.device = 0x1F14;
    nv_3d.subclass = 0x02;
    assert!(
        validate_driver_pci_target_with_boot_display(nv_3d, &[], qemu_boot, &qemu_bars).is_err()
    );
    let mut boot_nvme = vblk;
    boot_nvme.dev = 2;
    boot_nvme.subclass = 0x08;
    assert!(validate_driver_pci_target(boot_nvme, &[(0, 2, 0)]).is_err());
    let mut host_ahci = vblk;
    host_ahci.dev = 31;
    host_ahci.func = 2;
    host_ahci.subclass = 0x06;
    assert!(validate_driver_pci_target(host_ahci, &[(0, 31, 2)]).is_err());

    // Per-driver attach_driver uses DRIVER_PCI_DOMID, enables isolated Bus Master, and leaves the
    // offending device silenced on teardown if an AMD-Vi IO_PAGE_FAULT event was recorded.
    let state = Rc::new(RefCell::new(FakeState {
        cmds: [PCI_CMD_MEM_SPACE; 8],
        ..Default::default()
    }));
    let mut guard = IsolationSession::attach_driver(
        FakeHw::acquire(state.clone()).unwrap(),
        edu.to_func_info(),
        0x2000_0000,
        PAGE_SIZE_4K * 2,
    )
    .expect("driver 4 KiB attach succeeds");
    guard.enable_isolated_bus_master();
    assert_eq!(
        state.borrow().cmds[0] & PCI_CMD_BUS_MASTER,
        PCI_CMD_BUS_MASTER
    );

    // Simulate a hardware IO_PAGE_FAULT captured in the AMD-Vi event log.
    let fault_evt = [
        edu.to_func_info().devid() as u32,
        0x200a_0000,
        0x0020_0000,
        0,
    ];
    assert!(is_io_page_fault_for(fault_evt, edu.to_func_info().devid()));
    state.borrow_mut().event_log = IommuEventLog {
        count: 1,
        first: Some(fault_evt),
    };
    assert_eq!(guard.read_event_log().count, 1);
    let outcome = guard.release_with_reset(TeardownReset::QuiesceOnly);
    assert_eq!(outcome.summary.domid, DRIVER_PCI_DOMID);
    assert_eq!(outcome.summary.evt_count, 1);
    assert!(
        !outcome.summary.cmd_restored,
        "faulted driver device must stay silenced"
    );
    assert_eq!(outcome.summary.ram_disposition, RamDisposition::Reusable);
    assert_eq!(state.borrow().cmds[0], PCI_CMD_INTX_DISABLE);
    assert!(!state.borrow().busy_locked);

    // Unverified DMA timeout must quarantine both domain and RAM, leaving PCI_COMMAND silenced.
    let state2 = Rc::new(RefCell::new(FakeState {
        cmds: [PCI_CMD_MEM_SPACE; 8],
        ..Default::default()
    }));
    let mut guard2 = IsolationSession::attach_driver(
        FakeHw::acquire(state2.clone()).unwrap(),
        edu.to_func_info(),
        0x2000_0000,
        PAGE_SIZE_4K,
    )
    .expect("driver 4 KiB attach succeeds");
    guard2.enable_isolated_bus_master();
    let q_outcome = guard2.quarantine_unverified_drain();
    assert!(!q_outcome.summary.quiesce_ok);
    assert!(!q_outcome.summary.cmd_restored);
    assert_eq!(
        q_outcome.summary.ram_disposition,
        RamDisposition::Quarantine
    );
    assert_eq!(
        q_outcome.summary.quarantine_reason,
        Some(QuarantineReason::TeardownQuiesceFailed)
    );
    assert_eq!(state2.borrow().cmds[0], PCI_CMD_INTX_DISABLE);
    assert!(state2.borrow().enabled);
    assert!(state2.borrow().busy_locked);
    assert_eq!(state2.borrow().quarantined_spans.len(), 1);

    // Clean per-driver teardown (0 events) still keeps PCI_COMMAND silenced (never restores Bus
    // Master back into passthrough mode even if firmware left it enabled before attach).
    let state3 = Rc::new(RefCell::new(FakeState {
        cmds: [PCI_CMD_MEM_SPACE | PCI_CMD_BUS_MASTER; 8],
        ..Default::default()
    }));
    let mut guard3 = IsolationSession::attach_driver(
        FakeHw::acquire(state3.clone()).unwrap(),
        edu.to_func_info(),
        0x2000_0000,
        PAGE_SIZE_4K,
    )
    .expect("clean driver attach");
    guard3.enable_isolated_bus_master_no_intx();
    assert_eq!(
        state3.borrow().cmds[0] & (PCI_CMD_MEM_SPACE | PCI_CMD_BUS_MASTER | PCI_CMD_INTX_DISABLE),
        PCI_CMD_MEM_SPACE | PCI_CMD_BUS_MASTER | PCI_CMD_INTX_DISABLE
    );
    let clean_out = guard3.release_with_reset(TeardownReset::QuiesceOnly);
    assert_eq!(clean_out.summary.evt_count, 0);
    assert!(!clean_out.summary.cmd_restored);
    assert_eq!(clean_out.summary.ram_disposition, RamDisposition::Reusable);
    assert_eq!(state3.borrow().cmds[0], PCI_CMD_INTX_DISABLE);
    assert!(!state3.borrow().busy_locked);
}

#[test]
fn driver_dma_buffer_pinned_on_attach_rollback_timeout_and_freed_on_ordinary_reject() {
    use std::cell::Cell;

    struct TrackedDmaBuf {
        quarantined: Rc<Cell<bool>>,
        frees: Rc<Cell<usize>>,
    }
    impl Drop for TrackedDmaBuf {
        fn drop(&mut self) {
            if !self.quarantined.get() {
                self.frees.set(self.frees.get() + 1);
            }
        }
    }

    let edu = PciFuncInfo {
        bus: 0,
        dev: 4,
        func: 0,
        vendor: 0x1234,
        device: 0x11E8,
        flr_supported: false,
    };

    // 1. Ordinary attach rejection (attach wait times out, rollback flush succeeds): buffer MUST be freed.
    let frees_ok = Rc::new(Cell::new(0));
    let q_flag_ok = Rc::new(Cell::new(false));
    let state_ok = Rc::new(RefCell::new(FakeState {
        flush_results: vec![false, true],
        ..Default::default()
    }));
    {
        let _buf = TrackedDmaBuf {
            quarantined: q_flag_ok.clone(),
            frees: frees_ok.clone(),
        };
        let res = IsolationSession::attach_driver(
            FakeHw::acquire(state_ok.clone()).unwrap(),
            edu,
            0x2000_0000,
            PAGE_SIZE_4K,
        );
        assert!(res.is_err());
        if !state_ok.borrow().quarantined_spans.is_empty() {
            q_flag_ok.set(true);
        }
    }
    assert!(!q_flag_ok.get());
    assert_eq!(frees_ok.get(), 1, "ordinary rejection must free DMA buffer");
    assert!(!state_ok.borrow().busy_locked);

    // 2. Attach + rollback timeout (`AttachRollbackFailed`): buffer MUST stay pinned (0 frees).
    let frees_q = Rc::new(Cell::new(0));
    let q_flag_q = Rc::new(Cell::new(false));
    let state_q = Rc::new(RefCell::new(FakeState {
        flush_results: vec![false, false],
        ..Default::default()
    }));
    {
        let _buf = TrackedDmaBuf {
            quarantined: q_flag_q.clone(),
            frees: frees_q.clone(),
        };
        let res = IsolationSession::attach_driver(
            FakeHw::acquire(state_q.clone()).unwrap(),
            edu,
            0x2000_0000,
            PAGE_SIZE_4K,
        );
        assert!(res.is_err());
        if !state_q.borrow().quarantined_spans.is_empty() {
            q_flag_q.set(true);
        }
    }
    assert!(q_flag_q.get());
    assert_eq!(
        frees_q.get(),
        0,
        "AttachRollbackFailed quarantine must NEVER deallocate quarantined DMA pages"
    );
    assert!(state_q.borrow().busy_locked);
    assert_eq!(
        state_q.borrow().quarantined_spans,
        vec![(
            0x2000_0000,
            PAGE_SIZE_4K,
            QuarantineReason::AttachRollbackFailed
        )]
    );
}

#[test]
fn pci_function_reservation_blocks_conflicts_and_quarantined_functions_before_any_hw_write() {
    let mut table = PciFunctionReservationTable::new();
    let bdf = (0, 4, 0);
    let mut cmd_writes = 0usize;
    let mut bar_writes = 0usize;

    let try_size_bar = |tbl: &mut PciFunctionReservationTable,
                        global_q: bool,
                        cmd_w: &mut usize,
                        bar_w: &mut usize|
     -> Result<(), String> {
        tbl.try_reserve(bdf, global_q)?;
        *cmd_w += 1;
        *bar_w += 1;
        Ok(())
    };

    // First owner reserves (0, 4, 0) cleanly.
    assert!(try_size_bar(&mut table, false, &mut cmd_writes, &mut bar_writes).is_ok());
    assert_eq!((cmd_writes, bar_writes), (1, 1));
    assert!(table.is_reserved(bdf));

    // Conflicting second owner (e.g. MMIO-only driver or diagnostic probe) is rejected with ZERO HW writes.
    assert!(try_size_bar(&mut table, false, &mut cmd_writes, &mut bar_writes).is_err());
    assert_eq!((cmd_writes, bar_writes), (1, 1));

    // After normal release, a subsequent owner can acquire cleanly.
    table.release(bdf);
    assert!(!table.is_reserved(bdf));
    assert!(try_size_bar(&mut table, false, &mut cmd_writes, &mut bar_writes).is_ok());
    assert_eq!((cmd_writes, bar_writes), (2, 2));

    // After quarantine of that BDF (or global IOMMU quarantine), all future attempts fail with ZERO HW writes.
    table.quarantine(bdf);
    assert!(!table.is_reserved(bdf));
    assert!(table.is_quarantined(bdf));
    assert!(try_size_bar(&mut table, false, &mut cmd_writes, &mut bar_writes).is_err());
    assert!(try_size_bar(&mut table, true, &mut cmd_writes, &mut bar_writes).is_err());
    assert_eq!((cmd_writes, bar_writes), (2, 2));

    // Global IOMMU quarantine also blocks reserving any other PCI function before HW writes.
    assert!(table.try_reserve((0, 6, 0), true).is_err());
}

#[test]
fn driver_cancel_quarantines_unverified_legacy_or_pending_pcie_drain_and_preserves_idle_cancel() {
    use std::cell::Cell;

    struct TrackedBuf {
        quarantined: Rc<Cell<bool>>,
        frees: Rc<Cell<usize>>,
    }
    impl Drop for TrackedBuf {
        fn drop(&mut self) {
            if !self.quarantined.get() {
                self.frees.set(self.frees.get() + 1);
            }
        }
    }

    // 1. Policy matrix: clean exit on a legacy device with MMIO writes STILL requires a kernel
    //    verified idle probe; an unknown device or pending transfer on clean exit MUST quarantine!
    assert_eq!(
        classify_driver_drain_evidence(false, 0, true, false),
        LegacyDrainEvidence::NoMmioWrites
    );
    assert_eq!(
        classify_driver_drain_evidence(false, 4, false, true),
        LegacyDrainEvidence::VerifiedIdle
    );
    assert_eq!(
        classify_driver_drain_evidence(false, 4, false, false),
        LegacyDrainEvidence::Unverified
    );
    assert_eq!(
        classify_driver_drain_evidence(false, 4, true, true),
        LegacyDrainEvidence::Unverified
    );
    assert_eq!(
        classify_driver_drain_evidence(true, 4, true, false),
        LegacyDrainEvidence::PcieHardware
    );
    assert_eq!(
        driver_teardown_action(LegacyDrainEvidence::NoMmioWrites),
        DriverTeardownAction::QuiesceAndRelease
    );
    assert_eq!(
        driver_teardown_action(LegacyDrainEvidence::VerifiedIdle),
        DriverTeardownAction::QuiesceAndRelease
    );
    assert_eq!(
        driver_teardown_action(LegacyDrainEvidence::Unverified),
        DriverTeardownAction::QuarantineUnverifiedDrain
    );
    assert_eq!(
        driver_teardown_action(LegacyDrainEvidence::PcieHardware),
        DriverTeardownAction::QuiesceAndRelease
    );

    let legacy_edu = PciFuncInfo {
        bus: 0,
        dev: 4,
        func: 0,
        vendor: 0x1234,
        device: 0x11E8,
        flr_supported: false,
    };

    // 2. Clean exit (exit 0) on a legacy device with a simulated pending transfer (idle probe
    //    returns false / times out): MUST quarantine domain + pin DMA pages (0 frees)!
    let frees_clean_pending = Rc::new(Cell::new(0));
    let q_clean_pending = Rc::new(Cell::new(false));
    let state_clean_pending = Rc::new(RefCell::new(FakeState::default()));
    {
        let buf = TrackedBuf {
            quarantined: q_clean_pending.clone(),
            frees: frees_clean_pending.clone(),
        };
        let mut guard = IsolationSession::attach_driver(
            FakeHw::acquire(state_clean_pending.clone()).unwrap(),
            legacy_edu,
            0x2000_0000,
            PAGE_SIZE_4K,
        )
        .unwrap();
        guard.enable_isolated_bus_master_no_intx();
        let evidence = classify_driver_drain_evidence(false, 4, false, false);
        assert_eq!(
            driver_teardown_action(evidence),
            DriverTeardownAction::QuarantineUnverifiedDrain
        );
        let outcome = guard.quarantine_unverified_drain();
        assert_eq!(outcome.summary.ram_disposition, RamDisposition::Quarantine);
        buf.quarantined.set(true);
    }
    assert_eq!(
        frees_clean_pending.get(),
        0,
        "clean exit with unverified/pending legacy DMA transfer must quarantine pages"
    );
    assert!(state_clean_pending.borrow().enabled);
    assert!(state_clean_pending.borrow().busy_locked);
    assert_eq!(state_clean_pending.borrow().cmds[0], PCI_CMD_INTX_DISABLE);

    // 3. Legacy device cancelled AFTER MMIO DMA writes: must quarantine domain + pin DMA pages (0 frees).
    let frees_active = Rc::new(Cell::new(0));
    let q_active = Rc::new(Cell::new(false));
    let state_active = Rc::new(RefCell::new(FakeState::default()));
    {
        let buf = TrackedBuf {
            quarantined: q_active.clone(),
            frees: frees_active.clone(),
        };
        let mut guard = IsolationSession::attach_driver(
            FakeHw::acquire(state_active.clone()).unwrap(),
            legacy_edu,
            0x2000_0000,
            PAGE_SIZE_4K,
        )
        .unwrap();
        guard.enable_isolated_bus_master_no_intx();
        let evidence = classify_driver_drain_evidence(false, 4, true, true);
        assert_eq!(
            driver_teardown_action(evidence),
            DriverTeardownAction::QuarantineUnverifiedDrain
        );
        let outcome = guard.quarantine_unverified_drain();
        assert_eq!(outcome.summary.ram_disposition, RamDisposition::Quarantine);
        buf.quarantined.set(true);
    }
    assert_eq!(frees_active.get(), 0);
    assert!(state_active.borrow().enabled);
    assert!(state_active.borrow().busy_locked);
    assert_eq!(state_active.borrow().cmds[0], PCI_CMD_INTX_DISABLE);

    // 4. Legacy IDLE device cancelled (0 MMIO writes): normal cancellation reclaims domain + pages.
    let frees_idle = Rc::new(Cell::new(0));
    let q_idle = Rc::new(Cell::new(false));
    let state_idle = Rc::new(RefCell::new(FakeState::default()));
    {
        let _buf = TrackedBuf {
            quarantined: q_idle.clone(),
            frees: frees_idle.clone(),
        };
        let mut guard = IsolationSession::attach_driver(
            FakeHw::acquire(state_idle.clone()).unwrap(),
            legacy_edu,
            0x2000_0000,
            PAGE_SIZE_4K,
        )
        .unwrap();
        guard.enable_isolated_bus_master_no_intx();
        let evidence = classify_driver_drain_evidence(false, 0, true, false);
        assert_eq!(
            driver_teardown_action(evidence),
            DriverTeardownAction::QuiesceAndRelease
        );
        let outcome = guard.release_with_reset(TeardownReset::QuiesceOnly);
        assert_eq!(outcome.summary.ram_disposition, RamDisposition::Reusable);
    }
    assert_eq!(frees_idle.get(), 1);
    assert!(!state_idle.borrow().busy_locked);

    // 5. PCIe device cancelled with stuck Transactions Pending (quiesce_dma returns false):
    //    must quarantine domain + pin DMA pages (0 frees).
    let frees_pcie = Rc::new(Cell::new(0));
    let q_pcie = Rc::new(Cell::new(false));
    let state_pcie = Rc::new(RefCell::new(FakeState {
        quiesce_results: vec![true, false], // attach quiesce passes; teardown pending stuck!
        ..Default::default()
    }));
    {
        let buf = TrackedBuf {
            quarantined: q_pcie.clone(),
            frees: frees_pcie.clone(),
        };
        let guard = IsolationSession::attach_driver(
            FakeHw::acquire(state_pcie.clone()).unwrap(),
            legacy_edu,
            0x2000_0000,
            PAGE_SIZE_4K,
        )
        .unwrap();
        let outcome = guard.release_with_reset(TeardownReset::QuiesceOnly);
        assert_eq!(outcome.summary.ram_disposition, RamDisposition::Quarantine);
        assert_eq!(
            outcome.summary.quarantine_reason,
            Some(QuarantineReason::TeardownQuiesceFailed)
        );
        buf.quarantined.set(true);
    }
    assert_eq!(frees_pcie.get(), 0);
    assert!(state_pcie.borrow().enabled);
    assert!(state_pcie.borrow().busy_locked);
}

#[test]
fn pci_msi_capability_parser_slot_quarantine_and_zero_dma_domain() {
    // 1. Missing cap-list bit or missing MSI capability fails closed.
    let mut cfg = [0u8; 256];
    assert!(parse_pci_msi_capability(&cfg).is_err());
    cfg[0x06] = 1 << 4; // Status.CapabilitiesList
    cfg[0x34] = 0x40;
    cfg[0x40] = 0x10; // PCIe cap, next = 0
    assert!(parse_pci_msi_capability(&cfg).is_err());

    // 2. Cyclic PCI capability list must fail closed instead of looping.
    cfg[0x41] = 0x40;
    assert!(parse_pci_msi_capability(&cfg).is_err());

    // 3. Valid 64-bit MSI capability (matches QEMU edu layout) and 32-bit + PVM layout.
    cfg[0x41] = 0x80;
    cfg[0x80] = PCI_CAP_ID_MSI;
    cfg[0x81] = 0x00;
    cfg[0x82..0x84].copy_from_slice(&MSI_CTRL_64BIT.to_le_bytes());
    let cap64 = parse_pci_msi_capability(&cfg).unwrap();
    assert_eq!(cap64.cap_offset, 0x80);
    assert!(cap64.is_64bit && !cap64.per_vector_masking);
    assert_eq!(cap64.data_offset(), 0x8C);
    assert_eq!(cap64.mask_offset(), None);

    let prog = build_pci_msi_program(cap64, 7, 0x60).unwrap();
    assert_eq!(prog.addr_lo, 0xFEE0_7000);
    assert_eq!(prog.addr_hi, 0);
    assert_eq!(prog.data, 0x0060);
    // Reject xAPIC physical broadcast ID (0xFF), >255 x2APIC ID, and reserved vectors.
    assert!(build_pci_msi_program(cap64, 0xFE, 0x60).is_ok());
    assert!(build_pci_msi_program(cap64, 0xFF, 0x60).is_err());
    assert!(build_pci_msi_program(cap64, 256, 0x60).is_err());
    assert!(build_pci_msi_program(cap64, 0, 0x1F).is_err());
    assert!(build_pci_msi_program(cap64, 0, 0xFF).is_err());

    // Reject already-enabled MSI and already-enabled MSI-X routes before touching any registers.
    let mut active_msi_cfg = cfg;
    active_msi_cfg[0x82..0x84].copy_from_slice(&(MSI_CTRL_64BIT | MSI_CTRL_ENABLE).to_le_bytes());
    assert!(parse_pci_msi_capability(&active_msi_cfg).is_err());

    let mut active_msix_cfg = cfg;
    active_msix_cfg[0x81] = 0xA0;
    active_msix_cfg[0xA0] = PCI_CAP_ID_MSIX;
    active_msix_cfg[0xA1] = 0x00;
    active_msix_cfg[0xA2..0xA4].copy_from_slice(&MSIX_CTRL_ENABLE.to_le_bytes());
    assert!(parse_pci_msi_capability(&active_msix_cfg).is_err());

    // Missing device (vendor 0xFFFF) fails closed.
    let mut vanished_cfg = cfg;
    vanished_cfg[0x00] = 0xFF;
    vanished_cfg[0x01] = 0xFF;
    assert!(parse_pci_msi_capability(&vanished_cfg).is_err());

    // Duplicate MSI capabilities (e.g. inactive at 0x40 followed by active/duplicate at 0x60) fail closed.
    let mut dup_msi_cfg = [0u8; 256];
    dup_msi_cfg[0x00..0x02].copy_from_slice(&0x1234u16.to_le_bytes());
    dup_msi_cfg[0x06] = 1 << 4;
    dup_msi_cfg[0x34] = 0x40;
    dup_msi_cfg[0x40] = PCI_CAP_ID_MSI;
    dup_msi_cfg[0x41] = 0x60;
    dup_msi_cfg[0x42..0x44].copy_from_slice(&MSI_CTRL_64BIT.to_le_bytes());
    dup_msi_cfg[0x60] = PCI_CAP_ID_MSI;
    dup_msi_cfg[0x61] = 0x00;
    dup_msi_cfg[0x62..0x64].copy_from_slice(&(MSI_CTRL_64BIT | MSI_CTRL_ENABLE).to_le_bytes());
    let dup_err = parse_pci_msi_capability(&dup_msi_cfg).unwrap_err();
    assert!(dup_err.contains("duplicate"), "{dup_err}");
    // Even if both MSI entries are inactive, duplicate MSI capabilities are ambiguous and rejected.
    dup_msi_cfg[0x62..0x64].copy_from_slice(&MSI_CTRL_64BIT.to_le_bytes());
    let dup_err2 = parse_pci_msi_capability(&dup_msi_cfg).unwrap_err();
    assert!(dup_err2.contains("duplicate"), "{dup_err2}");

    // Invalid non-zero capability pointer into standard header (< 0x40) fails closed.
    let mut bad_ptr_cfg = cfg;
    bad_ptr_cfg[0x81] = 0x20;
    let ptr_err = parse_pci_msi_capability(&bad_ptr_cfg).unwrap_err();
    assert!(
        ptr_err.contains("invalid PCI capability pointer"),
        "{ptr_err}"
    );

    // Unterminated capability list exceeding 48 entries (48 distinct 4-byte caps without 0 terminator) fails closed.
    // Note: 0x40..=0xFC holds 48 distinct 4-byte aligned slots (0x40 + 47*4 = 0xFC); linking
    // slot 47 (0xFC) to a 49th non-zero pointer hits the explicit 48-step termination check!
    let mut long_cfg = [0u8; 256];
    long_cfg[0x00..0x02].copy_from_slice(&0x1234u16.to_le_bytes());
    long_cfg[0x06] = 1 << 4;
    long_cfg[0x34] = 0x40;
    long_cfg[0x40] = PCI_CAP_ID_MSI;
    for i in 0..48usize {
        let off = 0x40 + i * 4;
        if i > 0 {
            long_cfg[off] = 0x09; // vendor-specific dummy cap
        }
        long_cfg[off + 1] = if i == 47 { 0x40 } else { (off + 4) as u8 };
    }
    let long_err = parse_pci_msi_capability(&long_cfg).unwrap_err();
    assert!(long_err.contains("unterminated"), "{long_err}");

    // 32-bit with per-vector masking at +0xE8 fits (20 bytes -> 0xFC), whereas +0xF0 overflows 256 B.
    let mut cfg32 = [0u8; 256];
    cfg32[0x06] = 1 << 4;
    cfg32[0x34] = 0xE8;
    cfg32[0xE8] = PCI_CAP_ID_MSI;
    cfg32[0xEA..0xEC].copy_from_slice(&MSI_CTRL_PVM.to_le_bytes());
    let cap32 = parse_pci_msi_capability(&cfg32).unwrap();
    assert!(!cap32.is_64bit && cap32.per_vector_masking);
    assert_eq!(cap32.data_offset(), 0xF0);
    assert_eq!(cap32.mask_offset(), Some(0xF4));
    cfg32[0x34] = 0xF0;
    cfg32[0xF0] = PCI_CAP_ID_MSI;
    cfg32[0xF2..0xF4].copy_from_slice(&MSI_CTRL_PVM.to_le_bytes());
    assert!(parse_pci_msi_capability(&cfg32).is_err());

    // 4. DriverMsiSlotTable enforces per-BDF uniqueness, clean release, exhaustion, and permanent
    //    slot quarantine so a quarantined device can never spoof a reused vector slot.
    let mut slots = DriverMsiSlotTable::new();
    let s0 = slots.try_allocate((0, 4, 0)).unwrap();
    assert_eq!(s0, 0);
    assert_eq!(slots.active_count(), 1);
    assert!(slots.try_allocate((0, 4, 0)).is_err()); // duplicate BDF rejected
    assert!(!slots.release(s0, (0, 5, 0))); // wrong BDF cannot release
    assert!(slots.release(s0, (0, 4, 0)));
    assert_eq!(slots.active_count(), 0);

    let s_q = slots.try_allocate((0, 4, 0)).unwrap();
    slots.quarantine(s_q, (0, 4, 0));
    assert_eq!(slots.active_count(), 0);
    assert_eq!(slots.quarantined_count(), 1);
    assert!(!slots.release(s_q, (0, 4, 0))); // quarantined slot never releases
    assert!(slots.try_allocate((0, 4, 0)).is_err()); // quarantined BDF never re-allocates
    // Remaining 15 slots allocate cleanly without ever returning quarantined slot 0; 16th fails.
    for i in 1..DRIVER_MSI_SLOT_COUNT {
        let idx = slots.try_allocate((0, i as u8 + 4, 0)).unwrap();
        assert_ne!(idx, s_q);
    }
    assert!(slots.try_allocate((1, 0, 0)).is_err());

    // 5. Zero-DMA per-driver isolation domain maps 0 bytes cleanly and rejects non-zero args.
    assert_eq!(validate_driver_zero_dma_span(0, 0), Ok(0));
    assert!(validate_driver_zero_dma_span(0x1000, 0).is_err());
    assert!(validate_driver_zero_dma_span(0, 4096).is_err());
    let st = Rc::new(RefCell::new(FakeState::default()));
    let edu = PciFuncInfo {
        bus: 0,
        dev: 4,
        func: 0,
        vendor: 0x1234,
        device: 0x11E8,
        flr_supported: false,
    };
    let mut zero_guard =
        IsolationSession::attach_driver_zero_dma(FakeHw::acquire(st.clone()).unwrap(), edu)
            .unwrap();
    zero_guard.enable_isolated_bus_master_no_intx();
    assert!(st.borrow().events.contains(&Event::ProgramEnable(0, 0)));
    let out = zero_guard.release_with_reset(TeardownReset::QuiesceOnly);
    assert_eq!(out.summary.domid, DRIVER_PCI_DOMID);
    assert_eq!(out.summary.ram_disposition, RamDisposition::Reusable);
    assert!(!out.summary.cmd_restored);
    assert!(!st.borrow().busy_locked);
}

struct FakeMsiIo {
    cfg: [u8; 256],
    vanished: bool,
    corrupt_addr_readback: bool,
    corrupt_data_readback: bool,
    refuse_enable: bool,
    stuck_enable_on_disable: bool,
    stuck_mask_on_disable: bool,
    writes: usize,
    clears: usize,
}

impl FakeMsiIo {
    fn new_pvm_64bit() -> Self {
        let mut cfg = [0u8; 256];
        cfg[0x00..0x02].copy_from_slice(&0x1234u16.to_le_bytes());
        cfg[0x06] = 1 << 4;
        cfg[0x34] = 0x80;
        cfg[0x80] = PCI_CAP_ID_MSI;
        cfg[0x81] = 0x00;
        cfg[0x82..0x84].copy_from_slice(&(MSI_CTRL_64BIT | MSI_CTRL_PVM).to_le_bytes());
        Self {
            cfg,
            vanished: false,
            corrupt_addr_readback: false,
            corrupt_data_readback: false,
            refuse_enable: false,
            stuck_enable_on_disable: false,
            stuck_mask_on_disable: false,
            writes: 0,
            clears: 0,
        }
    }
}

impl PciMsiConfigIo for FakeMsiIo {
    fn read_cfg16(&mut self, offset: u8) -> u16 {
        if self.vanished {
            return 0xFFFF;
        }
        let off = usize::from(offset);
        let val = u16::from_le_bytes([self.cfg[off], self.cfg[off + 1]]);
        if self.corrupt_data_readback && offset == 0x8C {
            return val ^ 0x0001;
        }
        val
    }

    fn read_cfg32(&mut self, offset: u8) -> u32 {
        if self.vanished {
            return 0xFFFF_FFFF;
        }
        let off = usize::from(offset);
        let val = u32::from_le_bytes([
            self.cfg[off],
            self.cfg[off + 1],
            self.cfg[off + 2],
            self.cfg[off + 3],
        ]);
        if self.corrupt_addr_readback && offset == 0x84 {
            return val ^ 0x1000;
        }
        val
    }

    fn write_cfg16(&mut self, offset: u8, mut val: u16) {
        self.writes += 1;
        if self.vanished {
            return;
        }
        if offset == 0x82 {
            if self.refuse_enable {
                val &= !MSI_CTRL_ENABLE;
            }
            if self.stuck_enable_on_disable && (val & MSI_CTRL_ENABLE) == 0 {
                val |= MSI_CTRL_ENABLE;
            }
        }
        let off = usize::from(offset);
        self.cfg[off..off + 2].copy_from_slice(&val.to_le_bytes());
    }

    fn write_cfg32(&mut self, offset: u8, mut val: u32) {
        self.writes += 1;
        if self.vanished {
            return;
        }
        if offset == 0x90 && self.stuck_mask_on_disable && (val & 1) != 0 {
            val &= !1;
        }
        let off = usize::from(offset);
        self.cfg[off..off + 4].copy_from_slice(&val.to_le_bytes());
    }

    fn clear_slot_counter(&mut self, _slot: usize) {
        self.clears += 1;
    }
}

#[test]
fn pci_msi_attach_and_teardown_verify_readbacks_and_quarantine_on_failure() {
    let bdf = (0, 4, 0);

    // 1. Clean attach + clean disable readback verifies every field and releases slot.
    let mut io = FakeMsiIo::new_pvm_64bit();
    let cfg = io.cfg;
    let mut slots = DriverMsiSlotTable::new();
    let (cap, slot, vec) =
        attach_and_verify_pci_msi(&mut io, &mut slots, bdf, &cfg, 3, 0x60).unwrap();
    assert_eq!((slot, vec), (0, 0x60));
    assert_eq!(io.read_cfg32(0x84), 0xFEE0_3000);
    assert_eq!(io.read_cfg32(0x88), 0);
    assert_eq!(io.read_cfg16(0x8C), 0x0060);
    assert_ne!(io.read_cfg16(0x82) & MSI_CTRL_ENABLE, 0);
    assert!(disable_and_verify_pci_msi(&mut io, cap));
    assert_eq!(io.read_cfg16(0x82) & MSI_CTRL_ENABLE, 0);
    assert_eq!(io.read_cfg32(0x90) & 1, 1);
    assert!(slots.release(slot, bdf));
    assert_eq!((slots.active_count(), slots.quarantined_count()), (0, 0));

    // 2. Attach fails on address, data, or enable readback mismatch -> clean disable releases slot.
    for case in ["addr", "data", "enable"] {
        let mut bad_io = FakeMsiIo::new_pvm_64bit();
        let bad_cfg = bad_io.cfg;
        match case {
            "addr" => bad_io.corrupt_addr_readback = true,
            "data" => bad_io.corrupt_data_readback = true,
            "enable" => bad_io.refuse_enable = true,
            _ => unreachable!(),
        }
        let mut s = DriverMsiSlotTable::new();
        let err =
            attach_and_verify_pci_msi(&mut bad_io, &mut s, bdf, &bad_cfg, 0, 0x60).unwrap_err();
        assert!(
            matches!(err, MsiAttachError::FailedClean(_)),
            "{case}: {err:?}"
        );
        assert_eq!((s.active_count(), s.quarantined_count()), (0, 0));
    }

    // 3. Attach readback mismatch AND disable fails (stuck enable) -> slot permanently quarantined.
    let mut stuck_attach = FakeMsiIo::new_pvm_64bit();
    let stuck_cfg = stuck_attach.cfg;
    stuck_attach.corrupt_data_readback = true;
    stuck_attach.stuck_enable_on_disable = true;
    let mut s_q = DriverMsiSlotTable::new();
    let err = attach_and_verify_pci_msi(&mut stuck_attach, &mut s_q, bdf, &stuck_cfg, 0, 0x60)
        .unwrap_err();
    assert!(
        matches!(err, MsiAttachError::FailedQuarantined(_)),
        "{err:?}"
    );
    assert_eq!((s_q.active_count(), s_q.quarantined_count()), (0, 1));

    // 4. Teardown disable failures (vanished 0xFFFF device, stuck MSI_CTRL_ENABLE, stuck PVM mask)
    //    all return false so caller quarantines both MSI slot and PCI reservation!
    let mut vanished_io = FakeMsiIo::new_pvm_64bit();
    let vanished_cfg = vanished_io.cfg;
    let mut s_v = DriverMsiSlotTable::new();
    let (v_cap, v_slot, _) =
        attach_and_verify_pci_msi(&mut vanished_io, &mut s_v, bdf, &vanished_cfg, 0, 0x60).unwrap();
    vanished_io.vanished = true;
    assert!(!disable_and_verify_pci_msi(&mut vanished_io, v_cap));
    s_v.quarantine(v_slot, bdf);
    assert_eq!((s_v.active_count(), s_v.quarantined_count()), (0, 1));

    let mut stuck_en = FakeMsiIo::new_pvm_64bit();
    let stuck_en_cfg = stuck_en.cfg;
    let mut s_e = DriverMsiSlotTable::new();
    let (e_cap, _, _) =
        attach_and_verify_pci_msi(&mut stuck_en, &mut s_e, bdf, &stuck_en_cfg, 0, 0x60).unwrap();
    stuck_en.stuck_enable_on_disable = true;
    assert!(!disable_and_verify_pci_msi(&mut stuck_en, e_cap));

    let mut stuck_mask = FakeMsiIo::new_pvm_64bit();
    let stuck_mask_cfg = stuck_mask.cfg;
    let mut s_m = DriverMsiSlotTable::new();
    let (m_cap, _, _) =
        attach_and_verify_pci_msi(&mut stuck_mask, &mut s_m, bdf, &stuck_mask_cfg, 0, 0x60)
            .unwrap();
    stuck_mask.stuck_mask_on_disable = true;
    assert!(!disable_and_verify_pci_msi(&mut stuck_mask, m_cap));

    // 5. Already-enabled MSI or MSI-X rejected with zero PCI config writes.
    let mut pre_en = FakeMsiIo::new_pvm_64bit();
    pre_en.cfg[0x82..0x84].copy_from_slice(&(MSI_CTRL_64BIT | MSI_CTRL_ENABLE).to_le_bytes());
    let pre_cfg = pre_en.cfg;
    let mut s_pre = DriverMsiSlotTable::new();
    assert!(matches!(
        attach_and_verify_pci_msi(&mut pre_en, &mut s_pre, bdf, &pre_cfg, 0, 0x60),
        Err(MsiAttachError::FailedClean(_))
    ));
    assert_eq!(pre_en.writes, 0);
    assert_eq!((s_pre.active_count(), s_pre.quarantined_count()), (0, 0));
}

#[test]
fn intel_vtd_descriptors_frcd_gcmd_and_unit_validation() {
    // 1. Root, Context, and SLPT descriptor encodings.
    assert_eq!(vtd_root_entry(0x0012_3000), [0x0012_3001, 0]);
    let pt_ctx = vtd_context_passthrough(VTD_AW_39BIT);
    assert_eq!(pt_ctx[0], (0b10 << 2) | 1);
    assert_eq!(
        pt_ctx[1],
        ((VTD_PASSTHROUGH_DOMID as u64) << 8) | u64::from(VTD_AW_39BIT)
    );
    let iso_ctx = vtd_context_slpt(0x0045_6000, DRIVER_PCI_DOMID, VTD_AW_48BIT);
    assert_eq!(iso_ctx[0], 0x0045_6001);
    assert_eq!(
        iso_ctx[1],
        ((DRIVER_PCI_DOMID as u64) << 8) | u64::from(VTD_AW_48BIT)
    );
    assert_eq!(vtd_slpt_branch(0x00AB_C000), 0x00AB_C003);
    assert_eq!(vtd_slpt_leaf_4k(0x00DE_F000), 0x00DE_F003);

    // 2. Primary Fault Recording Register (FRCD) matching requires F=1, FR!=0, exact SID.
    let devid: u16 = 3 << 3; // 00:03.0
    assert!(vtd_frcd_matches_devid(
        [0x0001_1000, 0, u32::from(devid), (1 << 31) | 0x05],
        devid
    ));
    assert!(!vtd_frcd_matches_devid(
        [0x0001_1000, 0, u32::from(devid), 0x05],
        devid
    )); // F=0
    assert!(!vtd_frcd_matches_devid(
        [0x0001_1000, 0, u32::from(devid), 1 << 31],
        devid
    )); // FR=0
    assert!(!vtd_frcd_matches_devid(
        [0x0001_1000, 0, u32::from(devid + 8), (1 << 31) | 0x05],
        devid
    ));

    // 3. GCMD base masks out one-shot status bits (RTPS=30, FLS=29, AFLS=28, WBFS=27, IRTPS=24).
    let noisy_gsts =
        (1 << 31) | (1 << 30) | (1 << 27) | (1 << 26) | (1 << 25) | (1 << 24) | (1 << 23);
    assert_eq!(
        vtd_gcmd_base_from_gsts(noisy_gsts),
        (1 << 31) | (1 << 26) | (1 << 25) | (1 << 23)
    );

    // 4. DRHD capability snapshot validation (48-bit preference, 39-bit fallback, fail-closed rejects).
    let base_drhd = DmarDrhd {
        flags: 1,
        include_pci_all: true,
        size_bytes: 4096,
        segment: 0,
        register_base: 0xFED9_0000,
        scopes: Vec::new(),
    };
    let good_cap = 0x2 // ND=2 -> 256 domains
        | (1 << 4) // RWBF
        | (0x06 << 8) // SAGAW: 39-bit + 48-bit
        | (38 << 16) // MGAW=39
        | (0x22 << 24) // FRO=0x220
        | (15 << 40) // NFR=16 regs (0x220..0x320)
        | (1 << 54) // DWD
        | (1 << 55); // DRD
    let good_ecap = (1 << 0) // Coherent
        | (1 << 6) // PT supported
        | (0x10 << 8); // IRO=0x100
    let good_regs = VtdRegSnapshot {
        ver: 0x10,
        cap: good_cap,
        ecap: good_ecap,
        gsts: 0,
    };
    assert!(good_regs.rwbf_required() && good_regs.dwd_supported() && good_regs.drd_supported());
    assert!(good_regs.coherent_page_walk() && good_regs.pt_supported());
    assert_eq!(good_regs.fro_bytes(), 0x220);
    assert_eq!(good_regs.nfr_count(), 16);
    assert_eq!(good_regs.iro_bytes(), 0x100);
    assert!(!good_regs.qi_enabled() && !good_regs.ir_enabled());

    let cfg48 = validate_vtd_unit_for_driver_isolation(&base_drhd, good_regs, 39).unwrap();
    assert_eq!((cfg48.aw, cfg48.slpt_levels), (VTD_AW_48BIT, 4));
    assert_eq!(
        (cfg48.fro_bytes, cfg48.nfr_count, cfg48.iro_bytes),
        (0x220, 16, 0x100)
    );

    // 39-bit only SAGAW selects 3-level SLPT.
    let regs39 = VtdRegSnapshot {
        cap: (good_cap & !(0x1F << 8)) | (0x02 << 8),
        ..good_regs
    };
    let cfg39 = validate_vtd_unit_for_driver_isolation(&base_drhd, regs39, 39).unwrap();
    assert_eq!((cfg39.aw, cfg39.slpt_levels), (VTD_AW_39BIT, 3));

    // Rejections: segment != 0, TES=1, QIES=1, !PT, ndoms<=2, bad HAW, unsupported SAGAW, OOB/low FRO/IRO.
    let mut seg1 = base_drhd.clone();
    seg1.segment = 1;
    assert!(validate_vtd_unit_for_driver_isolation(&seg1, good_regs, 39).is_err());
    assert!(
        validate_vtd_unit_for_driver_isolation(
            &base_drhd,
            VtdRegSnapshot {
                gsts: 1 << 31,
                ..good_regs
            },
            39
        )
        .is_err()
    );
    assert!(
        validate_vtd_unit_for_driver_isolation(
            &base_drhd,
            VtdRegSnapshot {
                gsts: 1 << 26,
                ..good_regs
            },
            39
        )
        .is_err()
    );
    // Active Interrupt Remapping (GSTS.IRES = bit 25) conflicts with physical MSI programming.
    assert!(
        validate_vtd_unit_for_driver_isolation(
            &base_drhd,
            VtdRegSnapshot {
                gsts: 1 << 25,
                ..good_regs
            },
            39
        )
        .is_err()
    );
    assert!(
        validate_vtd_unit_for_driver_isolation(
            &base_drhd,
            VtdRegSnapshot {
                ecap: good_ecap & !(1 << 6),
                ..good_regs
            },
            39
        )
        .is_err()
    );
    assert!(
        validate_vtd_unit_for_driver_isolation(
            &base_drhd,
            VtdRegSnapshot {
                cap: (good_cap & !0x7) | 7,
                ..good_regs
            },
            39
        )
        .is_err()
    );
    assert!(validate_vtd_unit_for_driver_isolation(&base_drhd, good_regs, 38).is_err());
    assert!(
        validate_vtd_unit_for_driver_isolation(
            &base_drhd,
            VtdRegSnapshot {
                cap: good_cap & !(0x1F << 8),
                ..good_regs
            },
            39
        )
        .is_err()
    );
    // FRO/IRO below fixed register bank (<0x40) or outside DRHD window rejected.
    assert!(
        validate_vtd_unit_for_driver_isolation(
            &base_drhd,
            VtdRegSnapshot {
                cap: good_cap & !(0x3FF << 24),
                ..good_regs
            },
            39
        )
        .is_err()
    );
    assert!(
        validate_vtd_unit_for_driver_isolation(
            &base_drhd,
            VtdRegSnapshot {
                cap: (good_cap & !(0x3FF << 24)) | (0x100 << 24),
                ..good_regs
            },
            39
        )
        .is_err()
    );
    assert!(
        validate_vtd_unit_for_driver_isolation(
            &base_drhd,
            VtdRegSnapshot {
                ecap: good_ecap & !(0x3FF << 8),
                ..good_regs
            },
            39
        )
        .is_err()
    );
    assert!(
        validate_vtd_unit_for_driver_isolation(
            &base_drhd,
            VtdRegSnapshot {
                ecap: (good_ecap & !(0x3FF << 8)) | (0x100 << 8),
                ..good_regs
            },
            39
        )
        .is_err()
    );
    // IRO overlapping FRO (exact start 0x220 or inside 0x220..0x320) must be rejected.
    assert!(
        validate_vtd_unit_for_driver_isolation(
            &base_drhd,
            VtdRegSnapshot {
                ecap: (good_ecap & !(0x3FF << 8)) | (0x22 << 8),
                ..good_regs
            },
            39
        )
        .is_err()
    );
    assert!(
        validate_vtd_unit_for_driver_isolation(
            &base_drhd,
            VtdRegSnapshot {
                ecap: (good_ecap & !(0x3FF << 8)) | (0x31 << 8),
                ..good_regs
            },
            39
        )
        .is_err()
    );

    // 5. HPA width guard enforces both Intel VT-d HAW and the 52-bit descriptor address width.
    assert!(validate_vtd_driver_dma_hpa_width(0, 0, 39).is_ok());
    assert!(validate_vtd_driver_dma_hpa_width((1u64 << 39) - 4096, 4096, 39).is_ok());
    assert!(validate_vtd_driver_dma_hpa_width((1u64 << 39) - 4096, 8192, 39).is_err());
    assert!(validate_vtd_driver_dma_hpa_width((1u64 << 52) - 4096, 4096, 64).is_ok());
    assert!(validate_vtd_driver_dma_hpa_width(1u64 << 52, 4096, 64).is_err());
    assert!(validate_vtd_driver_dma_hpa_width(u64::MAX - 2048, 4096, 64).is_err());
    assert!(validate_vtd_driver_dma_hpa_width(0, 4096, 38).is_err());
}

#[test]
fn intel_vtd_drhd_selection_and_rmrr_conflict_guards() {
    let drhd_explicit = DmarDrhd {
        flags: 0,
        include_pci_all: false,
        size_bytes: 4096,
        segment: 0,
        register_base: 0xFED9_0000,
        scopes: vec![DmarDeviceScope {
            scope_type: 1,
            enum_id: 0,
            start_bus: 0,
            path: vec![(3, 0)],
        }],
    };
    let drhd_all = DmarDrhd {
        flags: 1,
        include_pci_all: true,
        size_bytes: 4096,
        segment: 0,
        register_base: 0xFED9_1000,
        scopes: Vec::new(),
    };
    let rmrr_usb = DmarRmrr {
        segment: 0,
        base_addr: 0x7F00_0000,
        limit_addr: 0x7F0F_FFFF,
        scopes: vec![DmarDeviceScope {
            scope_type: 1,
            enum_id: 0,
            start_bus: 0,
            path: vec![(0x14, 0)],
        }],
    };
    let table = DmarTable {
        len: 128,
        host_addr_width: 39,
        flags: 0,
        intr_remap: false,
        x2apic_opt_out: false,
        drhds: vec![drhd_explicit.clone(), drhd_all.clone()],
        rmrrs: vec![rmrr_usb],
        other_structures: 0,
    };

    // Explicit endpoint DRHD wins over INCLUDE_PCI_ALL; unrelated bus-0 endpoint uses INCLUDE_PCI_ALL.
    assert_eq!(select_vtd_drhd_index_for_bdf(&table, 0, 3, 0).unwrap(), 0);
    assert_eq!(select_vtd_drhd_index_for_bdf(&table, 0, 4, 0).unwrap(), 1);
    // RMRR-covered endpoint fails closed.
    assert!(dmar_rmrr_conflicts_bdf(&table, 0, 0x14, 0));
    assert!(select_vtd_drhd_index_for_bdf(&table, 0, 0x14, 0).is_err());

    // Duplicate INCLUDE_PCI_ALL rejected as ambiguous.
    let mut dup_all = table.clone();
    dup_all.drhds.push(drhd_all);
    assert!(select_vtd_drhd_index_for_bdf(&dup_all, 0, 4, 0).is_err());

    // Non-zero bus with a PCI bridge scope on a non-catch-all DRHD fails closed conservatively.
    let bridge_table = DmarTable {
        drhds: vec![
            DmarDrhd {
                flags: 0,
                include_pci_all: false,
                size_bytes: 4096,
                segment: 0,
                register_base: 0xFED9_0000,
                scopes: vec![DmarDeviceScope {
                    scope_type: 2,
                    enum_id: 0,
                    start_bus: 0,
                    path: vec![(1, 0)],
                }],
            },
            table.drhds[1].clone(),
        ],
        rmrrs: Vec::new(),
        ..table
    };
    assert!(select_vtd_drhd_index_for_bdf(&bridge_table, 3, 0, 0).is_err());
    // Uncovered BDF without INCLUDE_PCI_ALL rejected.
    let no_catch_all = DmarTable {
        drhds: vec![drhd_explicit],
        rmrrs: Vec::new(),
        ..bridge_table
    };
    assert!(select_vtd_drhd_index_for_bdf(&no_catch_all, 0, 5, 0).is_err());
}

#[test]
fn attach_driver_quarantines_ram_if_program_and_enable_fails_while_enabled() {
    struct StuckEnableHw {
        state: Rc<RefCell<FakeState>>,
        leave_enabled: bool,
    }
    impl IommuHardware for StuckEnableHw {
        fn is_enabled(&self) -> bool {
            self.state.borrow().enabled
        }
        fn read_pci_command(&mut self, func: PciFuncInfo) -> u16 {
            self.state.borrow().cmds[func.func as usize]
        }
        fn write_pci_command(&mut self, func: PciFuncInfo, cmd: u16) {
            self.state.borrow_mut().cmds[func.func as usize] = cmd;
        }
        fn quiesce_dma(&mut self, _func: PciFuncInfo) -> bool {
            true
        }
        fn flr_func_silenced(&mut self, func: PciFuncInfo) -> Result<FlrResult, String> {
            Ok(FlrResult {
                vendor: func.vendor,
                device: func.device,
                elapsed_ms: 0,
                trans_pending_cleared: true,
            })
        }
        fn program_and_enable(
            &mut self,
            _funcs: &[PciFuncInfo],
            _guest_hpa: u64,
            _guest_bytes: usize,
        ) -> Result<(), String> {
            if self.leave_enabled {
                self.state.borrow_mut().enabled = true;
            }
            Err(String::from("simulated VT-d TES timeout"))
        }
        fn flush_devids_sync(&mut self, _devids: &[u16]) -> bool {
            true
        }
        fn write_passthrough_dtes(&mut self, _devids: &[u16]) {}
        fn read_event_log(&self) -> IommuEventLog {
            IommuEventLog::default()
        }
        fn write_read_window(&mut self, _window: Option<ReadWindow>) -> Result<(), String> {
            Ok(())
        }
        fn clear_io_page_tables(&mut self) {}
        fn restore_iommu_registers(&mut self) {}
        fn quarantine_ram(&mut self, guest_hpa: u64, guest_bytes: usize, reason: QuarantineReason) {
            self.state
                .borrow_mut()
                .quarantined_spans
                .push((guest_hpa, guest_bytes, reason));
        }
        fn release_busy_lock(&mut self) {
            self.state.borrow_mut().busy_locked = false;
        }
    }

    let edu = PciFuncInfo {
        bus: 0,
        dev: 3,
        func: 0,
        vendor: 0x1234,
        device: 0x11E8,
        flr_supported: false,
    };

    // Clean program_and_enable error (hardware still disabled): releases lock, keeps driver PCI silenced.
    let st_clean = Rc::new(RefCell::new(FakeState {
        busy_locked: true,
        cmds: [PCI_CMD_MEM_SPACE | PCI_CMD_BUS_MASTER; 8],
        ..Default::default()
    }));
    let err_clean = IsolationSession::attach_driver(
        StuckEnableHw {
            state: st_clean.clone(),
            leave_enabled: false,
        },
        edu,
        0x2000_0000,
        PAGE_SIZE_4K,
    )
    .err()
    .unwrap();
    assert!(err_clean.contains("TES timeout"));
    assert!(!st_clean.borrow().busy_locked);
    assert!(st_clean.borrow().quarantined_spans.is_empty());
    assert_eq!(st_clean.borrow().cmds[0], PCI_CMD_INTX_DISABLE);

    // Stuck-enabled program_and_enable error: quarantines RAM and keeps lock held!
    let st_stuck = Rc::new(RefCell::new(FakeState {
        busy_locked: true,
        cmds: [PCI_CMD_MEM_SPACE | PCI_CMD_BUS_MASTER; 8],
        ..Default::default()
    }));
    let _ = IsolationSession::attach_driver(
        StuckEnableHw {
            state: st_stuck.clone(),
            leave_enabled: true,
        },
        edu,
        0x2000_0000,
        PAGE_SIZE_4K,
    )
    .err()
    .unwrap();
    assert!(st_stuck.borrow().busy_locked);
    assert_eq!(
        st_stuck.borrow().quarantined_spans,
        vec![(
            0x2000_0000,
            PAGE_SIZE_4K,
            QuarantineReason::AttachRollbackFailed
        )]
    );
    assert_eq!(st_stuck.borrow().cmds[0], PCI_CMD_INTX_DISABLE);
}

#[test]
fn pci_msix_capability_parsing_bar_overlap_and_verified_attach_teardown() {
    use cranos_runtime::iommu_domain::{
        DriverMsiSlotTable, MSIX_CTRL_ENABLE, MSIX_CTRL_FUNCTION_MASK, MSIX_ENTRY_MASK_BIT,
        MsiAttachError, PCI_CAP_ID_MSIX, PciInterruptCap, PciMsiConfigIo, PciMsixCapability,
        PciMsixTableIo, attach_and_verify_pci_msix, disable_and_verify_pci_msix,
        parse_pci_interrupt_capability,
    };

    let make_msix_cfg = |table_size_minus1: u16,
                         table_bir: u8,
                         table_off: u32,
                         pba_bir: u8,
                         pba_off: u32,
                         enabled: bool| {
        let mut cfg = [0u8; 256];
        cfg[0..2].copy_from_slice(&0x1AF4u16.to_le_bytes());
        cfg[2..4].copy_from_slice(&0x1042u16.to_le_bytes());
        cfg[6..8].copy_from_slice(&(1u16 << 4).to_le_bytes()); // Cap list
        cfg[0x34] = 0x50;
        cfg[0x50] = PCI_CAP_ID_MSIX;
        cfg[0x51] = 0x00;
        let ctrl = table_size_minus1 | if enabled { MSIX_CTRL_ENABLE } else { 0 };
        cfg[0x52..0x54].copy_from_slice(&ctrl.to_le_bytes());
        cfg[0x54..0x58].copy_from_slice(&(table_off | u32::from(table_bir)).to_le_bytes());
        cfg[0x58..0x5C].copy_from_slice(&(pba_off | u32::from(pba_bir)).to_le_bytes());
        cfg
    };

    // Valid MSI-X (2 entries on BAR1@0x0, PBA on BAR1@0x800).
    let cfg = make_msix_cfg(1, 1, 0x0, 1, 0x800, false);
    let PciInterruptCap::Msix(cap) = parse_pci_interrupt_capability(&cfg).unwrap() else {
        panic!("expected MSI-X capability");
    };
    assert_eq!(cap.cap_offset, 0x50);
    assert_eq!(cap.table_size, 2);
    assert_eq!(cap.table_bytes(), 32);
    assert_eq!(cap.pba_bytes(), 8);
    assert!(cap.overlaps_bar_range(1, 0, 0x1000));
    assert!(cap.overlaps_bar_range(1, 0x800, 8));
    assert!(!cap.overlaps_bar_range(1, 0x20, 0x7E0));
    assert!(!cap.overlaps_bar_range(4, 0, 0x4000));

    // Reject already-enabled MSI-X, invalid BIR, and overlapping table+PBA.
    assert!(parse_pci_interrupt_capability(&make_msix_cfg(1, 1, 0, 1, 0x800, true)).is_err());
    assert!(parse_pci_interrupt_capability(&make_msix_cfg(1, 6, 0, 1, 0x800, false)).is_err());
    assert!(parse_pci_interrupt_capability(&make_msix_cfg(1, 1, 0, 1, 0x10, false)).is_err());

    // Optional MSI-X parser preserves devices without capabilities and extracts MSI-X independently
    // even on dual MSI + MSI-X devices (where `parse_pci_interrupt_capability` selects MSI).
    use cranos_runtime::iommu_domain::parse_pci_msix_capability_optional;
    let mut no_cap_cfg = [0u8; 256];
    no_cap_cfg[0x00..0x02].copy_from_slice(&0x1234u16.to_le_bytes());
    assert_eq!(
        parse_pci_msix_capability_optional(&no_cap_cfg).unwrap(),
        None
    );

    let mut dual_cfg = make_msix_cfg(1, 3, 0x0, 3, 0x800, false);
    // Prepend a 64-bit MSI capability at 0x40 linking to the MSI-X capability at 0x50.
    dual_cfg[0x34] = 0x40;
    dual_cfg[0x40] = PCI_CAP_ID_MSI;
    dual_cfg[0x41] = 0x50;
    dual_cfg[0x42..0x44].copy_from_slice(&MSI_CTRL_64BIT.to_le_bytes());
    assert!(matches!(
        parse_pci_interrupt_capability(&dual_cfg).unwrap(),
        PciInterruptCap::Msi(_)
    ));
    let dual_msix = parse_pci_msix_capability_optional(&dual_cfg)
        .unwrap()
        .expect("dual MSI+MSI-X device must still expose MSI-X layout for BAR guard");
    assert_eq!(dual_msix.table_bir, 3);
    assert!(dual_msix.overlaps_bar_range(3, 0, 0x1000));
    assert!(!dual_msix.overlaps_bar_range(0, 0, 0x20000));

    struct FakeMsixIo {
        cfg: [u8; 256],
        table: [[u32; 4]; 4],
        cleared_slots: Vec<usize>,
        corrupt_data_readback: bool,
        unreadable_entry1_ctrl: bool,
        unreadable_entry0_ctrl: bool,
        ignore_disable: bool,
        ever_cleared_function_mask: bool,
    }
    impl PciMsiConfigIo for FakeMsixIo {
        fn read_cfg16(&mut self, offset: u8) -> u16 {
            let off = usize::from(offset);
            u16::from_le_bytes([self.cfg[off], self.cfg[off + 1]])
        }
        fn read_cfg32(&mut self, offset: u8) -> u32 {
            let off = usize::from(offset);
            u32::from_le_bytes(self.cfg[off..off + 4].try_into().unwrap())
        }
        fn write_cfg16(&mut self, offset: u8, val: u16) {
            if offset == 0x52
                && (val & MSIX_CTRL_ENABLE) != 0
                && (val & MSIX_CTRL_FUNCTION_MASK) == 0
            {
                self.ever_cleared_function_mask = true;
            }
            if self.ignore_disable && offset == 0x52 && (val & MSIX_CTRL_ENABLE) == 0 {
                return;
            }
            let off = usize::from(offset);
            self.cfg[off..off + 2].copy_from_slice(&val.to_le_bytes());
        }
        fn write_cfg32(&mut self, offset: u8, val: u32) {
            let off = usize::from(offset);
            self.cfg[off..off + 4].copy_from_slice(&val.to_le_bytes());
        }
        fn clear_slot_counter(&mut self, slot: usize) {
            self.cleared_slots.push(slot);
        }
    }
    impl PciMsixTableIo for FakeMsixIo {
        fn read_table32(&mut self, entry: u16, dword_index: u8) -> u32 {
            if self.corrupt_data_readback && entry == 0 && dword_index == 2 {
                return 0xDEAD;
            }
            if self.unreadable_entry1_ctrl && entry == 1 && dword_index == 3 {
                return u32::MAX;
            }
            if self.unreadable_entry0_ctrl && entry == 0 && dword_index == 3 {
                return u32::MAX;
            }
            self.table[usize::from(entry)][usize::from(dword_index)]
        }
        fn write_table32(&mut self, entry: u16, dword_index: u8, val: u32) {
            self.table[usize::from(entry)][usize::from(dword_index)] = val;
        }
    }

    // Happy attach + verified disable.
    let mut slots = DriverMsiSlotTable::new();
    let mut io = FakeMsixIo {
        cfg,
        table: [[0; 4]; 4],
        cleared_slots: Vec::new(),
        corrupt_data_readback: false,
        unreadable_entry1_ctrl: false,
        unreadable_entry0_ctrl: false,
        ignore_disable: false,
        ever_cleared_function_mask: false,
    };
    let (slot, vec) =
        attach_and_verify_pci_msix(&mut io, &mut slots, (0, 9, 0), cap, 0, 0x60).unwrap();
    assert_eq!((slot, vec), (0, 0x60));
    assert!(io.ever_cleared_function_mask);
    assert_eq!(io.table[0][0], 0xFEE0_0000);
    assert_eq!(io.table[0][1], 0);
    assert_eq!(io.table[0][2], 0x60);
    assert_eq!(io.table[0][3] & MSIX_ENTRY_MASK_BIT, 0);
    assert_eq!(io.table[1][3] & MSIX_ENTRY_MASK_BIT, MSIX_ENTRY_MASK_BIT);
    assert_eq!(
        io.read_cfg16(0x52) & (MSIX_CTRL_ENABLE | MSIX_CTRL_FUNCTION_MASK),
        MSIX_CTRL_ENABLE
    );
    assert!(disable_and_verify_pci_msix(&mut io, cap));
    assert_eq!(io.read_cfg16(0x52) & MSIX_CTRL_ENABLE, 0);
    assert_ne!(io.table[0][3] & MSIX_ENTRY_MASK_BIT, 0);
    assert!(slots.release(slot, (0, 9, 0)));

    // Readback mismatch under Function Mask NEVER clears Function Mask and releases slot cleanly.
    let mut io_clean_fail = FakeMsixIo {
        cfg,
        table: [[0; 4]; 4],
        cleared_slots: Vec::new(),
        corrupt_data_readback: true,
        unreadable_entry1_ctrl: false,
        unreadable_entry0_ctrl: false,
        ignore_disable: false,
        ever_cleared_function_mask: false,
    };
    let err1 = attach_and_verify_pci_msix(&mut io_clean_fail, &mut slots, (0, 9, 0), cap, 0, 0x60)
        .unwrap_err();
    assert!(matches!(err1, MsiAttachError::FailedClean(_)));
    assert!(!io_clean_fail.ever_cleared_function_mask);
    assert_eq!(slots.active_count(), 0);
    assert_eq!(slots.quarantined_count(), 0);

    // Unreadable secondary entry vector control (`u32::MAX`) must fail verification BEFORE unmasking!
    let mut io_unreadable_sec = FakeMsixIo {
        cfg,
        table: [[0; 4]; 4],
        cleared_slots: Vec::new(),
        corrupt_data_readback: false,
        unreadable_entry1_ctrl: true,
        unreadable_entry0_ctrl: false,
        ignore_disable: false,
        ever_cleared_function_mask: false,
    };
    let err_sec =
        attach_and_verify_pci_msix(&mut io_unreadable_sec, &mut slots, (0, 9, 0), cap, 0, 0x60)
            .unwrap_err();
    assert!(matches!(err_sec, MsiAttachError::FailedClean(_)));
    assert!(!io_unreadable_sec.ever_cleared_function_mask);
    assert_eq!(slots.active_count(), 0);

    // Unreadable entry 0 vector control (`u32::MAX`) on disable must FAIL verification (quarantine!).
    let mut io_unreadable_disable = FakeMsixIo {
        cfg,
        table: [[0; 4]; 4],
        cleared_slots: Vec::new(),
        corrupt_data_readback: false,
        unreadable_entry1_ctrl: false,
        unreadable_entry0_ctrl: true,
        ignore_disable: false,
        ever_cleared_function_mask: false,
    };
    assert!(!disable_and_verify_pci_msix(
        &mut io_unreadable_disable,
        cap
    ));
    let err_u0 = attach_and_verify_pci_msix(
        &mut io_unreadable_disable,
        &mut slots,
        (0, 9, 0),
        cap,
        0,
        0x60,
    )
    .unwrap_err();
    assert!(matches!(err_u0, MsiAttachError::FailedQuarantined(_)));
    assert!(!io_unreadable_disable.ever_cleared_function_mask);
    assert_eq!(slots.quarantined_count(), 1);

    // Readback mismatch + stuck disable quarantines the vector slot permanently without unmasking.
    let mut io_quar = FakeMsixIo {
        cfg,
        table: [[0; 4]; 4],
        cleared_slots: Vec::new(),
        corrupt_data_readback: true,
        unreadable_entry1_ctrl: false,
        unreadable_entry0_ctrl: false,
        ignore_disable: true,
        ever_cleared_function_mask: false,
    };
    let err2 =
        attach_and_verify_pci_msix(&mut io_quar, &mut slots, (0, 10, 0), cap, 0, 0x60).unwrap_err();
    assert!(matches!(err2, MsiAttachError::FailedQuarantined(_)));
    assert!(!io_quar.ever_cleared_function_mask);
    assert_eq!(slots.quarantined_count(), 2);
    let _: PciMsixCapability = cap;
}

#[test]
fn vtd_drhd_and_rmrr_resolve_pcie_bridge_subhierarchies_and_fail_closed() {
    use cranos_runtime::iommu_domain::{
        DmarDeviceScope, DmarDrhd, DmarRmrr, DmarTable, dmar_rmrr_conflicts_bdf_with_bridges,
        select_vtd_drhd_index_for_bdf_with_bridges,
    };

    // Topology:
    // - 00:09.0 PCIe Root Port -> buses 1..=3
    // - 01:00.0 PCIe Switch Downstream Port -> buses 2..=3
    // - 00:0a.0 separate Root Port -> bus 4..=4
    let bridges = |bus: u8, dev: u8, func: u8| match (bus, dev, func) {
        (0, 9, 0) => Some((1, 3)),
        (1, 0, 0) => Some((2, 3)),
        (0, 0xA, 0) => Some((4, 4)),
        _ => None,
    };

    let table = DmarTable {
        len: 136,
        host_addr_width: 48,
        flags: 0,
        intr_remap: false,
        x2apic_opt_out: false,
        drhds: vec![
            DmarDrhd {
                flags: 0,
                include_pci_all: false,
                segment: 0,
                register_base: 0xFED9_0000,
                size_bytes: 4096,
                scopes: vec![
                    DmarDeviceScope {
                        scope_type: 1,
                        enum_id: 0,
                        start_bus: 0,
                        path: vec![(0x03, 0)],
                    },
                    DmarDeviceScope {
                        scope_type: 2, // PCI Sub-hierarchy at 00:09.0 (buses 1..=3)
                        enum_id: 0,
                        start_bus: 0,
                        path: vec![(0x09, 0)],
                    },
                ],
            },
            DmarDrhd {
                flags: 0,
                include_pci_all: false,
                segment: 0,
                register_base: 0xFED9_1000,
                size_bytes: 4096,
                scopes: vec![DmarDeviceScope {
                    scope_type: 1, // Multi-hop endpoint 00:0a.0 -> 04:00.0
                    enum_id: 0,
                    start_bus: 0,
                    path: vec![(0x0A, 0), (0x00, 0)],
                }],
            },
        ],
        rmrrs: vec![DmarRmrr {
            segment: 0,
            base_addr: 0x1000_0000,
            limit_addr: 0x1000_FFFF,
            scopes: vec![DmarDeviceScope {
                scope_type: 2, // Nested sub-hierarchy 00:09.0 -> 01:00.0 (buses 2..=3)
                enum_id: 0,
                start_bus: 0,
                path: vec![(0x09, 0), (0x00, 0)],
            }],
        }],
        other_structures: 0,
    };

    // Bus 0 endpoint resolves to DRHD 0 and is NOT blocked by buses 2..=3 RMRR.
    assert_eq!(
        select_vtd_drhd_index_for_bdf_with_bridges(&table, 0, 3, 0, bridges).unwrap(),
        0
    );
    // Bus 1 endpoint behind 00:09.0 resolves to DRHD 0 and is outside buses 2..=3 RMRR.
    assert_eq!(
        select_vtd_drhd_index_for_bdf_with_bridges(&table, 1, 0, 0, bridges).unwrap(),
        0
    );
    assert!(!dmar_rmrr_conflicts_bdf_with_bridges(
        &table, 1, 0, 0, bridges
    ));
    // Bus 2 endpoint behind nested switch IS blocked by RMRR.
    assert!(dmar_rmrr_conflicts_bdf_with_bridges(
        &table, 2, 0, 0, bridges
    ));
    assert!(select_vtd_drhd_index_for_bdf_with_bridges(&table, 2, 0, 0, bridges).is_err());
    // Bus 4 multi-hop endpoint resolves to DRHD 1.
    assert_eq!(
        select_vtd_drhd_index_for_bdf_with_bridges(&table, 4, 0, 0, bridges).unwrap(),
        1
    );
    // Uncovered bus 5 fails closed.
    assert!(select_vtd_drhd_index_for_bdf_with_bridges(&table, 5, 0, 0, bridges).is_err());
    // Missing bridge config fails closed for bus >= 1 (does not guess).
    assert!(select_vtd_drhd_index_for_bdf_with_bridges(&table, 1, 0, 0, |_, _, _| None).is_err());
    // Invalid/inverted bridge window (subordinate < secondary) fails closed.
    let bad_bridge = |b: u8, d: u8, f: u8| {
        if (b, d, f) == (0, 9, 0) {
            Some((3, 1))
        } else {
            None
        }
    };
    assert!(select_vtd_drhd_index_for_bdf_with_bridges(&table, 1, 0, 0, bad_bridge).is_err());

    // AMD-Vi IO_PAGE_FAULT matching: bare metal requires exact 16-bit devid; hypervisor quirk
    // accepts QEMU's `as->devfn` truncation only for `bus >= 1`, `code == 0x02`, and exact `devfn`.
    use cranos_runtime::iommu_domain::is_io_page_fault_for_device;
    let exact_bus1 = [0x0100, 0x200A_0000, 0x20000, 0];
    let qemu_truncated_bus1 = [0x0000, 0x200A_0000, 0, 0];
    let wrong_devfn = [0x0048, 0x200A_0000, 0, 0];
    let non_iopf = [0x0000, 0x3000_0000, 0, 0];
    assert!(is_io_page_fault_for_device(exact_bus1, 0x0100, false));
    assert!(!is_io_page_fault_for_device(
        qemu_truncated_bus1,
        0x0100,
        false
    ));
    assert!(is_io_page_fault_for_device(
        qemu_truncated_bus1,
        0x0100,
        true
    ));
    assert!(!is_io_page_fault_for_device(wrong_devfn, 0x0100, true));
    assert!(!is_io_page_fault_for_device(non_iopf, 0x0100, true));
}

#[test]
fn hardware_watchdog_i6300esb_is_refused_for_ring3_pci_isolation() {
    let wdt = PciDeviceTarget {
        bus: 0,
        dev: 8,
        func: 0,
        vendor: 0x8086,
        device: 0x25AB,
        class_code: 0x08,
        subclass: 0x80,
        prog_if: 0x00,
        flr_supported: false,
    };
    let err = validate_driver_pci_target(wdt, &[]).unwrap_err();
    assert!(err.contains("watchdog"), "unexpected error: {err}");
}
