use std::cell::RefCell;
use std::rc::Rc;

use cranos_runtime::iommu_domain::{
    FlrResult, IommuEventLog, IommuHardware, IsolationSession, MAX_IOPT_BYTES, PAGE_SIZE_2M,
    PCI_CMD_BUS_MASTER, PCI_CMD_INTX_DISABLE, PCI_CMD_IO_SPACE, PCI_CMD_MEM_SPACE, PciFuncInfo,
    QuarantineReason, RamDisposition, TeardownReset, isolated_v1_dte, leaf_2m_pde,
    passthrough_dte, quiesce_pci_command, validate_guest_span,
};

#[derive(Clone, Debug, PartialEq, Eq)]
enum Event {
    Quiesce(u8),
    ProgramEnable(u64, usize),
    Flush(Vec<u16>),
    FlrSilenced(u8),
    PassthroughDtes(Vec<u16>),
    ClearIoPt,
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
        self.state.borrow_mut().events.push(Event::PassthroughDtes(devids.to_vec()));
    }

    fn read_event_log(&self) -> IommuEventLog {
        self.state.borrow().event_log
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
        st.events.push(Event::QuarantineRam(guest_hpa, guest_bytes, reason));
    }

    fn release_busy_lock(&mut self) {
        let mut st = self.state.borrow_mut();
        st.busy_locked = false;
        st.events.push(Event::ReleaseLock);
    }
}

fn rtx2070_slot_funcs() -> Vec<PciFuncInfo> {
    vec![
        PciFuncInfo { bus: 7, dev: 0, func: 0, vendor: 0x10de, device: 0x1f14, flr_supported: true },
        PciFuncInfo { bus: 7, dev: 0, func: 1, vendor: 0x10de, device: 0x10f9, flr_supported: true },
        PciFuncInfo { bus: 7, dev: 0, func: 2, vendor: 0x10de, device: 0x1ada, flr_supported: true },
        PciFuncInfo { bus: 7, dev: 0, func: 3, vendor: 0x10de, device: 0x1adb, flr_supported: false },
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
    for f in 0..4 {
        assert_eq!(st.cmds[f], host_cmd());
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
    assert!(st.enabled, "AMD-Vi must remain enabled when rollback flush fails");
    assert!(st.busy_locked, "domain lock must remain poisoned until reboot");
    assert!(!st.events.contains(&Event::ClearIoPt));
    assert!(!st.events.contains(&Event::RestoreIommu));
    assert!(!st.events.contains(&Event::ReleaseLock));
    assert_eq!(
        st.quarantined_spans,
        vec![(0x1_0000_0000, 256 << 20, QuarantineReason::AttachRollbackFailed)]
    );
    for f in 0..4 {
        assert_eq!(st.cmds[f], PCI_CMD_INTX_DISABLE);
    }
    drop(st);
    assert!(FakeHw::acquire(state).is_err(), "poisoned domain must reject reuse");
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
    assert!(!st.events.iter().any(|e| matches!(e, Event::ProgramEnable(_, _))));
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
    assert!(st.enabled, "AMD-Vi must stay enabled after failed DMA drain");
    assert!(st.busy_locked, "domain lock must remain held to block reuse");
    assert!(
        !st.events.iter().any(|e| matches!(e, Event::PassthroughDtes(_))),
        "failed DMA drain must never restore passthrough DTEs"
    );
    assert!(!st.events.contains(&Event::ClearIoPt));
    assert!(!st.events.contains(&Event::RestoreIommu));
    assert!(!st.events.contains(&Event::ReleaseLock));
    assert_eq!(
        st.quarantined_spans,
        vec![(0x2_0000_0000, 512 << 20, QuarantineReason::TeardownQuiesceFailed)]
    );
    for f in 0..4 {
        assert_eq!(st.cmds[f], PCI_CMD_INTX_DISABLE);
    }
    drop(st);
    assert!(FakeHw::acquire(state).is_err(), "quarantined domain must prevent reuse");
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
    assert_eq!(summary.quarantine_reason, Some(QuarantineReason::TeardownFlrFailed));
    assert_eq!(outcome.flr_outcomes.len(), 3);
    assert_eq!(outcome.flr_outcomes[2].func.func, 2);
    assert!(outcome.flr_outcomes[2].result.is_err());

    let st = state.borrow();
    assert!(st.enabled);
    assert!(st.busy_locked);
    assert!(!st.events.iter().any(|e| matches!(e, Event::PassthroughDtes(_))));
    assert!(!st.events.contains(&Event::ClearIoPt));
    assert!(!st.events.contains(&Event::RestoreIommu));
    assert!(!st.events.contains(&Event::ReleaseLock));
    assert_eq!(
        st.quarantined_spans,
        vec![(0x2_0000_0000, 256 << 20, QuarantineReason::TeardownFlrFailed)]
    );
    for f in 0..4 {
        assert_eq!(st.cmds[f], PCI_CMD_INTX_DISABLE);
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
    assert_eq!(outcome.summary.quarantine_reason, Some(QuarantineReason::DetachWaitTimedOut));

    let st = state.borrow();
    assert!(st.enabled, "AMD-Vi must stay enabled if detach COMPLETION_WAIT times out");
    assert!(st.busy_locked, "lock must stay held if detach COMPLETION_WAIT times out");
    assert!(!st.events.contains(&Event::ClearIoPt));
    assert!(!st.events.contains(&Event::RestoreIommu));
    assert!(!st.events.contains(&Event::ReleaseLock));
    assert_eq!(
        st.quarantined_spans,
        vec![(0x3_0000_0000, 128 << 20, QuarantineReason::DetachWaitTimedOut)]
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
    assert!(!state.borrow().events.iter().any(|e| matches!(e, Event::FlrSilenced(_))));
}

#[test]
fn span_validation_and_descriptor_encodings_support_up_to_16gib() {
    assert_eq!(validate_guest_span(0x1_0000_0000, PAGE_SIZE_2M).unwrap(), 1);
    assert_eq!(validate_guest_span(0x1_0000_0000, MAX_IOPT_BYTES).unwrap(), 8192);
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
