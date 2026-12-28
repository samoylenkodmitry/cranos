#![forbid(unsafe_code)]

use core::cell::Cell;

use cranos_runtime::net_irq::{
    ArmOutcome, Ax200IrqGate, Ax200Lifecycle, IrqMode, NicIrqOps, NicIrqState, PciMsiInfo,
};
use cranos_runtime::wifi::controller::{WifiController, WifiHardware, WifiRxEvent};
use cranos_runtime::wifi::frame::AssocLinkConfig;
use cranos_runtime::wifi::init::{
    ALIVE_TIMEOUT_NS, FirmwareStep, INIT_COMPLETE_TIMEOUT_NS, SW_RESET_DELAY_NS, WifiInitOps,
    WifiInitOutcome, WifiInitScheduler,
};
use cranos_runtime::wifi::profile::WifiProfile;
use cranos_runtime::wifi::s3::{
    WifiS3Phase, WifiS3ReconnectPlan, WifiS3ResumeDecision, WifiS3State,
};

fn sample_msi(vector: u8, apic_id: u32) -> PciMsiInfo {
    PciMsiInfo {
        cap_offset: 0x50,
        is_64bit: true,
        per_vector_masking: false,
        vector,
        dest_apic_id: apic_id,
    }
}

struct MockNicOps {
    masked: Cell<bool>,
    pending_rx: Cell<bool>,
    hw_cause: Cell<bool>,
    mask_calls: Cell<u32>,
    unmask_calls: Cell<u32>,
    clear_calls: Cell<u32>,
}

impl MockNicOps {
    fn new() -> Self {
        Self {
            masked: Cell::new(true),
            pending_rx: Cell::new(false),
            hw_cause: Cell::new(false),
            mask_calls: Cell::new(0),
            unmask_calls: Cell::new(0),
            clear_calls: Cell::new(0),
        }
    }
}

impl NicIrqOps for MockNicOps {
    fn clear_hw_irq_status(&self) {
        self.clear_calls.set(self.clear_calls.get() + 1);
    }

    fn mask_hw_rx_irq(&self) {
        self.masked.set(true);
        self.mask_calls.set(self.mask_calls.get() + 1);
    }

    fn unmask_hw_rx_irq_and_flush(&self) {
        self.masked.set(false);
        self.unmask_calls.set(self.unmask_calls.get() + 1);
    }

    fn has_pending_rx_descriptor(&self) -> bool {
        self.pending_rx.get()
    }

    fn mask_and_check_rx_irq_cause(&self) -> bool {
        self.mask_hw_rx_irq();
        self.clear_hw_irq_status();
        self.hw_cause.get() || self.pending_rx.get()
    }
}

struct MockWifiHw {
    mac: [u8; 6],
    scan_starts: u32,
}

impl MockWifiHw {
    fn new() -> Self {
        Self {
            mac: [0x02, 0xAA, 0xBB, 0xCC, 0xDD, 0x01],
            scan_starts: 0,
        }
    }
}

impl WifiHardware for MockWifiHw {
    fn mac(&self) -> [u8; 6] {
        self.mac
    }

    fn start_scan(&mut self, _channels: &[u8]) -> Result<(), String> {
        self.scan_starts += 1;
        Ok(())
    }

    fn tune_and_prepare_bss(
        &mut self,
        _bssid: [u8; 6],
        _channel: u8,
        _freq_mhz: u16,
        _beacon_interval: u16,
    ) -> Result<(), String> {
        Ok(())
    }

    fn configure_associated(
        &mut self,
        _bssid: [u8; 6],
        _aid: u16,
        _beacon_interval: u16,
        _link: AssocLinkConfig,
    ) -> Result<(), String> {
        Ok(())
    }

    fn send_mgmt(&mut self, _frame: &[u8]) -> Result<(), String> {
        Ok(())
    }

    fn send_eapol(
        &mut self,
        _dst_mac: [u8; 6],
        _payload: &[u8],
        _protected: bool,
    ) -> Result<(), String> {
        Ok(())
    }

    fn send_eth_frame(&mut self, _eth_frame: &[u8], _protected: bool) -> bool {
        true
    }

    fn install_pairwise_key(&mut self, _tk: [u8; 16]) -> Result<(), String> {
        Ok(())
    }

    fn install_group_key(
        &mut self,
        _key_id: u8,
        _gtk: [u8; 16],
        _rsc: [u8; 6],
    ) -> Result<(), String> {
        Ok(())
    }

    fn clear_keys(&mut self) {}
    fn teardown_bss(&mut self) {}
    fn has_active_bss(&self) -> bool {
        false
    }
    fn is_ptk_installed(&self) -> bool {
        false
    }
    fn is_gtk_installed(&self) -> bool {
        false
    }
    fn poll_events(&mut self, _out: &mut Vec<WifiRxEvent>) {}
}

struct MockAx200InitOps<'a> {
    fw_slices_left: u8,
    alive_polls_left: u8,
    init_polls_left: u8,
    msi_on_ready: Option<PciMsiInfo>,
    gate: &'a mut Ax200IrqGate,
    irq_ops: &'a MockNicOps,
    failed: Option<String>,
}

impl WifiInitOps for MockAx200InitOps<'_> {
    fn step_firmware(&mut self, _volumes_ready: bool) -> FirmwareStep {
        if self.fw_slices_left > 0 {
            self.fw_slices_left -= 1;
            FirmwareStep::More
        } else {
            FirmwareStep::Ready
        }
    }

    fn request_hw_ready(&mut self) {}

    fn poll_hw_ready(&mut self) -> bool {
        true
    }

    fn disable_link_pwr_mgmt(&mut self) {}
    fn request_prepare(&mut self) {}

    fn start_sw_reset(&mut self) -> Result<(), String> {
        Ok(())
    }

    fn start_firmware_load(&mut self) -> Result<(), String> {
        self.gate.begin_firmware_load(self.irq_ops);
        Ok(())
    }

    fn poll_alive(&mut self) -> Result<bool, String> {
        if self.alive_polls_left > 0 {
            self.alive_polls_left -= 1;
            Ok(false)
        } else {
            Ok(true)
        }
    }

    fn alive_timeout_error(&mut self) -> String {
        String::from("timeout")
    }

    fn send_init_cmds(&mut self) -> Result<(), String> {
        Ok(())
    }

    fn poll_init_complete(&mut self) -> Result<bool, String> {
        if self.init_polls_left > 0 {
            self.init_polls_left -= 1;
            Ok(false)
        } else {
            Ok(true)
        }
    }

    fn finish_mvm(&mut self) -> Result<(), String> {
        self.gate.on_firmware_ready(self.msi_on_ready, self.irq_ops);
        Ok(())
    }

    fn on_failed(&mut self, err: String) {
        self.failed = Some(err);
    }
}

#[test]
fn wifi_s3_preserves_ephemeral_and_saved_profiles_across_repeated_cycles() {
    let mut s3 = WifiS3State::new();
    assert_eq!(s3.phase(), WifiS3Phase::Running);
    assert_eq!(s3.counts(), (0, 0, 0));

    // Cold boot ready with saved auto-connect profiles.
    assert_eq!(
        s3.on_init_ready(true),
        WifiS3ReconnectPlan::SavedAutoConnect
    );
    assert_eq!(s3.counts(), (0, 0, 0));

    // Cycle 1: user connected to an unsaved / auto_connect=false WPA2-PSK session.
    let secret_pass = "UltraSecretPassphrase!42";
    let ephemeral = WifiProfile::from_passphrase("CoffeeShop5G", secret_pass, false).unwrap();
    s3.on_suspend(true, false, Some(ephemeral.clone()), false);
    assert!(s3.is_suspended());
    assert!(s3.has_resume_profile());
    assert_eq!(s3.resume_profile_ssid(), Some("CoffeeShop5G"));

    // Debug output must never leak the raw passphrase or PSK bytes.
    let dbg = format!("{s3:?}");
    assert!(dbg.contains("CoffeeShop5G"), "{dbg}");
    assert!(dbg.contains("[REDACTED]"), "{dbg}");
    assert!(!dbg.contains(secret_pass), "passphrase leaked: {dbg}");

    assert_eq!(
        s3.begin_resume(false),
        WifiS3ResumeDecision::StartNonBlockingInit
    );
    assert!(s3.is_resuming());
    assert_eq!(
        s3.on_init_ready(false),
        WifiS3ReconnectPlan::DirectProfile(ephemeral)
    );
    assert_eq!(s3.phase(), WifiS3Phase::Running);
    assert!(!s3.has_resume_profile());
    assert_eq!(s3.counts(), (1, 1, 1));

    // Cycle 2: user disconnected before sleep, but saved auto_connect profiles exist.
    s3.on_suspend(true, false, None, false);
    assert_eq!(
        s3.begin_resume(false),
        WifiS3ResumeDecision::StartNonBlockingInit
    );
    assert_eq!(
        s3.on_init_ready(true),
        WifiS3ReconnectPlan::SavedAutoConnect
    );
    assert_eq!(s3.counts(), (2, 2, 2));

    // Cycle 3: user disconnected and no saved auto_connect profiles exist -> stay idle.
    s3.on_suspend(true, false, None, false);
    assert_eq!(
        s3.begin_resume(false),
        WifiS3ResumeDecision::StartNonBlockingInit
    );
    assert_eq!(s3.on_init_ready(false), WifiS3ReconnectPlan::None);
    assert_eq!(s3.counts(), (3, 3, 3));
}

#[test]
fn wifi_s3_suspend_during_resuming_double_suspend_and_recovery() {
    let mut s3 = WifiS3State::new();
    let office =
        WifiProfile::from_passphrase("OfficeNet", "correcthorsebatterystaple", true).unwrap();

    // Spurious resume while Running must fail closed.
    assert_eq!(
        s3.begin_resume(false),
        WifiS3ResumeDecision::SkipNoPriorHardware
    );

    // Suspend while connected, verify idempotent double suspend preserves profile & count.
    s3.on_suspend(true, false, Some(office.clone()), false);
    s3.on_suspend(false, false, None, false);
    assert_eq!(s3.counts(), (1, 0, 0));
    assert_eq!(s3.resume_profile_ssid(), Some("OfficeNet"));

    // Start async resume, then re-enter S3 BEFORE firmware finishes loading (rapid lid close).
    assert_eq!(
        s3.begin_resume(false),
        WifiS3ResumeDecision::StartNonBlockingInit
    );
    assert!(s3.is_resuming());
    s3.on_suspend(true, false, None, false);
    assert!(s3.is_suspended());
    assert_eq!(s3.counts(), (2, 1, 0));
    assert_eq!(s3.resume_profile_ssid(), Some("OfficeNet"));

    // Second wake finishes async bring-up and still reconnects to OfficeNet.
    assert_eq!(
        s3.begin_resume(false),
        WifiS3ResumeDecision::StartNonBlockingInit
    );
    assert_eq!(
        s3.on_init_ready(false),
        WifiS3ReconnectPlan::DirectProfile(office)
    );
    assert_eq!(s3.counts(), (2, 2, 1));

    // Failed resume leaves phase Running without blocking a subsequent S3 cycle.
    s3.on_suspend(true, false, None, true);
    assert_eq!(
        s3.begin_resume(false),
        WifiS3ResumeDecision::StartNonBlockingInit
    );
    s3.on_resume_failed();
    assert_eq!(s3.phase(), WifiS3Phase::Running);

    s3.on_suspend(true, false, None, true);
    assert_eq!(
        s3.begin_resume(false),
        WifiS3ResumeDecision::StartNonBlockingInit
    );
    assert_eq!(
        s3.on_init_ready(false),
        WifiS3ReconnectPlan::SavedAutoConnect
    );
    assert_eq!(s3.counts(), (4, 4, 2));

    // Reboot shutdown scrubs any staged profile.
    let secret = WifiProfile::from_passphrase("TempNet", "12345678", false).unwrap();
    s3.on_suspend(true, false, Some(secret), false);
    assert!(s3.has_resume_profile());
    s3.on_reboot_shutdown();
    assert!(!s3.has_resume_profile());
    assert_eq!(s3.phase(), WifiS3Phase::Running);
}

#[test]
fn wifi_s3_airgap_and_no_hardware_fail_closed() {
    // Host with no Wi-Fi hardware (e.g. wired-only desktop or QEMU e1000).
    let mut no_hw = WifiS3State::new();
    for cycle in 1..=3 {
        no_hw.on_suspend(false, false, None, false);
        assert_eq!(
            no_hw.begin_resume(false),
            WifiS3ResumeDecision::SkipNoPriorHardware
        );
        assert_eq!(no_hw.phase(), WifiS3Phase::Running);
        assert_eq!(no_hw.counts(), (cycle, 0, 0));
    }

    // Airgap mode active at suspend.
    let mut airgap = WifiS3State::new();
    let prof = WifiProfile::open("ShouldBeScrubbed", true).unwrap();
    airgap.on_suspend(true, true, Some(prof), true);
    assert!(!airgap.has_resume_profile());
    assert_eq!(airgap.begin_resume(true), WifiS3ResumeDecision::SkipAirgap);
    assert_eq!(airgap.phase(), WifiS3Phase::Running);
    assert_eq!(airgap.counts(), (1, 0, 0));

    // Airgap enabled between suspend and resume.
    let mut late_airgap = WifiS3State::new();
    let prof2 = WifiProfile::open("GuestNet", false).unwrap();
    late_airgap.on_suspend(true, false, Some(prof2), false);
    assert_eq!(
        late_airgap.begin_resume(true),
        WifiS3ResumeDecision::SkipAirgap
    );
    assert!(!late_airgap.has_resume_profile());
    assert_eq!(late_airgap.counts(), (1, 0, 0));
}

fn drive_nonblocking_ax200_init(
    gate: &mut Ax200IrqGate,
    irq_ops: &MockNicOps,
    msi_on_ready: Option<PciMsiInfo>,
) {
    let mut sched = WifiInitScheduler::new();
    let mut ops = MockAx200InitOps {
        fw_slices_left: 2,
        alive_polls_left: 2,
        init_polls_left: 2,
        msi_on_ready,
        gate,
        irq_ops,
        failed: None,
    };
    let mut now = 1_000_000u64;
    let mut steps = 0u32;
    loop {
        steps += 1;
        assert!(steps < 64, "scheduler did not converge");
        let out = sched.step(now, true, &mut ops);
        match out {
            WifiInitOutcome::Done { ready } => {
                assert!(ready, "init failed: {:?}", ops.failed);
                break;
            }
            WifiInitOutcome::Progressed => {
                // During firmware loading, MSI must NEVER be armable.
                assert_eq!(ops.gate.arm_for_idle(ops.irq_ops), ArmOutcome::NotCapable);
                assert_eq!(ops.gate.stats().mode, IrqMode::None);
                now += 1_000_000;
            }
            WifiInitOutcome::Waiting {
                earliest_deadline_ns,
            } => {
                assert_eq!(ops.gate.arm_for_idle(ops.irq_ops), ArmOutcome::NotCapable);
                assert_eq!(ops.gate.stats().mode, IrqMode::None);
                if sched.stage_name() == "sw_reset_wait" {
                    now = earliest_deadline_ns
                        .unwrap_or(now + SW_RESET_DELAY_NS)
                        .max(now + SW_RESET_DELAY_NS);
                } else {
                    // Advance within ALIVE / INIT_COMPLETE timeouts.
                    now += (ALIVE_TIMEOUT_NS.min(INIT_COMPLETE_TIMEOUT_NS)) / 1000;
                }
            }
        }
    }
}

#[test]
fn wifi_s3_end_to_end_scheduler_controller_and_ax200_irq_gate_multicycle() {
    let irq_ops = MockNicOps::new();
    let mut gate = Ax200IrqGate::new();
    let mut s3 = WifiS3State::new();

    // Cold boot bring-up with MSI enabled.
    drive_nonblocking_ax200_init(&mut gate, &irq_ops, Some(sample_msi(0x43, 0)));
    assert_eq!(gate.lifecycle(), Ax200Lifecycle::Ready);
    assert!(gate.is_ready_for_msi());
    assert!(!gate.is_armed());
    assert!(irq_ops.masked.get());
    assert_eq!(s3.on_init_ready(false), WifiS3ReconnectPlan::None);

    // Connect controller to a WPA2-PSK network and verify target_profile() tracks it.
    let mut ctrl = WifiController::new(MockWifiHw::new());
    let home = WifiProfile::from_passphrase("HomeAx200", "SuperSecretWifi99", false).unwrap();
    ctrl.connect(home.clone(), [0x5Au8; 32], 10_000_000);
    assert_eq!(ctrl.target_profile(), Some(&home));
    assert_eq!(ctrl.hw().scan_starts, 1);

    // Idle sleep & RX MSI wake before S3.
    assert_eq!(gate.arm_for_idle(&irq_ops), ArmOutcome::ArmedForIdle);
    assert!(!irq_ops.masked.get());
    assert!(gate.disarm_on_wake(&irq_ops, true));
    assert!(irq_ops.masked.get());
    assert_eq!(gate.stats().wakes, 1);

    // --- S3 Cycle 1: MSI restored + active profile reconnected ---
    s3.on_suspend(true, false, ctrl.target_profile().cloned(), false);
    gate.on_suspend(&irq_ops);
    gate.on_reset(&irq_ops);
    assert_eq!(gate.lifecycle(), Ax200Lifecycle::Uninitialized);
    assert_eq!(gate.stats().mode, IrqMode::None);
    assert_eq!(gate.arm_for_idle(&irq_ops), ArmOutcome::NotCapable);

    assert_eq!(
        s3.begin_resume(false),
        WifiS3ResumeDecision::StartNonBlockingInit
    );
    drive_nonblocking_ax200_init(&mut gate, &irq_ops, Some(sample_msi(0x43, 0)));
    assert_eq!(gate.lifecycle(), Ax200Lifecycle::Ready);
    assert_eq!(gate.stats().mode, IrqMode::Msi);
    assert!(irq_ops.masked.get());
    assert!(!gate.is_armed());

    let plan = s3.on_init_ready(false);
    assert_eq!(plan, WifiS3ReconnectPlan::DirectProfile(home.clone()));
    let mut resumed_ctrl = WifiController::new(MockWifiHw::new());
    if let WifiS3ReconnectPlan::DirectProfile(p) = plan {
        resumed_ctrl.connect(p, [0x7Bu8; 32], 20_000_000);
    }
    assert_eq!(resumed_ctrl.target_profile(), Some(&home));
    assert_eq!(resumed_ctrl.hw().scan_starts, 1);

    // Post-S3 MSI idle sleep & wake must work cleanly.
    assert_eq!(gate.arm_for_idle(&irq_ops), ArmOutcome::ArmedForIdle);
    assert!(gate.disarm_on_wake(&irq_ops, true));
    assert!(irq_ops.masked.get());
    assert_eq!(gate.stats().wakes, 2);

    // --- S3 Cycle 2: RF-kill engaged on wake, then released ---
    s3.on_suspend(true, false, resumed_ctrl.target_profile().cloned(), false);
    gate.on_suspend(&irq_ops);
    gate.on_reset(&irq_ops);
    assert_eq!(
        s3.begin_resume(false),
        WifiS3ResumeDecision::StartNonBlockingInit
    );
    drive_nonblocking_ax200_init(&mut gate, &irq_ops, Some(sample_msi(0x43, 0)));
    gate.on_rfkill_changed(true, &irq_ops);
    assert_eq!(gate.lifecycle(), Ax200Lifecycle::RfKillBlocked);
    assert_eq!(gate.stats().mode, IrqMode::None);
    assert_eq!(gate.arm_for_idle(&irq_ops), ArmOutcome::NotCapable);

    gate.on_rfkill_changed(false, &irq_ops);
    assert_eq!(gate.lifecycle(), Ax200Lifecycle::Ready);
    assert_eq!(gate.stats().mode, IrqMode::Msi);
    assert!(irq_ops.masked.get());
    assert_eq!(gate.arm_for_idle(&irq_ops), ArmOutcome::ArmedForIdle);
    assert!(gate.disarm_on_wake(&irq_ops, true));
    assert_eq!(
        s3.on_init_ready(false),
        WifiS3ReconnectPlan::DirectProfile(home)
    );

    // --- S3 Cycle 3: MSI unavailable on wake -> clean polling fallback ---
    s3.on_suspend(true, false, None, false);
    gate.on_suspend(&irq_ops);
    gate.on_reset(&irq_ops);
    assert_eq!(
        s3.begin_resume(false),
        WifiS3ResumeDecision::StartNonBlockingInit
    );
    drive_nonblocking_ax200_init(&mut gate, &irq_ops, None);
    assert_eq!(gate.lifecycle(), Ax200Lifecycle::Ready);
    assert_eq!(gate.stats().mode, IrqMode::None);
    assert!(!gate.is_ready_for_msi());
    assert_eq!(gate.arm_for_idle(&irq_ops), ArmOutcome::NotCapable);
    assert_eq!(s3.on_init_ready(false), WifiS3ReconnectPlan::None);
    assert_eq!(s3.counts(), (3, 3, 3));
}

#[test]
fn wired_and_wifi_shared_vector_s3_msi_multicycle_invariants() {
    let wired_ops = MockNicOps::new();
    let wifi_ops = MockNicOps::new();
    let mut wired = NicIrqState::with_msi(sample_msi(0x43, 0));
    let mut wifi = Ax200IrqGate::new();
    wifi.on_firmware_ready(Some(sample_msi(0x43, 0)), &wifi_ops);

    // Cycle 1: suspend even if wired & Wi-Fi happened to be armed right before S3.
    assert_eq!(wired.arm_for_idle(&wired_ops), ArmOutcome::ArmedForIdle);
    assert_eq!(wifi.arm_for_idle(&wifi_ops), ArmOutcome::ArmedForIdle);
    assert!(!wired_ops.masked.get());
    assert!(!wifi_ops.masked.get());

    wired.on_suspend(&wired_ops);
    wifi.on_suspend(&wifi_ops);
    wifi.on_reset(&wifi_ops);
    assert!(!wired.is_armed());
    assert!(!wifi.is_armed());
    assert!(wired_ops.masked.get());
    assert!(wifi_ops.masked.get());

    // Wired resumes synchronously BEFORE Wi-Fi finishes async firmware reload.
    wired.on_resume(Some(sample_msi(0x43, 0)), &wired_ops);
    assert!(wired.is_msi_enabled());
    assert!(!wired.is_armed());
    assert!(wired_ops.masked.get());
    assert_eq!(wifi.stats().mode, IrqMode::None);

    // Wired MSI works immediately even while Wi-Fi is still loading firmware.
    wifi.begin_firmware_load(&wifi_ops);
    assert_eq!(wired.arm_for_idle(&wired_ops), ArmOutcome::ArmedForIdle);
    assert_eq!(wifi.arm_for_idle(&wifi_ops), ArmOutcome::NotCapable);
    wired_ops.hw_cause.set(true);
    assert!(wired.disarm_on_shared_wake(&wired_ops, true));
    assert!(!wifi.disarm_on_wake(&wifi_ops, false));
    wired_ops.hw_cause.set(false);
    assert_eq!(wired.stats().wakes, 1);
    assert_eq!(wifi.stats().wakes, 0);

    // Wi-Fi finishes async bring-up and re-enables MSI on the shared vector.
    wifi.on_firmware_ready(Some(sample_msi(0x43, 0)), &wifi_ops);
    assert!(wifi.is_ready_for_msi());
    assert!(wifi_ops.masked.get());

    // Both arm together; only Wi-Fi raises an RX interrupt -> shared wake attributes only to Wi-Fi.
    assert_eq!(wired.arm_for_idle(&wired_ops), ArmOutcome::ArmedForIdle);
    assert_eq!(wifi.arm_for_idle(&wifi_ops), ArmOutcome::ArmedForIdle);
    assert!(!wired.disarm_on_shared_wake(&wired_ops, true));
    assert!(wifi.disarm_on_wake(&wifi_ops, true));
    assert_eq!(wired.stats().wakes, 1);
    assert_eq!(wifi.stats().wakes, 1);
    assert!(wired_ops.masked.get());
    assert!(wifi_ops.masked.get());

    // Cycle 2: wired NIC falls back to polling (None), Wi-Fi keeps MSI.
    wired.on_suspend(&wired_ops);
    wifi.on_suspend(&wifi_ops);
    wifi.on_reset(&wifi_ops);
    wired.on_resume(None, &wired_ops);
    wifi.on_firmware_ready(Some(sample_msi(0x43, 0)), &wifi_ops);
    assert!(!wired.is_msi_enabled());
    assert_eq!(wired.arm_for_idle(&wired_ops), ArmOutcome::NotCapable);
    assert_eq!(wifi.arm_for_idle(&wifi_ops), ArmOutcome::ArmedForIdle);
    assert!(wifi.disarm_on_wake(&wifi_ops, true));
    assert_eq!(wifi.stats().wakes, 2);

    // Cycle 3: wired NIC recovers MSI on a new BSP APIC ID; both arm & wake cleanly.
    wired.on_suspend(&wired_ops);
    wifi.on_suspend(&wifi_ops);
    wifi.on_reset(&wifi_ops);
    wired.on_resume(Some(sample_msi(0x43, 2)), &wired_ops);
    wifi.on_firmware_ready(Some(sample_msi(0x43, 2)), &wifi_ops);
    assert_eq!(wired.stats().mode, IrqMode::Msi);
    assert_eq!(wifi.stats().mode, IrqMode::Msi);
    assert_eq!(wired.arm_for_idle(&wired_ops), ArmOutcome::ArmedForIdle);
    assert_eq!(wifi.arm_for_idle(&wifi_ops), ArmOutcome::ArmedForIdle);
    wired_ops.pending_rx.set(true);
    assert!(wired.disarm_on_shared_wake(&wired_ops, true));
    assert!(!wifi.disarm_on_wake(&wifi_ops, false));
    wired_ops.pending_rx.set(false);
    assert_eq!(wired.stats().wakes, 2);
    assert_eq!(wifi.stats().wakes, 2);
}
