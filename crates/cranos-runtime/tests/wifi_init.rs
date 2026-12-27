use cranos_runtime::wifi::init::{
    ALIVE_TIMEOUT_NS, FirmwareStep, HW_READY_TIMEOUT_NS, INIT_COMPLETE_TIMEOUT_NS,
    PREPARE_ATTEMPT_TIMEOUT_NS, PREPARE_MAX_ATTEMPTS, PREPARE_PWR_MGMT_DELAY_NS,
    PREPARE_RETRY_DELAY_NS, SW_RESET_DELAY_NS, WifiInitOps, WifiInitOutcome, WifiInitScheduler,
};

struct MockWifi {
    now_ns: u64,
    fw_chunks_left: usize,
    fw_deferred_until_volumes: bool,
    fw_missing_always: bool,
    hw_ready_at_ns: Option<u64>,
    alive_at_ns: Option<u64>,
    init_complete_at_ns: Option<u64>,
    sw_reset_err: Option<&'static str>,
    fw_load_err: Option<&'static str>,
    init_cmds_err: Option<&'static str>,
    finish_mvm_err: Option<&'static str>,
    events: Vec<&'static str>,
    firmware_probes: usize,
    prepare_requests: usize,
    hw_ready_requests: usize,
    failed: Vec<String>,
}

impl Default for MockWifi {
    fn default() -> Self {
        Self {
            now_ns: 0,
            fw_chunks_left: 0,
            fw_deferred_until_volumes: false,
            fw_missing_always: false,
            hw_ready_at_ns: Some(0),
            alive_at_ns: Some(0),
            init_complete_at_ns: Some(0),
            sw_reset_err: None,
            fw_load_err: None,
            init_cmds_err: None,
            finish_mvm_err: None,
            events: Vec::new(),
            firmware_probes: 0,
            prepare_requests: 0,
            hw_ready_requests: 0,
            failed: Vec::new(),
        }
    }
}

impl MockWifi {
    fn tick(
        &mut self,
        sched: &mut WifiInitScheduler,
        now_ns: u64,
        volumes_ready: bool,
    ) -> WifiInitOutcome {
        self.now_ns = now_ns;
        sched.step(now_ns, volumes_ready, self)
    }
}

impl WifiInitOps for MockWifi {
    fn step_firmware(&mut self, volumes_ready: bool) -> FirmwareStep {
        self.firmware_probes += 1;
        if self.fw_missing_always {
            if !volumes_ready {
                return FirmwareStep::Deferred;
            }
            return FirmwareStep::Failed(String::from("no firmware"));
        }
        if self.fw_deferred_until_volumes && !volumes_ready {
            return FirmwareStep::Deferred;
        }
        if self.fw_chunks_left > 0 {
            self.fw_chunks_left -= 1;
            self.events.push("fw_chunk");
            return FirmwareStep::More;
        }
        self.events.push("fw_ready");
        FirmwareStep::Ready
    }

    fn request_hw_ready(&mut self) {
        self.hw_ready_requests += 1;
    }

    fn poll_hw_ready(&mut self) -> bool {
        self.hw_ready_at_ns.is_some_and(|t| self.now_ns >= t)
    }

    fn disable_link_pwr_mgmt(&mut self) {
        self.events.push("disable_link_pwr_mgmt");
    }

    fn request_prepare(&mut self) {
        self.prepare_requests += 1;
        self.events.push("request_prepare");
    }

    fn start_sw_reset(&mut self) -> Result<(), String> {
        self.events.push("start_sw_reset");
        if let Some(err) = self.sw_reset_err {
            return Err(String::from(err));
        }
        Ok(())
    }

    fn start_firmware_load(&mut self) -> Result<(), String> {
        self.events.push("start_firmware_load");
        if let Some(err) = self.fw_load_err {
            return Err(String::from(err));
        }
        Ok(())
    }

    fn poll_alive(&mut self) -> Result<bool, String> {
        Ok(self.alive_at_ns.is_some_and(|t| self.now_ns >= t))
    }

    fn alive_timeout_error(&mut self) -> String {
        String::from("AX200 firmware ALIVE timeout (rfh_primed=false csr_int=0x0)")
    }

    fn send_init_cmds(&mut self) -> Result<(), String> {
        self.events.push("send_init_cmds");
        if let Some(err) = self.init_cmds_err {
            return Err(String::from(err));
        }
        Ok(())
    }

    fn poll_init_complete(&mut self) -> Result<bool, String> {
        Ok(self.init_complete_at_ns.is_some_and(|t| self.now_ns >= t))
    }

    fn finish_mvm(&mut self) -> Result<(), String> {
        self.events.push("finish_mvm");
        if let Some(err) = self.finish_mvm_err {
            return Err(String::from(err));
        }
        Ok(())
    }

    fn on_failed(&mut self, err: String) {
        self.events.push("on_failed");
        self.failed.push(err);
    }
}

#[test]
fn chunked_firmware_and_nonblocking_hardware_boot_progresses_cleanly() {
    let ms = 1_000_000u64;
    let mut mock = MockWifi {
        fw_chunks_left: 2,
        hw_ready_at_ns: Some(0),
        alive_at_ns: Some(55 * ms),
        init_complete_at_ns: Some(90 * ms),
        ..MockWifi::default()
    };
    let mut sched = WifiInitScheduler::new();

    // Two bounded firmware decompression chunks yield back to desktop loop.
    assert_eq!(mock.tick(&mut sched, 0, false), WifiInitOutcome::Progressed);
    assert_eq!(
        mock.tick(&mut sched, 2 * ms, false),
        WifiInitOutcome::Progressed
    );
    // Third tick finishes firmware, observes NIC ready, and starts 5ms sw_reset.
    assert_eq!(
        mock.tick(&mut sched, 4 * ms, false),
        WifiInitOutcome::Progressed
    );
    assert_eq!(
        mock.tick(&mut sched, 6 * ms, false),
        WifiInitOutcome::Waiting {
            earliest_deadline_ns: Some(4 * ms + SW_RESET_DELAY_NS),
        }
    );
    // At 9ms sw_reset completes -> start_firmware_load -> WaitAlive.
    assert_eq!(
        mock.tick(&mut sched, 9 * ms, false),
        WifiInitOutcome::Progressed
    );
    // Waiting for ALIVE does not spin.
    assert_eq!(
        mock.tick(&mut sched, 30 * ms, false),
        WifiInitOutcome::Waiting {
            earliest_deadline_ns: Some(9 * ms + ALIVE_TIMEOUT_NS),
        }
    );
    // At 55ms ALIVE arrives -> send_init_cmds -> WaitInitComplete.
    assert_eq!(
        mock.tick(&mut sched, 55 * ms, false),
        WifiInitOutcome::Progressed
    );
    assert_eq!(
        mock.tick(&mut sched, 70 * ms, false),
        WifiInitOutcome::Waiting {
            earliest_deadline_ns: Some(55 * ms + INIT_COMPLETE_TIMEOUT_NS),
        }
    );
    // At 90ms INIT_COMPLETE arrives -> yields one tick before FinishMvm.
    assert_eq!(
        mock.tick(&mut sched, 90 * ms, false),
        WifiInitOutcome::Progressed
    );
    assert!(!sched.is_done());
    assert_eq!(
        mock.tick(&mut sched, 91 * ms, false),
        WifiInitOutcome::Done { ready: true }
    );
    assert!(sched.is_done());
    // Idempotent once done.
    assert_eq!(
        mock.tick(&mut sched, 100 * ms, true),
        WifiInitOutcome::Done { ready: true }
    );
    assert_eq!(
        mock.events,
        vec![
            "fw_chunk",
            "fw_chunk",
            "fw_ready",
            "start_sw_reset",
            "start_firmware_load",
            "send_init_cmds",
            "finish_mvm",
        ]
    );
    assert!(mock.failed.is_empty());
}

#[test]
fn deferred_firmware_waits_for_usb_volumes_without_failing_early() {
    let ms = 1_000_000u64;
    let mut mock = MockWifi {
        fw_deferred_until_volumes: true,
        hw_ready_at_ns: Some(0),
        alive_at_ns: Some(0),
        init_complete_at_ns: Some(0),
        ..MockWifi::default()
    };
    let mut sched = WifiInitScheduler::new();

    // Early ticks before USB volumes mount stay Deferred with no failure.
    assert_eq!(
        mock.tick(&mut sched, 10 * ms, false),
        WifiInitOutcome::Waiting {
            earliest_deadline_ns: None,
        }
    );
    assert!(mock.failed.is_empty());

    // Once volumes_ready flips true, firmware loads and hardware boots to completion.
    assert_eq!(
        mock.tick(&mut sched, 50 * ms, true),
        WifiInitOutcome::Progressed
    );
    assert_eq!(
        mock.tick(&mut sched, 50 * ms + SW_RESET_DELAY_NS, true),
        WifiInitOutcome::Progressed
    );
    assert_eq!(
        mock.tick(&mut sched, 56 * ms, true),
        WifiInitOutcome::Progressed
    );
    assert_eq!(
        mock.tick(&mut sched, 57 * ms, true),
        WifiInitOutcome::Progressed
    );
    assert_eq!(
        mock.tick(&mut sched, 58 * ms, true),
        WifiInitOutcome::Done { ready: true }
    );
    assert!(mock.failed.is_empty());

    // Missing firmware after volumes_ready fails cleanly and scans only twice across 100 early ticks.
    let mut missing = MockWifi {
        fw_missing_always: true,
        ..MockWifi::default()
    };
    let mut sched2 = WifiInitScheduler::new();
    for tick in 0..100u64 {
        assert_eq!(
            missing.tick(&mut sched2, tick * ms, false),
            WifiInitOutcome::Waiting {
                earliest_deadline_ns: None,
            }
        );
    }
    assert_eq!(missing.firmware_probes, 1);
    assert!(missing.failed.is_empty());
    assert_eq!(
        missing.tick(&mut sched2, 100 * ms, true),
        WifiInitOutcome::Done { ready: false }
    );
    assert_eq!(missing.firmware_probes, 2);
    assert_eq!(missing.failed, vec!["no firmware"]);
}

#[test]
fn prepare_card_hw_retries_and_succeeds_on_later_attempt() {
    let ms = 1_000_000u64;
    let first_attempt_start = HW_READY_TIMEOUT_NS + PREPARE_PWR_MGMT_DELAY_NS;
    let second_attempt_start =
        first_attempt_start + PREPARE_ATTEMPT_TIMEOUT_NS + PREPARE_RETRY_DELAY_NS;
    let ready_time = second_attempt_start + 10 * ms;

    let mut mock = MockWifi {
        hw_ready_at_ns: Some(ready_time),
        alive_at_ns: Some(0),
        init_complete_at_ns: Some(0),
        ..MockWifi::default()
    };
    let mut sched = WifiInitScheduler::new();

    // Firmware ready -> enters InitialHwReady(50ms).
    assert_eq!(mock.tick(&mut sched, 0, false), WifiInitOutcome::Progressed);
    assert_eq!(
        mock.tick(&mut sched, 20 * ms, false),
        WifiInitOutcome::Waiting {
            earliest_deadline_ns: Some(HW_READY_TIMEOUT_NS),
        }
    );
    // 50ms timeout -> disable_link_pwr_mgmt -> 1ms delay.
    assert_eq!(
        mock.tick(&mut sched, HW_READY_TIMEOUT_NS, false),
        WifiInitOutcome::Progressed
    );
    // 51ms -> attempt 0 begins.
    assert_eq!(
        mock.tick(&mut sched, first_attempt_start, false),
        WifiInitOutcome::Progressed
    );
    assert_eq!(mock.prepare_requests, 1);
    // Attempt 0 times out at +150ms -> 25ms retry delay.
    assert_eq!(
        mock.tick(
            &mut sched,
            first_attempt_start + PREPARE_ATTEMPT_TIMEOUT_NS,
            false
        ),
        WifiInitOutcome::Progressed
    );
    // Attempt 1 begins after 25ms delay.
    assert_eq!(
        mock.tick(&mut sched, second_attempt_start, false),
        WifiInitOutcome::Progressed
    );
    assert_eq!(mock.prepare_requests, 2);
    // Hardware becomes ready 10ms into attempt 1 -> sw_reset starts.
    assert_eq!(
        mock.tick(&mut sched, ready_time, false),
        WifiInitOutcome::Progressed
    );
    assert!(mock.events.contains(&"disable_link_pwr_mgmt"));
    assert!(mock.events.contains(&"start_sw_reset"));
}

#[test]
fn prepare_card_hw_exhaustion_and_alive_init_timeouts_invoke_on_failed() {
    // 1. Exhaust all 10 prepare attempts.
    let mut mock = MockWifi {
        hw_ready_at_ns: None,
        ..MockWifi::default()
    };
    let mut sched = WifiInitScheduler::new();
    let mut t = 0u64;
    let outcome = loop {
        match mock.tick(&mut sched, t, true) {
            WifiInitOutcome::Progressed => {}
            WifiInitOutcome::Waiting {
                earliest_deadline_ns: Some(dl),
            } => {
                t = dl;
            }
            other => break other,
        }
    };
    assert_eq!(outcome, WifiInitOutcome::Done { ready: false });
    assert_eq!(mock.prepare_requests, PREPARE_MAX_ATTEMPTS as usize);
    assert_eq!(mock.failed, vec!["AX200 prepare_card_hw timed out"]);

    // 2. ALIVE timeout calls alive_timeout_error + on_failed.
    let mut alive_fail = MockWifi {
        alive_at_ns: None,
        ..MockWifi::default()
    };
    let mut sched_alive = WifiInitScheduler::new();
    assert_eq!(
        alive_fail.tick(&mut sched_alive, 0, true),
        WifiInitOutcome::Progressed
    );
    assert_eq!(
        alive_fail.tick(&mut sched_alive, SW_RESET_DELAY_NS, true),
        WifiInitOutcome::Progressed
    );
    assert_eq!(
        alive_fail.tick(&mut sched_alive, SW_RESET_DELAY_NS + ALIVE_TIMEOUT_NS, true),
        WifiInitOutcome::Done { ready: false }
    );
    assert_eq!(
        alive_fail.failed,
        vec!["AX200 firmware ALIVE timeout (rfh_primed=false csr_int=0x0)"]
    );

    // 3. INIT_COMPLETE timeout calls on_failed.
    let mut init_fail = MockWifi {
        init_complete_at_ns: None,
        ..MockWifi::default()
    };
    let mut sched_init = WifiInitScheduler::new();
    assert_eq!(
        init_fail.tick(&mut sched_init, 0, true),
        WifiInitOutcome::Progressed
    );
    assert_eq!(
        init_fail.tick(&mut sched_init, SW_RESET_DELAY_NS, true),
        WifiInitOutcome::Progressed
    );
    assert_eq!(
        init_fail.tick(&mut sched_init, SW_RESET_DELAY_NS + 1, true),
        WifiInitOutcome::Progressed
    );
    assert_eq!(
        init_fail.tick(
            &mut sched_init,
            SW_RESET_DELAY_NS + 1 + INIT_COMPLETE_TIMEOUT_NS,
            true
        ),
        WifiInitOutcome::Done { ready: false }
    );
    assert_eq!(init_fail.failed, vec!["AX200 INIT_COMPLETE_NOTIF timeout"]);
}

#[test]
fn mid_init_errors_propagate_and_invoke_cleanup_once() {
    type MockWifiCase = (&'static str, fn(&mut MockWifi));
    let cases: [MockWifiCase; 4] = [
        ("sw_reset", |m| m.sw_reset_err = Some("persist_err")),
        ("fw_load", |m| m.fw_load_err = Some("rfkill_err")),
        ("init_cmds", |m| m.init_cmds_err = Some("nvm_err")),
        ("finish_mvm", |m| m.finish_mvm_err = Some("mvm_err")),
    ];
    for (label, mutate) in cases {
        let mut mock = MockWifi::default();
        mutate(&mut mock);
        let mut sched = WifiInitScheduler::new();
        let mut t = 0u64;
        let outcome = loop {
            match mock.tick(&mut sched, t, true) {
                WifiInitOutcome::Progressed => {}
                WifiInitOutcome::Waiting {
                    earliest_deadline_ns: Some(dl),
                } => t = dl,
                other => break other,
            }
        };
        assert_eq!(outcome, WifiInitOutcome::Done { ready: false }, "{label}");
        assert_eq!(mock.failed.len(), 1, "{label}");
        assert_eq!(
            mock.events.iter().filter(|&&e| e == "on_failed").count(),
            1,
            "{label}"
        );
    }
}
