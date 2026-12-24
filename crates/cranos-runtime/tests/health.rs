use cranos_runtime::health::{Part, State, parts};

fn part(name: &str, state: State, text: &str) -> Part {
    Part { name: name.into(), state, text: text.into() }
}

#[test]
fn a_healthy_computer_has_one_good_line_for_each_part() {
    let report = "=== CranOS v0.22 Autonomous Bare-Metal Triage ===
Prioritized Findings:
  [OK] CPU thermal: 41 C @ 3600 MHz
  [OK] GPU thermal: 38 C
  [OK] nvme0 'Disk A': healthy (temp=39C spare=100% wear=2% media_err=0)
  [OK] CPU MCA crash banks clean
  [OK] Processor clock: 3600.0 MHz from the calibration
  [OK] PCIe links and AER error registers clean
  [OK] ACPI firmware table checksums verified
  [OK] Network: e1000 1000Mbps | 10.0.2.15:8080 KVM/API | :5900 VNC
  [OK] Volumes: 2 volumes | none

NVMe SMART & Storage Audit
  nvme0 temp=39C
";
    assert_eq!(
        parts(report),
        [
            part("Processor", State::Good, "41 °C. No errors."),
            part("Graphics Card", State::Good, "38 °C."),
            part("Disk Disk A", State::Good, "No errors. 39 °C."),
            part("Connections Inside", State::Good, "No errors."),
            part("Firmware", State::Good, "No errors."),
            part("Network", State::Good, "Connected."),
        ]
    );
}

#[test]
fn a_fault_comes_first_and_hides_the_good_words_about_the_same_part() {
    let report = "
  [OK] CPU thermal: 41 C @ 3600 MHz
  [WARN] nvme0 'Old': err_log=12 wear=91% temp=40C spare=90%
  [WARN] nvme1 'Hot': err_log=3 wear=1% temp=74C spare=100%
  [WARN] nvme2 'Quiet': err_log=3 wear=1% temp=40C spare=100%
  [WARN] nvme3 'Mute': SMART log unavailable
  [CRITICAL] nvme4 'Bad': crit=0x4 media_err=7 err_log=9 spare=3% (thr 10%) wear=99% temp=50C
  [CRITICAL] nvme5 'Gone': state=failed, no SMART log
  [CRITICAL] nvme6 'Marked': crit=0x0 media_err=55 err_log=1210 spare=99% (thr 32%) wear=0% temp=44C
  [CRITICAL] CPU MCA logged 2 uncorrected machine-check bank(s)
  [WARN] Processor clock: 3600.0 MHz, from the PIT timer. No second timer checked it.
  [WARN] No active bare-metal Ethernet NIC
  [OK] Security: AIR-GAP MODE active (Ethernet hardware disabled)
  [WARN] A new finding without a plain text
";
    let parts = parts(report);
    let states: Vec<_> = parts.iter().map(|part| part.state).collect();
    assert!(states.is_sorted_by(|a, b| a >= b), "{states:?}");
    let text = |name: &str| {
        let part = parts.iter().find(|part| part.name == name).unwrap();
        (part.state, part.text.as_str())
    };
    assert_eq!(text("Processor"), (State::Problem, "It had errors that it could not correct."));
    assert_eq!(text("Disk Old"), (State::Warning, "91 % of its life is over. Plan a new disk."));
    assert_eq!(text("Disk Hot"), (State::Warning, "74 °C. This is hot for a disk. Give it more air."));
    assert_eq!(text("Disk Quiet"), (State::Warning, "It refused 3 commands. No file is damaged."));
    assert_eq!(text("Disk Mute"), (State::Warning, "It gives no report about its health."));
    assert_eq!(text("Disk Bad"), (State::Problem, "It has a fault. Copy your files to another disk soon."));
    let marked = "Errors in stored data since it was new: 55. Keep a copy of your files on another disk.";
    assert_eq!(text("Disk Marked"), (State::Problem, marked));
    assert!(text("Disk Gone").1.starts_with("It does not answer."));
    assert_eq!(text("Network"), (State::Warning, "CranOS found no network card that it can use."));
    assert_eq!(text("Other"), (State::Warning, "A new finding without a plain text"));
}

#[test]
fn a_hot_processor_says_why_it_is_slow() {
    let parts = parts("  [WARN] CPU thermal: 91 C @ 2200 MHz, thermal tier 3/3, fan setting 31%\n  [OK] CPU MCA crash banks clean");
    assert_eq!(parts, [part("Processor", State::Warning, "91 °C. It is hot, so it runs slower. Look at the fans and remove the dust.")]);
}

#[test]
fn a_clock_without_a_check_is_a_warning() {
    let parts = parts("[OK] CPU MCA crash banks clean\n[WARN] Processor clock: 1.0 MHz, from a fixed value.");
    assert_eq!(parts, [part("Processor", State::Warning, "No second timer checked its clock. The time of day can drift.")]);
}

#[test]
fn an_empty_or_a_strange_report_gives_no_part() {
    assert!(parts("").is_empty());
    assert!(parts("Prioritized Findings:\n  nothing here\n[OK]").is_empty());
}
