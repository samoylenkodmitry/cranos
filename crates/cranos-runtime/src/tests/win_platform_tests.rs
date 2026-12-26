use super::*;
use crate::guest_acpi::{ACPI_PM_TMR_PORT, ACPI_PM1A_CNT_PORT};

#[test]
fn the_guest_computes_the_same_time_as_the_host() {
    let hz = 3_493_311_000;
    let hyperv = HyperVState::new(5_000_000_000, hz);
    assert_ne!(hyperv.cpuid(0x4000_0003).unwrap().0 & (1 << 9), 0);
    let page = hyperv.reference_tsc_page(7_000_000_000, 1_000_000);
    let word = |at: usize| u64::from_le_bytes(page[at..at + 8].try_into().unwrap());
    assert_eq!(word(0), 1);
    for later in [0, 1, 3600, 30 * 86_400] {
        let tsc = 1_000_000 + u128::from(hz) * later;
        let guest = (((tsc * u128::from(word(8))) >> 64) as u64).wrapping_add(word(16));
        let host = hyperv.read_msr(
            HV_X64_MSR_TIME_REF_COUNT,
            0,
            7_000_000_000 + later as u64 * 1_000_000_000,
        );
        assert!(
            guest.abs_diff(host.unwrap()) <= 1 + later as u64 / 86_400,
            "{later}: {guest} {host:?}"
        );
    }
}

#[test]
fn hpet_pm_cmos_fwcfg_and_hyperv_respond_to_ovmf_and_windows_probes() {
    let ram = GuestRamLayout::new(4096 << 20);
    let cfg = GuestAcpiConfig::new(4, ram);

    let mut hpet = VirtualHpet::new(1_000_000);
    hpet.write64(0x010, 1, 1_000_000);
    assert_eq!(hpet.read64(0x0F0, 2_000_000), 10_000);

    let mut pm = AcpiPm::new(0);
    assert_eq!(pm.read(ACPI_PM_TMR_PORT, 1_000_000_000), 3_579_545);
    assert!(!pm.power_button_enabled());
    assert!(!pm.press_power_button()); // PWRBTN_EN not enabled yet
    pm.write_offset(0x02, 1 << 8); // enable PWRBTN_EN
    assert!(pm.power_button_enabled());
    assert!(pm.press_power_button());
    assert_ne!(pm.read_offset(0x00, 0) & (1 << 8), 0);
    pm.write_offset(0x00, 1 << 8); // clear PWRBTN_STS
    assert_eq!(pm.read_offset(0x00, 0) & (1 << 8), 0);
    pm.write(ACPI_PM1A_CNT_PORT, (1 << 13) | (5 << 10));
    assert!(pm.shutdown_requested);

    let mut cmos = VirtualCmos::new(ram, 4);
    cmos.write_index(0x5F);
    assert_eq!(cmos.read_data(RtcUtc::default()), 3);

    let mut fw = FwCfg::new(&cfg);
    fw.write_selector(FW_CFG_SIGNATURE);
    let sig = [
        fw.read_data_byte(),
        fw.read_data_byte(),
        fw.read_data_byte(),
        fw.read_data_byte(),
    ];
    assert_eq!(&sig, b"QEMU");

    let hv = HyperVState::new(0, 3_500_000_000);
    assert_eq!(
        hv.cpuid(0x4000_0001).unwrap().0,
        u32::from_le_bytes(*b"Hv#1")
    );
    assert_eq!(
        hv.read_msr(HV_X64_MSR_TIME_REF_COUNT, 0, 50_000).unwrap(),
        500
    );
}
