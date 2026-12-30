mod audit;
mod power;
mod sleep;
mod tables;

pub use audit::{audit_tables_report, find_mcfg_ecam_base, firmware_boot_times, parse_madt};
pub use power::{
    enter_acpi_mode, fadt_reset_info, power_off, power_off_plan, power_ports, timer_port,
    try_fadt_reset,
};
pub use sleep::{S3Plan, read_facs_header, s3_sleep_plan, write_facs_waking_vector};
pub use tables::{code_tables, find_table_bytes, find_table_bytes_nth, register_rsdp, rsdp_phys};
