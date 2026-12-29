use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::service_log::ServiceSerialRing;

use crate::sync::SpinMutex;

static SERVICE_SERIAL: SpinMutex<ServiceSerialRing> = SpinMutex::new(ServiceSerialRing::new());

/// Clears the GPU-service serial ring at the start of a fresh micro-VM boot.
pub fn reset_service_serial() {
    SERVICE_SERIAL.lock().reset();
}

/// Feeds raw UART bytes emitted by the running GPU-service micro-VM, echoing critical
/// kernel alerts (such as `NVRM: Xid` MMU faults) immediately to CranOS's console log.
pub fn push_service_serial(bytes: &[u8]) {
    if bytes.is_empty() {
        return;
    }
    let mut alerts = Vec::new();
    {
        let mut ring = SERVICE_SERIAL.lock();
        ring.push_bytes(bytes, &mut alerts);
    }
    for line in alerts {
        crate::kprintln!("[gpu-service/dmesg] {line}");
    }
}

/// Returns recent completed console lines emitted by the GPU-service micro-VM.
pub fn recent_service_serial_lines() -> Vec<String> {
    SERVICE_SERIAL.lock().recent_lines()
}
