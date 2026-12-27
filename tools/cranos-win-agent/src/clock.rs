//! The clock of a Windows container.
//!
//! A container goes on from a stored Windows, so its clock shows the time of the store. Windows reads the
//! clock of the computer only once in an hour. `CRANOS.EXE --service` asks CranOS for the time once in a
//! second and corrects a difference of half a second. A Linux container does the same (`host_clock.h`).
//! CranOS adds the service only to the settings of the container.

/// The CPUID page with the time of CranOS, see `cranos_runtime::win_platform::clock_page`.
pub const PAGE: u32 = 0x4000_0100;
const NAME: [u32; 2] = [u32::from_le_bytes(*b"Cran"), u32::from_le_bytes(*b"OS t")];
const LIMIT_NS: u64 = 500_000_000;

/// The time of CranOS from its page, in nanoseconds since 1970. `None`: this is no computer of CranOS, or
/// CranOS does not know the time.
pub fn time_of([low, high, name @ ..]: [u32; 4]) -> Option<u64> {
    let ns = u64::from(high) << 32 | u64::from(low);
    (name == NAME && ns != 0).then_some(ns)
}

pub fn is_wrong(own_ns: u64, right_ns: u64) -> bool {
    own_ns.abs_diff(right_ns) >= LIMIT_NS
}

#[cfg(all(windows, target_arch = "x86_64"))]
pub use win32::{own_ns, serve, wait_until_right};

#[cfg(all(windows, target_arch = "x86_64"))]
mod win32 {
    use std::arch::x86_64::__cpuid;
    use std::ffi::c_void;
    use std::ptr::{null, null_mut};
    use std::sync::atomic::{AtomicBool, AtomicPtr, Ordering};
    use std::time::{Duration, Instant};

    use super::{PAGE, is_wrong, time_of};
    use crate::proto::ascii_to_utf16_nul;

    type Handle = *mut c_void;

    #[repr(C)]
    struct SystemTime([u16; 8]);

    #[repr(C)]
    struct ServiceEntry {
        name: *const u16,
        main: Option<unsafe extern "system" fn(u32, *mut *mut u16)>,
    }

    #[repr(C)]
    struct ServiceStatus {
        kind: u32,
        state: u32,
        accepts: u32,
        exit_code: u32,
        own_exit_code: u32,
        check_point: u32,
        wait_hint: u32,
    }

    #[repr(C)]
    struct SecurityAttributes {
        size: u32,
        descriptor: *mut c_void,
        inherit: i32,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetSystemTimePreciseAsFileTime(time: *mut u64);
        fn FileTimeToSystemTime(from: *const u64, to: *mut SystemTime) -> i32;
        fn SetSystemTime(time: *const SystemTime) -> i32;
        fn CreateEventW(
            rights: *const SecurityAttributes,
            manual: i32,
            set: i32,
            name: *const u16,
        ) -> Handle;
        fn OpenEventW(access: u32, inherit: i32, name: *const u16) -> Handle;
        fn SetEvent(event: Handle) -> i32;
        fn WaitForSingleObject(object: Handle, millis: u32) -> u32;
        fn CloseHandle(object: Handle) -> i32;
        fn GetCurrentProcess() -> Handle;
        fn SetPriorityClass(process: Handle, class: u32) -> i32;
        fn LocalFree(memory: *mut c_void) -> *mut c_void;
    }

    #[link(name = "advapi32")]
    unsafe extern "system" {
        fn StartServiceCtrlDispatcherW(table: *const ServiceEntry) -> i32;
        fn RegisterServiceCtrlHandlerW(
            name: *const u16,
            handler: unsafe extern "system" fn(u32),
        ) -> Handle;
        fn SetServiceStatus(service: Handle, status: *const ServiceStatus) -> i32;
        fn ConvertStringSecurityDescriptorToSecurityDescriptorW(
            text: *const u16,
            revision: u32,
            to: *mut *mut c_void,
            size: *mut u32,
        ) -> i32;
    }

    const SERVICE: &str = "CranOS";
    const EVENT: &str = r"Global\CranOSClock";
    /// The system has all rights. A signed-in program can wake the service and nothing more.
    const RIGHTS: &str = "D:(A;;GA;;;SY)(A;;0x2;;;AU)";
    const SERVICE_W: [u16; SERVICE.len() + 1] = ascii_to_utf16_nul(SERVICE.as_bytes());
    const EVENT_W: [u16; EVENT.len() + 1] = ascii_to_utf16_nul(EVENT.as_bytes());
    const RIGHTS_W: [u16; RIGHTS.len() + 1] = ascii_to_utf16_nul(RIGHTS.as_bytes());
    const EVENT_MODIFY_STATE: u32 = 2;
    /// Between the years 1601 and 1970, in steps of 100 ns.
    const EPOCH: u64 = 116_444_736_000_000_000;
    const STOPPED: u32 = 1;
    const RUNNING: u32 = 4;

    static WAKE: AtomicPtr<c_void> = AtomicPtr::new(null_mut());
    static STOPS: AtomicBool = AtomicBool::new(false);

    fn right_ns() -> Option<u64> {
        let page = __cpuid(PAGE);
        time_of([page.eax, page.ebx, page.ecx, page.edx])
    }

    /// The clock of this Windows in nanoseconds since 1970.
    pub fn own_ns() -> u64 {
        let mut time = 0;
        unsafe { GetSystemTimePreciseAsFileTime(&mut time) };
        time.saturating_sub(EPOCH) * 100
    }

    fn correct() {
        let Some(right) = right_ns().filter(|right| is_wrong(own_ns(), *right)) else {
            return;
        };
        let mut time = SystemTime([0; 8]);
        unsafe {
            if FileTimeToSystemTime(&(right / 100 + EPOCH), &mut time) != 0 {
                SetSystemTime(&time);
            }
        }
    }

    /// Wakes the service and waits until the clock is right. A program of a new container must not see the
    /// time of the store.
    pub fn wait_until_right() {
        let begin = Instant::now();
        while right_ns().is_some_and(|right| is_wrong(own_ns(), right))
            && begin.elapsed().as_secs() < 1
        {
            unsafe {
                let event = OpenEventW(EVENT_MODIFY_STATE, 0, EVENT_W.as_ptr());
                if event.is_null() {
                    return;
                }
                SetEvent(event);
                CloseHandle(event);
            }
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    unsafe extern "system" fn control(request: u32) {
        const STOP: u32 = 1;
        const SHUTDOWN: u32 = 5;
        if matches!(request, STOP | SHUTDOWN) {
            STOPS.store(true, Ordering::SeqCst);
            unsafe { SetEvent(WAKE.load(Ordering::SeqCst)) };
        }
    }

    unsafe extern "system" fn service_main(_: u32, _: *mut *mut u16) {
        unsafe {
            let mut rights = SecurityAttributes {
                size: size_of::<SecurityAttributes>() as u32,
                descriptor: null_mut(),
                inherit: 0,
            };
            ConvertStringSecurityDescriptorToSecurityDescriptorW(
                RIGHTS_W.as_ptr(),
                1,
                &mut rights.descriptor,
                null_mut(),
            );
            // Without the rights the event has the rights of a service, and only the service uses it.
            let wake = CreateEventW(&rights, 0, 0, EVENT_W.as_ptr());
            LocalFree(rights.descriptor);
            WAKE.store(wake, Ordering::SeqCst);
            let service = RegisterServiceCtrlHandlerW(SERVICE_W.as_ptr(), control);
            let tell = |state| {
                const OWN_PROCESS: u32 = 0x10;
                const STOP_AND_SHUTDOWN: u32 = 1 | 4;
                let status = ServiceStatus {
                    kind: OWN_PROCESS,
                    state,
                    accepts: if state == RUNNING {
                        STOP_AND_SHUTDOWN
                    } else {
                        0
                    },
                    exit_code: 0,
                    own_exit_code: 0,
                    check_point: 0,
                    wait_hint: 0,
                };
                SetServiceStatus(service, &status);
            };
            tell(RUNNING);
            while !STOPS.load(Ordering::SeqCst) {
                correct();
                if wake.is_null() {
                    std::thread::sleep(Duration::from_secs(1));
                } else {
                    WaitForSingleObject(wake, 1000);
                }
            }
            tell(STOPPED);
        }
    }

    /// Runs as the service of Windows until Windows stops it. A program that computes must not hold up the clock.
    pub fn serve() {
        const HIGH_PRIORITY_CLASS: u32 = 0x80;
        unsafe { SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS) };
        let table = [
            ServiceEntry {
                name: SERVICE_W.as_ptr(),
                main: Some(service_main),
            },
            ServiceEntry {
                name: null(),
                main: None,
            },
        ];
        unsafe { StartServiceCtrlDispatcherW(table.as_ptr()) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_known_time_of_cranos_counts() {
        let [first, second] = NAME;
        assert_eq!(time_of([5, 1, first, second]), Some((1 << 32) + 5));
        assert_eq!(time_of([0, 0, first, second]), None);
        assert_eq!(time_of([5, 1, second, first]), None);
    }

    #[test]
    fn a_small_difference_stays() {
        assert!(!is_wrong(10 * LIMIT_NS, 11 * LIMIT_NS - 1));
        assert!(is_wrong(10 * LIMIT_NS, 11 * LIMIT_NS));
        assert!(is_wrong(11 * LIMIT_NS, 10 * LIMIT_NS));
    }
}
