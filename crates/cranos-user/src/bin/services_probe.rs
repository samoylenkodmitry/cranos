//! Isolated Ring-3 `cranos-abi` service IPC verification probe (`x86_64-unknown-cranos`).
//!
//! Exercises all five `cranpose-services` domains strictly over `INT 0x81 SYS_SERVICE_IPC`
//! (`AudioPlayback`, `CameraLease` with explicit frame release, bounded revocable `MicStream`,
//! capability-scoped `TlsHttp`, `ScopedStorage` private namespace + opaque handles, and
//! `Preferences`), including ungranted denial, version-mismatch rejection, live mid-stream
//! microphone revocation, and crash-triggered zero-leak teardown.
#![no_main]
#[path = "../mem.rs"]
mod mem;
#[path = "../pal.rs"]
mod pal;
#[path = "../worker_abi.rs"]
mod sys;

use core::arch::asm;

use cranos_runtime::service_ipc::{
    CRANOS_ABI_IPC_MAGIC, CRANOS_ABI_IPC_VERSION, HttpMethod, SERVICE_IPC_FLAG_REQUEST,
    ServiceIpcHeader, ServiceKind,
};
use cranos_runtime::service_ipc_client::{
    IpcServiceClient, ServiceClientError, ServiceIpcTransport, parse_https_url,
};

struct Ring3IpcTransport;

impl ServiceIpcTransport for Ring3IpcTransport {
    fn exchange(&mut self, req_frame: &[u8], rx_buf: &mut [u8]) -> Result<usize, i64> {
        let n = sys::service_ipc(req_frame, rx_buf);
        if n < 0 { Err(n) } else { Ok(n as usize) }
    }
}

fn run_ungranted() -> i32 {
    let mut client = IpcServiceClient::new(Ring3IpcTransport);
    if client.audio_open(48_000, 2) != Err(ServiceClientError::Revoked) {
        eprintln!("ungranted audio_open was not denied");
        return 10;
    }
    if client.mic_open() != Err(ServiceClientError::Revoked) {
        eprintln!("ungranted mic_open was not denied");
        return 11;
    }
    if client.camera_acquire_lease(1) != Err(ServiceClientError::Revoked) {
        eprintln!("ungranted camera_acquire_lease was not denied");
        return 12;
    }
    if client.tls_https_url_request(
        HttpMethod::Get,
        "https://api.cranos.org/v1/status",
        &[],
        &[],
    ) != Err(ServiceClientError::Revoked)
    {
        eprintln!("ungranted tls_http was not denied");
        return 13;
    }
    if client.storage_ns_read("app.vault", "k1") != Err(ServiceClientError::Revoked) {
        eprintln!("ungranted storage_ns_read was not denied");
        return 14;
    }
    if client.storage_stat(9999) != Err(ServiceClientError::Revoked) {
        eprintln!("ungranted storage_stat was not denied");
        return 15;
    }

    // Version mismatch and truncated wire header must fail closed with Invalid.
    let bad_ver = ServiceIpcHeader {
        magic: CRANOS_ABI_IPC_MAGIC,
        version: CRANOS_ABI_IPC_VERSION + 1,
        kind: ServiceKind::MicStream,
        op: 1,
        flags: SERVICE_IPC_FLAG_REQUEST,
        reserved: 0,
        req_id: 77,
        status: 0,
        payload_len: 0,
    }
    .encode();
    if client.exchange_raw(&bad_ver) != Err(ServiceClientError::Invalid) {
        eprintln!("version mismatch frame was not rejected");
        return 16;
    }
    if client.exchange_raw(&[0u8; 12]) != Err(ServiceClientError::Invalid) {
        eprintln!("truncated header frame was not rejected");
        return 17;
    }

    println!("SERVICES_UNGRANTED_OK denied=6 malformed=2");
    0
}

fn run_full() -> i32 {
    let mut client = IpcServiceClient::new(Ring3IpcTransport);

    // 1. Audio playback: open, write stereo S16LE chunks into real kernel mixer, validate bounds, close.
    let (audio_lease, max_chunk) = match client.audio_open(48_000, 2) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("audio_open failed: {e:?}");
            return 20;
        }
    };
    if max_chunk != 1920 {
        eprintln!("unexpected audio max_chunk={max_chunk}");
        return 21;
    }
    if client.audio_open(96_000, 2) != Err(ServiceClientError::Revoked) {
        eprintln!("ungranted audio sample rate not rejected");
        return 22;
    }
    let mut audio_written = 0usize;
    let pcm_chunk = [0x18u8; 480];
    for _ in 0..3 {
        match client.audio_write(audio_lease, &pcm_chunk) {
            Ok(n) => audio_written += n,
            Err(e) => {
                eprintln!("audio_write failed: {e:?}");
                return 23;
            }
        }
    }
    if client.audio_write(audio_lease, &[0u8; 3]) != Err(ServiceClientError::Invalid) {
        eprintln!("unaligned audio chunk not rejected");
        return 24;
    }
    if client.audio_write(audio_lease, &[0u8; 2000]) != Err(ServiceClientError::NoSpace) {
        eprintln!("oversized audio chunk not rejected");
        return 25;
    }
    if let Err(e) = client.audio_close(audio_lease) {
        eprintln!("audio_close failed: {e:?}");
        return 26;
    }

    // 2. Camera frame leases with explicit release & max_inflight_frames=2 backpressure.
    if client.camera_acquire_lease(99) != Err(ServiceClientError::Revoked) {
        eprintln!("ungranted camera device not rejected");
        return 30;
    }
    let (cam_lease, _max_frame) = match client.camera_acquire_lease(1) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("camera_acquire_lease failed: {e:?}");
            return 31;
        }
    };
    let f1 = match client.camera_acquire_frame(cam_lease) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("camera frame 1 failed: {e:?}");
            return 32;
        }
    };
    let f2 = match client.camera_acquire_frame(cam_lease) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("camera frame 2 failed: {e:?}");
            return 33;
        }
    };
    if f1.bytes.first() != Some(&0xA1) || f2.bytes.first() != Some(&0xA2) {
        eprintln!("unexpected camera frame payloads");
        return 34;
    }
    // Bound check: 3rd acquire MUST hit EAGAIN until frame 1 is explicitly released.
    if client.camera_acquire_frame(cam_lease) != Err(ServiceClientError::Again) {
        eprintln!("camera inflight frame bound did not backpressure");
        return 35;
    }
    if let Err(e) = client.camera_release_frame(cam_lease, f1.frame_id) {
        eprintln!("explicit camera_release_frame failed: {e:?}");
        return 36;
    }
    // Double release must fail closed.
    if client.camera_release_frame(cam_lease, f1.frame_id) != Err(ServiceClientError::Revoked) {
        eprintln!("double camera_release_frame not rejected");
        return 37;
    }
    let f3 = match client.camera_acquire_frame(cam_lease) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("camera frame 3 after release failed: {e:?}");
            return 38;
        }
    };
    if f3.bytes.first() != Some(&0xA3) {
        eprintln!("unexpected camera frame 3 payload");
        return 39;
    }
    if client.camera_release_frame(cam_lease, f2.frame_id).is_err()
        || client.camera_release_frame(cam_lease, f3.frame_id).is_err()
        || client.camera_release_lease(cam_lease).is_err()
    {
        eprintln!("camera cleanup release failed");
        return 40;
    }

    // 3. Bounded microphone stream open, validation, read, and close.
    let (mic_lease, _mic_max) = match client.mic_open() {
        Ok(v) => v,
        Err(e) => {
            eprintln!("mic_open failed: {e:?}");
            return 41;
        }
    };
    let mut odd = [0u8; 3];
    if client.mic_read_into(mic_lease, &mut odd) != Err(ServiceClientError::Invalid) {
        eprintln!("odd mic read not rejected");
        return 42;
    }
    let mut huge = [0u8; 2048];
    if client.mic_read_into(mic_lease, &mut huge) != Err(ServiceClientError::NoSpace) {
        eprintln!("oversized mic read not rejected");
        return 43;
    }
    let mut small = [0u8; 64];
    if client.mic_read_into(mic_lease, &mut small).is_err() {
        eprintln!("valid mic read failed");
        return 44;
    }
    if let Err(e) = client.mic_close(mic_lease) {
        eprintln!("mic_close failed: {e:?}");
        return 45;
    }

    // 4. Capability-scoped TLS HTTP client: authorized GET/POST + fail-closed denials.
    if parse_https_url("http://api.cranos.org/v1/status") != Err(ServiceClientError::Invalid) {
        eprintln!("plain http URL not rejected");
        return 50;
    }
    let get_reply = match client.tls_https_url_request(
        HttpMethod::Get,
        "https://api.cranos.org/v1/status",
        &[(String::from("Accept"), String::from("application/json"))],
        &[],
    ) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("authorized TLS GET failed: {e:?}");
            return 51;
        }
    };
    if get_reply.status_code != 200
        || !core::str::from_utf8(&get_reply.body)
            .unwrap_or("")
            .contains("\"tls_ipc\":\"ok\"")
    {
        eprintln!("unexpected TLS GET reply: status={}", get_reply.status_code);
        return 52;
    }
    let post_reply = match client.tls_https_url_request(
        HttpMethod::Post,
        "https://api.cranos.org/v1/echo",
        &[],
        b"hello-ipc",
    ) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("authorized TLS POST failed: {e:?}");
            return 53;
        }
    };
    if post_reply.status_code != 200 {
        eprintln!("unexpected TLS POST status: {}", post_reply.status_code);
        return 54;
    }
    let ro_get = match client.tls_https_url_request(
        HttpMethod::Get,
        "https://ro.cranos.org/v1/info",
        &[],
        &[],
    ) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("authorized read-only TLS GET failed: {e:?}");
            return 55;
        }
    };
    if ro_get.status_code != 200 {
        eprintln!(
            "unexpected read-only TLS GET status: {}",
            ro_get.status_code
        );
        return 56;
    }
    if client.tls_https_url_request(HttpMethod::Get, "https://evil.example/data", &[], &[])
        != Err(ServiceClientError::Revoked)
    {
        eprintln!("ungranted TLS host not denied");
        return 57;
    }
    if client.tls_https_url_request(HttpMethod::Post, "https://ro.cranos.org/v1/info", &[], b"x")
        != Err(ServiceClientError::Revoked)
    {
        eprintln!("read-only TLS host allowed POST");
        return 58;
    }
    if client.tls_https_url_request(
        HttpMethod::Get,
        "https://api.cranos.org/../secret",
        &[],
        &[],
    ) != Err(ServiceClientError::Invalid)
    {
        eprintln!("TLS path traversal not rejected");
        return 59;
    }
    if client.tls_https_url_request(
        HttpMethod::Post,
        "https://api.cranos.org/v1/echo",
        &[],
        &[0x41u8; 600],
    ) != Err(ServiceClientError::NoSpace)
    {
        eprintln!("oversized TLS body not rejected");
        return 60;
    }

    // 5. Scoped storage (private binary namespace + opaque handle) + preferences.
    if client
        .storage_ns_write("app.vault", "k2", &[0x00, 0xFF, 0x10, 0x20])
        .is_err()
        || client
            .storage_ns_write("app.vault", "k1", &[0xDE, 0xAD, 0xBE, 0xEF])
            .is_err()
    {
        eprintln!("storage_ns_write failed");
        return 70;
    }
    let keys = match client.storage_ns_list("app.vault") {
        Ok(k) => k,
        Err(e) => {
            eprintln!("storage_ns_list failed: {e:?}");
            return 71;
        }
    };
    if keys.as_slice() != ["k1", "k2"] {
        eprintln!("unexpected storage keys: {keys:?}");
        return 72;
    }
    if client
        .storage_ns_read("app.vault", "k1")
        .ok()
        .flatten()
        .as_deref()
        != Some(&[0xDE, 0xAD, 0xBE, 0xEF][..])
    {
        eprintln!("storage_ns_read mismatch");
        return 73;
    }
    if client.storage_ns_read("app.vault", "../escape") != Err(ServiceClientError::Invalid) {
        eprintln!("storage traversal not rejected");
        return 74;
    }
    if client.storage_ns_read("ungranted.ns", "k1") != Err(ServiceClientError::Revoked) {
        eprintln!("ungranted storage namespace not denied");
        return 75;
    }
    if client.storage_ns_write("app.readonly", "k1", b"no") != Err(ServiceClientError::Revoked) {
        eprintln!("read-only storage namespace allowed write");
        return 76;
    }
    if client.storage_ns_write("app.vault", "huge", &[0u8; 300]) != Err(ServiceClientError::NoSpace)
    {
        eprintln!("storage quota overflow not rejected");
        return 77;
    }
    if client.storage_ns_delete("app.vault", "k1").is_err() {
        eprintln!("storage_ns_delete failed");
        return 78;
    }
    let keys_after = match client.storage_ns_list("app.vault") {
        Ok(k) => k,
        Err(e) => {
            eprintln!("storage_ns_list after delete failed: {e:?}");
            return 79;
        }
    };
    if keys_after.as_slice() != ["k2"] {
        eprintln!("unexpected storage keys after delete: {keys_after:?}");
        return 80;
    }

    let handle_id: u64 = std::env::var("CRANOS_STORAGE_HANDLE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    if handle_id == 0 {
        eprintln!("missing CRANOS_STORAGE_HANDLE env");
        return 81;
    }
    let st = match client.storage_stat(handle_id) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("storage_stat failed: {e:?}");
            return 82;
        }
    };
    if st.size != 4 || st.capacity != 64 || !st.writable {
        eprintln!("unexpected storage_stat: {st:?}");
        return 83;
    }
    if client.storage_write(handle_id, 4, b":ipc") != Ok(4) {
        eprintln!("storage_write failed");
        return 84;
    }
    let mut rd = [0u8; 16];
    let rd_n = match client.storage_read_into(handle_id, 0, &mut rd) {
        Ok(n) => n,
        Err(e) => {
            eprintln!("storage_read_into failed: {e:?}");
            return 85;
        }
    };
    if &rd[..rd_n] != b"seed:ipc" {
        eprintln!("storage handle readback mismatch");
        return 86;
    }
    if client.storage_truncate(handle_id, 4).is_err() {
        eprintln!("storage_truncate failed");
        return 87;
    }
    if client.storage_stat(handle_id + 99_999) != Err(ServiceClientError::Revoked) {
        eprintln!("foreign/invalid storage handle not rejected");
        return 88;
    }

    if client.prefs_set("app.prefs", "mode", "ipc").is_err()
        || client
            .prefs_get("app.prefs", "mode")
            .ok()
            .flatten()
            .as_deref()
            != Some("ipc")
        || client.prefs_remove("app.prefs", "mode").is_err()
        || client
            .prefs_get("app.prefs", "mode")
            .ok()
            .flatten()
            .is_some()
    {
        eprintln!("preferences round-trip failed");
        return 89;
    }

    println!(
        "SERVICES_FULL_OK audio={} cam_frames=3 tls=3 storage_keys={}",
        audio_written,
        keys_after.len()
    );
    0
}

fn run_mic_revoke_wait() -> i32 {
    let mut client = IpcServiceClient::new(Ring3IpcTransport);
    let (mic_lease, _) = match client.mic_open() {
        Ok(v) => v,
        Err(e) => {
            eprintln!("mic_open failed: {e:?}");
            return 90;
        }
    };

    let start_ns = sys::clock_nanos();
    let deadline_ns = start_ns.saturating_add(20_000_000_000);
    let mut buf = [0u8; 256];
    let mut pre_bytes = 0usize;
    let mut saw_revoked = false;

    while sys::clock_nanos() < deadline_ns {
        match client.mic_read_into(mic_lease, &mut buf) {
            Ok(n) => {
                pre_bytes = pre_bytes.saturating_add(n);
            }
            Err(ServiceClientError::Revoked) => {
                saw_revoked = true;
                break;
            }
            Err(e) => {
                eprintln!("unexpected mic_read error: {e:?}");
                return 91;
            }
        }
    }

    if !saw_revoked {
        eprintln!("timed out waiting for live mid-stream mic revocation");
        return 92;
    }
    if pre_bytes < 64 {
        eprintln!("expected >= 64 pre-revoke PCM bytes, got {pre_bytes}");
        return 93;
    }

    // Verify immediate post-revoke fail-closed read leaks 0 bytes into canary buffer.
    let mut canary = [0xCCu8; 32];
    if client.mic_read_into(mic_lease, &mut canary) != Err(ServiceClientError::Revoked) {
        eprintln!("post-revoke mic read did not fail closed");
        return 94;
    }
    if canary != [0xCCu8; 32] {
        eprintln!("post-revoke mic read modified caller buffer");
        return 95;
    }
    if client.mic_open() != Err(ServiceClientError::Revoked) {
        eprintln!("post-revoke mic_open was not denied");
        return 96;
    }

    println!("SERVICES_MIC_REVOKED_OK pre_bytes={pre_bytes} post_leaked=0");
    0
}

fn run_crash_leak() -> i32 {
    let mut client = IpcServiceClient::new(Ring3IpcTransport);
    let (audio_lease, _) = match client.audio_open(48_000, 2) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("crash_leak audio_open failed: {e:?}");
            return 100;
        }
    };
    if client.audio_write(audio_lease, &[0x22u8; 480]).is_err() {
        eprintln!("crash_leak audio_write failed");
        return 101;
    }
    if client.mic_open().is_err() {
        eprintln!("crash_leak mic_open failed");
        return 102;
    }
    let (cam_lease, _) = match client.camera_acquire_lease(1) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("crash_leak camera_acquire_lease failed: {e:?}");
            return 103;
        }
    };
    // Deliberately hold 2 camera frames WITHOUT releasing before crashing.
    if client.camera_acquire_frame(cam_lease).is_err()
        || client.camera_acquire_frame(cam_lease).is_err()
    {
        eprintln!("crash_leak camera_acquire_frame failed");
        return 104;
    }
    let handle_id: u64 = std::env::var("CRANOS_STORAGE_HANDLE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    if handle_id == 0 || client.storage_stat(handle_id).is_err() {
        eprintln!("crash_leak storage_stat failed");
        return 105;
    }
    println!("SERVICES_CRASHING_NOW");
    unsafe {
        asm!("ud2", options(noreturn));
    }
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.boot")]
unsafe extern "C" fn _start(
    abi_version: u64,
    _a1: u64,
    _a2: u64,
    _a3: u64,
    _a4: u64,
    _a5: u64,
) -> ! {
    if abi_version != sys::WORKER_ABI_VERSION {
        sys::exit(2);
    }
    unsafe { mem::init() };
    pal::enable_headless();

    let mode = std::env::args().nth(1).unwrap_or_default();
    let code = match mode.as_str() {
        "ungranted" => run_ungranted(),
        "full" => run_full(),
        "mic_revoke_wait" => run_mic_revoke_wait(),
        "crash_leak" => run_crash_leak(),
        other => {
            eprintln!("unknown services_probe mode: {other}");
            3
        }
    };
    sys::exit(code);
}
