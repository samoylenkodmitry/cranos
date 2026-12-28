use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use cranos_runtime::audio;
use cranos_runtime::lifecycle::allocate_id;
use cranos_runtime::service_ipc::{
    HttpHeadersRef, HttpMethod, RevocationSummary, ServiceBroker, ServiceProvider, TlsHttpReply,
};
use cranos_runtime::worker::{EACCES, EAGAIN, EINVAL, EIO};

use crate::{hda, sync::SpinMutex};

pub(super) const MAX_TLS_FIXTURES: usize = 16;
pub(super) const MAX_TLS_FIXTURE_BODY: usize = 4096;
pub(super) const MAX_INJECT_MIC_BYTES: usize = 16 * 1024;
pub(super) const MAX_INJECT_CAM_BYTES: usize = 4096;
pub(super) const IPC_TLS_TIMEOUT_MS: u64 = 8_000;

pub(super) struct TlsHttpFixture {
    pub(super) host: String,
    pub(super) port: u16,
    pub(super) path_prefix: String,
    pub(super) status_code: u16,
    pub(super) body: Vec<u8>,
}

pub(super) struct KernelServiceProvider {
    pub(super) audio_outputs: Vec<(u64, hda::Output)>,
    pub(super) active_mic_leases: Vec<u64>,
    pub(super) camera_leases_opened: u64,
    pub(super) camera_frames_released: u64,
    pub(super) camera_leases_released: u64,
    pub(super) tls_fixtures: Vec<TlsHttpFixture>,
    pub(super) tls_http_requests: u64,
    mic_scratch: [u8; 1024],
}

impl KernelServiceProvider {
    pub(super) const fn new() -> Self {
        Self {
            audio_outputs: Vec::new(),
            active_mic_leases: Vec::new(),
            camera_leases_opened: 0,
            camera_frames_released: 0,
            camera_leases_released: 0,
            tls_fixtures: Vec::new(),
            tls_http_requests: 0,
            mic_scratch: [0u8; 1024],
        }
    }

    pub(super) fn has_tls_fixture(&self, host: &str, port: u16, path: &str) -> bool {
        self.tls_fixtures.iter().any(|f| {
            f.port == port && f.host.eq_ignore_ascii_case(host) && path.starts_with(&f.path_prefix)
        })
    }
}

impl ServiceProvider for KernelServiceProvider {
    fn on_audio_open(
        &mut self,
        _proc_id: u64,
        lease_id: u64,
        _sample_rate_hz: u32,
        _channels: u8,
    ) -> Result<(), i64> {
        let output = hda::Output::new();
        self.audio_outputs.push((lease_id, output));
        Ok(())
    }

    fn on_audio_write(
        &mut self,
        _proc_id: u64,
        lease_id: u64,
        _sample_rate_hz: u32,
        _channels: u8,
        pcm: &[u8],
    ) -> Result<(), i64> {
        let Some((_, output)) = self.audio_outputs.iter().find(|(id, _)| *id == lease_id) else {
            return Err(EACCES);
        };
        let max_chunk = audio::mixer::CHUNK_FRAMES * audio::FRAME_BYTES;
        for chunk in pcm.chunks(max_chunk) {
            if let Err(err) = output.stream(chunk) {
                return Err(match err {
                    hda::OutputError::Busy => EAGAIN,
                    hda::OutputError::Invalid => EINVAL,
                    hda::OutputError::Unavailable | hda::OutputError::Timeout => EIO,
                });
            }
        }
        Ok(())
    }

    fn on_audio_close(&mut self, _proc_id: u64, lease_id: u64) {
        if let Some(pos) = self
            .audio_outputs
            .iter()
            .position(|(id, _)| *id == lease_id)
        {
            let (_, output) = self.audio_outputs.swap_remove(pos);
            let _ = output.release();
        }
    }

    fn on_mic_open(&mut self, _proc_id: u64, lease_id: u64) -> Result<(), i64> {
        crate::audio::register_mic_consumer();
        self.active_mic_leases.push(lease_id);
        Ok(())
    }

    fn on_mic_fill(
        &mut self,
        _proc_id: u64,
        _lease_id: u64,
        buf: &mut cranos_runtime::audio::mic::MicBuffer,
    ) -> Result<(), i64> {
        let n = crate::audio::read_native_mic_pcm(&mut self.mic_scratch);
        if n >= 2 {
            buf.push_pcm(&self.mic_scratch[..(n & !1)]);
        }
        Ok(())
    }

    fn on_mic_close(&mut self, _proc_id: u64, lease_id: u64) {
        if let Some(pos) = self.active_mic_leases.iter().position(|&id| id == lease_id) {
            self.active_mic_leases.swap_remove(pos);
            crate::audio::unregister_mic_consumer();
        }
    }

    fn on_camera_lease_acquired(
        &mut self,
        _proc_id: u64,
        _lease_id: u64,
        _device_id: u32,
    ) -> Result<(), i64> {
        self.camera_leases_opened = self.camera_leases_opened.saturating_add(1);
        Ok(())
    }

    fn on_camera_frame_released(&mut self, _proc_id: u64, _lease_id: u64, _frame_id: u64) {
        self.camera_frames_released = self.camera_frames_released.saturating_add(1);
    }

    fn on_camera_lease_released(&mut self, _proc_id: u64, _lease_id: u64) {
        self.camera_leases_released = self.camera_leases_released.saturating_add(1);
    }

    fn on_tls_http_into(
        &mut self,
        _proc_id: u64,
        _method: HttpMethod,
        host: &str,
        port: u16,
        path: &str,
        _headers: HttpHeadersRef<'_>,
        _body: &[u8],
        reply_out: &mut TlsHttpReply,
    ) -> Result<(), i64> {
        if crate::net::is_airgap() {
            return Err(EACCES);
        }
        let Some(fixture) = self.tls_fixtures.iter().find(|f| {
            f.port == port && f.host.eq_ignore_ascii_case(host) && path.starts_with(&f.path_prefix)
        }) else {
            return Err(EIO);
        };
        self.tls_http_requests = self.tls_http_requests.saturating_add(1);
        reply_out.status_code = fixture.status_code;
        reply_out.headers.clear();
        reply_out.headers.push((
            String::from("Content-Type"),
            String::from("application/json"),
        ));
        reply_out
            .headers
            .push((String::from("X-CranOS-TLS-IPC"), String::from("1")));
        reply_out.body.clear();
        reply_out.body.extend_from_slice(&fixture.body);
        Ok(())
    }
}

pub(super) struct KernelServiceBroker {
    pub(super) broker: ServiceBroker,
    pub(super) provider: KernelServiceProvider,
    pub(super) reply_scratch: Vec<u8>,
}

impl KernelServiceBroker {
    const fn new() -> Self {
        Self {
            broker: ServiceBroker::new(),
            provider: KernelServiceProvider::new(),
            reply_scratch: Vec::new(),
        }
    }
}

pub(super) static SERVICE_BROKER: SpinMutex<KernelServiceBroker> =
    SpinMutex::new(KernelServiceBroker::new());
pub(super) static HAS_IPC_ACTIVITY: AtomicBool = AtomicBool::new(false);
pub(super) static ACTIVE_WORKER_IPC_PROC: AtomicU64 = AtomicU64::new(0);

pub(crate) fn allocate_ipc_proc_id() -> u64 {
    allocate_id()
}

pub(crate) fn set_active_worker_ipc_proc(proc_id: u64) {
    ACTIVE_WORKER_IPC_PROC.store(proc_id, Ordering::Release);
}

pub(crate) fn revoke_process_ipc(proc_id: u64) -> RevocationSummary {
    if ACTIVE_WORKER_IPC_PROC.load(Ordering::Acquire) == proc_id {
        let _ = ACTIVE_WORKER_IPC_PROC.compare_exchange(
            proc_id,
            0,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
    }
    if !HAS_IPC_ACTIVITY.load(Ordering::Acquire) {
        return RevocationSummary::default();
    }
    let mut guard = SERVICE_BROKER.lock();
    let KernelServiceBroker {
        broker, provider, ..
    } = &mut *guard;
    broker.revoke_process_with(proc_id, provider)
}

pub(super) fn push_u64_dec(out: &mut String, mut val: u64) {
    let mut digits = [0u8; 20];
    let mut idx = digits.len();
    loop {
        idx -= 1;
        digits[idx] = b'0' + (val % 10) as u8;
        val /= 10;
        if val == 0 {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&digits[idx..]) {
        out.push_str(s);
    }
}

pub(super) fn push_i64_dec(out: &mut String, val: i64) {
    if val < 0 {
        out.push('-');
        push_u64_dec(out, val.unsigned_abs());
    } else {
        push_u64_dec(out, val as u64);
    }
}

pub(super) fn push_bool_json(out: &mut String, val: bool) {
    out.push_str(if val { "true" } else { "false" });
}

pub(super) fn push_kv_u64(out: &mut String, key: &str, val: u64) {
    out.push_str(",\"");
    out.push_str(key);
    out.push_str("\":");
    push_u64_dec(out, val);
}

pub(super) fn push_kv_bool(out: &mut String, key: &str, val: bool) {
    out.push_str(",\"");
    out.push_str(key);
    out.push_str("\":");
    push_bool_json(out, val);
}
