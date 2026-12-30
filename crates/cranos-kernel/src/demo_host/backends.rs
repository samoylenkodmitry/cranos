use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use crate::sync::SpinMutex;
use cranpose_audio::backend::{AudioOutputBackend, AudioSink, Renderer, set_platform_output};
use cranpose_services::{
    AudioError, BytesBody, HttpClient, HttpControl, HttpError, HttpFuture, HttpRequest,
    HttpResponse, http_body_ref, set_platform_http_client,
};

const MAX_HTTP_BYTES: usize = 4 * 1024 * 1024;
const HTTP_TIMEOUT_MS: u64 = 12_000;

struct CranosHttpClient;

impl HttpClient for CranosHttpClient {
    fn send<'a>(
        &'a self,
        request: &'a HttpRequest,
        control: HttpControl,
    ) -> HttpFuture<'a, HttpResponse> {
        Box::pin(async move {
            if control.is_cancelled() {
                return Err(HttpError::Cancelled);
            }
            let fetched = crate::web::fetch_url(&request.url, MAX_HTTP_BYTES, HTTP_TIMEOUT_MS)
                .map_err(|message| HttpError::RequestFailed {
                    url: request.url.clone(),
                    message,
                })?;
            let total = fetched.body.len() as u64;
            let body = http_body_ref(BytesBody::new(fetched.body));
            let mut resp = HttpResponse::new(fetched.final_url, fetched.status, body)
                .with_content_length(Some(total));
            if !fetched.content_type.is_empty() {
                resp =
                    resp.with_headers(vec![(String::from("content-type"), fetched.content_type)]);
            }
            Ok(resp)
        })
    }
}

struct HdaAudioSink {
    running: AtomicBool,
}

impl AudioSink for HdaAudioSink {
    fn suspend(&self) {
        self.running.store(false, Ordering::Release);
        crate::hda::stop();
    }

    fn resume(&self) {
        self.running.store(true, Ordering::Release);
    }

    fn is_running(&self) -> bool {
        self.running.load(Ordering::Acquire) && crate::hda::is_ready()
    }

    fn park(&self) {
        crate::hda::stop();
    }
}

struct ActiveHdaStream {
    renderer: Box<dyn Renderer>,
    buf: Vec<f32>,
    next_refill_ns: u64,
}

static ACTIVE_STREAM_RUNNING: AtomicBool = AtomicBool::new(false);
static ACTIVE_STREAM: SpinMutex<Option<ActiveHdaStream>> = SpinMutex::new(None);

struct CranosAudioBackend;

impl AudioOutputBackend for CranosAudioBackend {
    fn open(&self, mut renderer: Box<dyn Renderer>) -> Result<Box<dyn AudioSink>, AudioError> {
        if !crate::hda::is_ready() {
            return Err(AudioError::Unsupported);
        }
        renderer.set_device_format(48_000.0, 2);
        // 40 ms stereo chunk = 1,920 frames = 3,840 f32 samples fed to Intel HDA DMA.
        let mut buf = vec![0.0f32; 1920 * 2];
        let _ = renderer.render(&mut buf);
        let _ = crate::hda::play_pcm_f32_stereo(&buf);
        let mut slot = ACTIVE_STREAM.lock();
        *slot = Some(ActiveHdaStream {
            renderer,
            buf,
            next_refill_ns: crate::cpu::now_nanos() + 36_000_000,
        });
        ACTIVE_STREAM_RUNNING.store(true, Ordering::Release);
        Ok(Box::new(HdaAudioSink {
            running: AtomicBool::new(true),
        }))
    }
}

pub(super) fn install_platform_backends() {
    set_platform_http_client(Arc::new(CranosHttpClient));
    set_platform_output(Arc::new(CranosAudioBackend));
}

/// Cooperatively pumps active `cranpose-audio` synth output into Intel HDA DMA between frames.
pub fn poll_audio() {
    if !ACTIVE_STREAM_RUNNING.load(Ordering::Acquire) {
        return;
    }
    let mut slot = ACTIVE_STREAM.lock();
    let Some(stream) = slot.as_mut() else {
        ACTIVE_STREAM_RUNNING.store(false, Ordering::Release);
        return;
    };
    let now = crate::cpu::now_nanos();
    if now < stream.next_refill_ns {
        return;
    }
    stream.buf.fill(0.0);
    let status = stream.renderer.render(&mut stream.buf);
    if matches!(status, cranpose_audio::RenderStatus::Continue) {
        let _ = crate::hda::play_pcm_f32_stereo(&stream.buf);
        stream.next_refill_ns = now + 36_000_000;
    } else {
        stream.next_refill_ns = now + 100_000_000;
    }
}

pub fn stop_audio() {
    let mut slot = ACTIVE_STREAM.lock();
    *slot = None;
    ACTIVE_STREAM_RUNNING.store(false, Ordering::Release);
    drop(slot);
    crate::hda::stop();
}
