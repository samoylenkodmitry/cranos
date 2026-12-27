//! `cranpose-services` platform providers backed by the versioned `cranos-abi` Ring-3 IPC protocol.
//!
//! Wires Cranpose's cross-platform service traits (`AudioPlayer`, `Camera` with explicit frame
//! lease release, `MicrophoneAccess` + bounded revocable microphone capture stream, `HttpClient`
//! for capability-scoped TLS HTTP, `BlobStore`, and `PreferencesStore`) strictly through
//! [`cranos_runtime::service_ipc_client::IpcServiceClient`], with zero ambient host access.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use cranos_runtime::service_ipc::HttpMethod as WireHttpMethod;
use cranos_runtime::service_ipc_client::{
    IpcServiceClient, LeasedCameraFrame, ServiceClientError, ServiceIpcTransport,
};
use cranpose::{
    AudioBus, AudioClip, AudioError, AudioPlayer, BlobStore, BlobStoreError, BytesBody, Camera,
    CameraError, CameraFrame, CameraLens, CameraLenses, CameraState, FrameFormat, HttpClient,
    HttpControl, HttpError, HttpFuture, HttpMethod, HttpProgress, HttpRequest, HttpResponse,
    LensFacing, MicrophoneAccess, MicrophonePermission, PlaybackParams, PreferencesError,
    PreferencesStore, SoundId, VoiceId, clear_platform_audio, clear_platform_blob_store,
    clear_platform_camera, clear_platform_http_client, clear_platform_preferences, http_body_ref,
    publish_camera_frame, publish_camera_lenses, publish_camera_state,
    publish_microphone_permission, set_platform_audio, set_platform_blob_store,
    set_platform_camera, set_platform_http_client, set_platform_microphone_access,
    set_platform_preferences,
};

const AUDIO_SAMPLE_RATE_HZ: u32 = 48_000;
const AUDIO_CHANNELS: u8 = 2;

const PERM_NOT_ASKED: u8 = 0;
const PERM_GRANTED: u8 = 1;
const PERM_DENIED: u8 = 2;

/// Shared synchronized `cranos-abi` IPC client handle used by all providers in a process.
pub type SharedIpcClient<T> = Arc<Mutex<IpcServiceClient<T>>>;

fn lock_client<T: ServiceIpcTransport>(
    client: &SharedIpcClient<T>,
) -> MutexGuard<'_, IpcServiceClient<T>> {
    client.lock().unwrap_or_else(|e| e.into_inner())
}

fn client_err_label(err: ServiceClientError) -> &'static str {
    match err {
        ServiceClientError::Revoked => "capability denied or revoked",
        ServiceClientError::Invalid => "invalid service IPC argument",
        ServiceClientError::NoSpace => "service quota or buffer limit exceeded",
        ServiceClientError::Again => "service resource busy or backpressured",
        ServiceClientError::Io(_) => "service transport I/O error",
        ServiceClientError::Codec(_) => "service wire codec rejected frame",
        ServiceClientError::ProtocolMismatch => "service wire protocol mismatch",
    }
}

struct AudioPlayerInner {
    next_sound: u32,
    next_voice: u64,
    clips: BTreeMap<u32, AudioClip>,
    active_lease: Option<(u64, u32)>,
    master_volume: f32,
    bus_volumes: [f32; 2],
    bus_enabled: [bool; 2],
    pcm_scratch: Vec<u8>,
}

/// Capability-scoped `cranpose_services::AudioPlayer` streaming PCM over `cranos-abi` IPC.
pub struct IpcAudioPlayer<T: ServiceIpcTransport> {
    client: SharedIpcClient<T>,
    inner: Mutex<AudioPlayerInner>,
}

impl<T: ServiceIpcTransport> IpcAudioPlayer<T> {
    /// Creates an IPC-backed audio player sharing `client`.
    pub fn new(client: SharedIpcClient<T>) -> Self {
        Self {
            client,
            inner: Mutex::new(AudioPlayerInner {
                next_sound: 0,
                next_voice: 0,
                clips: BTreeMap::new(),
                active_lease: None,
                master_volume: 1.0,
                bus_volumes: [1.0, 1.0],
                bus_enabled: [true, true],
                pcm_scratch: Vec::new(),
            }),
        }
    }

    /// Returns the currently open kernel audio stream lease ID, if any.
    pub fn active_lease_id(&self) -> Option<u64> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .active_lease
            .map(|(id, _)| id)
    }

    /// Explicitly closes any open kernel audio stream lease.
    pub fn close_stream(&self) {
        let lease = self
            .inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .active_lease
            .take();
        if let Some((lease_id, _)) = lease {
            let _ = lock_client(&self.client).audio_close(lease_id);
        }
    }

    fn write_clip(&self, id: SoundId, params: PlaybackParams) -> bool {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let Some(clip) = inner.clips.get(&id.raw()).cloned() else {
            return false;
        };
        let bus_idx = params.bus.index();
        if !inner.bus_enabled[bus_idx] {
            return true;
        }
        let gain =
            (inner.master_volume * inner.bus_volumes[bus_idx] * params.volume).clamp(0.0, 1.0);
        let (lease_id, max_chunk_bytes) = match inner.active_lease {
            Some(active) => active,
            None => {
                match lock_client(&self.client).audio_open(AUDIO_SAMPLE_RATE_HZ, AUDIO_CHANNELS) {
                    Ok(opened) => {
                        inner.active_lease = Some(opened);
                        opened
                    }
                    Err(_) => return false,
                }
            }
        };
        let max_chunk = (max_chunk_bytes as usize) & !3;
        if max_chunk < 4 {
            return false;
        }
        encode_clip_s16le_stereo(&clip, gain, &mut inner.pcm_scratch);
        let mut ipc = lock_client(&self.client);
        for chunk in inner.pcm_scratch.chunks(max_chunk) {
            if ipc.audio_write(lease_id, chunk).is_err() {
                drop(ipc);
                inner.active_lease = None;
                return false;
            }
        }
        true
    }
}

fn encode_clip_s16le_stereo(clip: &AudioClip, gain: f32, out: &mut Vec<u8>) {
    out.clear();
    let samples = clip.samples();
    let ch = usize::from(clip.channels());
    if ch == 1 {
        out.reserve(samples.len().saturating_mul(4));
        for &s in samples {
            let v = ((s * gain).clamp(-1.0, 1.0) * 32767.0) as i16;
            let bytes = v.to_le_bytes();
            out.extend_from_slice(&bytes);
            out.extend_from_slice(&bytes);
        }
    } else {
        let frames = samples.len() / 2;
        out.reserve(frames.saturating_mul(4));
        for pair in samples.as_chunks::<2>().0 {
            let l = ((pair[0] * gain).clamp(-1.0, 1.0) * 32767.0) as i16;
            let r = ((pair[1] * gain).clamp(-1.0, 1.0) * 32767.0) as i16;
            out.extend_from_slice(&l.to_le_bytes());
            out.extend_from_slice(&r.to_le_bytes());
        }
    }
}

impl<T: ServiceIpcTransport> Drop for IpcAudioPlayer<T> {
    fn drop(&mut self) {
        self.close_stream();
    }
}

impl<T: ServiceIpcTransport + Send + Sync + 'static> AudioPlayer for IpcAudioPlayer<T> {
    fn load_clip(&self, clip: AudioClip) -> Result<SoundId, AudioError> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.next_sound = inner.next_sound.saturating_add(1);
        let raw = inner.next_sound;
        inner.clips.insert(raw, clip);
        Ok(SoundId::from_raw(raw))
    }

    fn unload(&self, id: SoundId) {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clips
            .remove(&id.raw());
    }

    fn play(&self, id: SoundId, params: PlaybackParams) {
        let _ = self.write_clip(id, params);
    }

    fn play_loop(&self, id: SoundId, params: PlaybackParams) -> VoiceId {
        if !id.is_valid() || !self.write_clip(id, params) {
            return VoiceId::NONE;
        }
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.next_voice = inner.next_voice.saturating_add(1);
        VoiceId::from_raw(inner.next_voice)
    }

    fn stop(&self, _id: SoundId) {
        self.close_stream();
    }

    fn stop_voice(&self, _voice: VoiceId) {
        self.close_stream();
    }

    fn stop_all(&self) {
        self.close_stream();
    }

    fn set_master_volume(&self, volume: f32) {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .master_volume = if volume.is_finite() {
            volume.clamp(0.0, 1.0)
        } else {
            1.0
        };
    }

    fn master_volume(&self) -> f32 {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .master_volume
    }

    fn set_bus_volume(&self, bus: AudioBus, volume: f32) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.bus_volumes[bus.index()] = if volume.is_finite() {
            volume.clamp(0.0, 1.0)
        } else {
            1.0
        };
    }

    fn bus_volume(&self, bus: AudioBus) -> f32 {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .bus_volumes[bus.index()]
    }

    fn set_bus_enabled(&self, bus: AudioBus, enabled: bool) {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .bus_enabled[bus.index()] = enabled;
    }

    fn bus_enabled(&self, bus: AudioBus) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .bus_enabled[bus.index()]
    }

    fn suspend(&self) {
        self.close_stream();
    }
}

/// Explicitly releasable camera frame lease returned by [`IpcCameraProvider::acquire_leased_frame`].
///
/// Call [`Self::release`] to return the frame deterministically over `cranos-abi` IPC and verify
/// the kernel acknowledgement; dropping the guard also releases the frame as a fail-safe.
pub struct LeasedFrameGuard<T: ServiceIpcTransport> {
    client: SharedIpcClient<T>,
    frame: LeasedCameraFrame,
    released: bool,
}

impl<T: ServiceIpcTransport> LeasedFrameGuard<T> {
    /// Returns the underlying leased camera frame metadata and pixel bytes.
    pub fn frame(&self) -> &LeasedCameraFrame {
        &self.frame
    }

    /// Explicitly releases this frame lease back to the kernel camera pool.
    pub fn release(mut self) -> Result<(), ServiceClientError> {
        self.released = true;
        lock_client(&self.client).camera_release_frame(self.frame.lease_id, self.frame.frame_id)
    }
}

impl<T: ServiceIpcTransport> Drop for LeasedFrameGuard<T> {
    fn drop(&mut self) {
        if !self.released {
            self.released = true;
            let _ = lock_client(&self.client)
                .camera_release_frame(self.frame.lease_id, self.frame.frame_id);
        }
    }
}

struct CameraSessionInner {
    device_id: u32,
    device_label: String,
    active_lease: Option<(u64, u32)>,
}

/// Capability-scoped `cranpose_services::Camera` backed by explicit `cranos-abi` frame leases.
pub struct IpcCameraProvider<T: ServiceIpcTransport> {
    client: SharedIpcClient<T>,
    inner: Mutex<CameraSessionInner>,
}

impl<T: ServiceIpcTransport> IpcCameraProvider<T> {
    /// Creates a camera provider bound to `device_id`.
    pub fn new(
        client: SharedIpcClient<T>,
        device_id: u32,
        device_label: impl Into<String>,
    ) -> Self {
        Self {
            client,
            inner: Mutex::new(CameraSessionInner {
                device_id,
                device_label: device_label.into(),
                active_lease: None,
            }),
        }
    }

    /// Returns the active kernel camera lease ID, if running.
    pub fn active_lease_id(&self) -> Option<u64> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .active_lease
            .map(|(id, _)| id)
    }

    /// Acquires one leased frame that the caller owns until [`LeasedFrameGuard::release`] (or drop).
    pub fn acquire_leased_frame(&self) -> Result<LeasedFrameGuard<T>, CameraError> {
        let lease_id = self
            .active_lease_id()
            .ok_or_else(|| CameraError::Failed(String::from("camera session not started")))?;
        let frame = lock_client(&self.client)
            .camera_acquire_frame(lease_id)
            .map_err(|err| CameraError::Failed(String::from(client_err_label(err))))?;
        Ok(LeasedFrameGuard {
            client: Arc::clone(&self.client),
            frame,
            released: false,
        })
    }

    /// Acquires the next leased frame, publishes it to `cranpose::publish_camera_frame`, and
    /// immediately releases the frame lease explicitly back to the kernel pool.
    pub fn poll_and_publish_frame(&self, format: FrameFormat) -> Result<u64, CameraError> {
        let guard = self.acquire_leased_frame()?;
        let seq = guard.frame().seq;
        let published = CameraFrame::new(
            guard.frame().width,
            guard.frame().height,
            format,
            0,
            seq,
            guard.frame().bytes.clone(),
        )
        .ok_or_else(|| CameraError::Failed(String::from("camera frame size mismatch")))?;
        publish_camera_frame(published);
        guard
            .release()
            .map_err(|err| CameraError::Failed(String::from(client_err_label(err))))?;
        Ok(seq)
    }
}

impl<T: ServiceIpcTransport> Drop for IpcCameraProvider<T> {
    fn drop(&mut self) {
        let lease = self
            .inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .active_lease
            .take();
        if let Some((lease_id, _)) = lease {
            let _ = lock_client(&self.client).camera_release_lease(lease_id);
        }
    }
}

impl<T: ServiceIpcTransport + Send + Sync + 'static> Camera for IpcCameraProvider<T> {
    fn start(&self) -> Result<(), CameraError> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.active_lease.is_some() {
            return Ok(());
        }
        publish_camera_state(CameraState::Starting);
        let opened = lock_client(&self.client)
            .camera_acquire_lease(inner.device_id)
            .map_err(|err| {
                let cam_err = match err {
                    ServiceClientError::Revoked => CameraError::PermissionDenied,
                    _ => CameraError::Failed(String::from(client_err_label(err))),
                };
                publish_camera_state(CameraState::Failed(cam_err.clone()));
                cam_err
            })?;
        inner.active_lease = Some(opened);
        let lens_id = format!("uvc-{}", inner.device_id);
        publish_camera_lenses(CameraLenses {
            lenses: vec![CameraLens {
                id: lens_id.clone(),
                name: inner.device_label.clone(),
                facing: LensFacing::External,
            }],
            active: Some(lens_id),
        });
        publish_camera_state(CameraState::Running {
            device: inner.device_label.clone(),
        });
        Ok(())
    }

    fn stop(&self) {
        let lease = self
            .inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .active_lease
            .take();
        if let Some((lease_id, _)) = lease {
            let _ = lock_client(&self.client).camera_release_lease(lease_id);
        }
        publish_camera_state(CameraState::Stopped);
    }

    fn lenses(&self) -> Vec<CameraLens> {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        vec![CameraLens {
            id: format!("uvc-{}", inner.device_id),
            name: inner.device_label.clone(),
            facing: LensFacing::External,
        }]
    }

    fn lens(&self) -> Option<String> {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner
            .active_lease
            .map(|_| format!("uvc-{}", inner.device_id))
    }
}

/// Capability-scoped `cranpose_services::MicrophoneAccess` and revocable stream opener over IPC.
pub struct IpcMicrophoneProvider<T: ServiceIpcTransport> {
    client: SharedIpcClient<T>,
    permission: Arc<AtomicU8>,
    active_streams: Arc<AtomicUsize>,
    revocations_observed: Arc<AtomicU64>,
}

impl<T: ServiceIpcTransport> IpcMicrophoneProvider<T> {
    /// Creates a microphone provider starting in `NotAsked` until an open succeeds or fails.
    pub fn new(client: SharedIpcClient<T>) -> Self {
        Self {
            client,
            permission: Arc::new(AtomicU8::new(PERM_NOT_ASKED)),
            active_streams: Arc::new(AtomicUsize::new(0)),
            revocations_observed: Arc::new(AtomicU64::new(0)),
        }
    }

    /// Returns `true` while at least one unrevoked microphone capture stream is open.
    pub fn is_capture_active(&self) -> bool {
        self.active_streams.load(Ordering::Acquire) > 0
    }

    /// Returns how many mid-stream or open revocations have been observed.
    pub fn revocations_observed(&self) -> u64 {
        self.revocations_observed.load(Ordering::Acquire)
    }

    /// Opens a bounded, revocable microphone capture stream over `cranos-abi` IPC.
    pub fn open_stream(&self) -> Result<IpcMicStreamHandle<T>, ServiceClientError> {
        match lock_client(&self.client).mic_open() {
            Ok((lease_id, max_chunk_bytes)) => {
                self.permission.store(PERM_GRANTED, Ordering::Release);
                self.active_streams.fetch_add(1, Ordering::AcqRel);
                publish_microphone_permission();
                Ok(IpcMicStreamHandle {
                    client: Arc::clone(&self.client),
                    permission: Arc::clone(&self.permission),
                    active_streams: Arc::clone(&self.active_streams),
                    revocations_observed: Arc::clone(&self.revocations_observed),
                    lease_id,
                    max_chunk_bytes,
                    closed: AtomicBool::new(false),
                    revoked: AtomicBool::new(false),
                })
            }
            Err(err) => {
                if err.is_revoked() {
                    self.permission.store(PERM_DENIED, Ordering::Release);
                    self.revocations_observed.fetch_add(1, Ordering::AcqRel);
                    publish_microphone_permission();
                }
                Err(err)
            }
        }
    }
}

impl<T: ServiceIpcTransport + Send + Sync + 'static> MicrophoneAccess for IpcMicrophoneProvider<T> {
    fn permission(&self) -> MicrophonePermission {
        match self.permission.load(Ordering::Acquire) {
            PERM_GRANTED => MicrophonePermission::Granted,
            PERM_DENIED => MicrophonePermission::Denied,
            _ => MicrophonePermission::NotAsked,
        }
    }

    fn request(&self) {
        publish_microphone_permission();
    }

    fn open_settings(&self) {}
}

/// Live bounded, revocable microphone capture stream over `cranos-abi` IPC.
pub struct IpcMicStreamHandle<T: ServiceIpcTransport> {
    client: SharedIpcClient<T>,
    permission: Arc<AtomicU8>,
    active_streams: Arc<AtomicUsize>,
    revocations_observed: Arc<AtomicU64>,
    lease_id: u64,
    max_chunk_bytes: u32,
    closed: AtomicBool,
    revoked: AtomicBool,
}

impl<T: ServiceIpcTransport> IpcMicStreamHandle<T> {
    /// Returns the kernel lease ID of this microphone stream.
    pub fn lease_id(&self) -> u64 {
        self.lease_id
    }

    /// Maximum bytes allowed per read chunk by the kernel grant.
    pub fn max_chunk_bytes(&self) -> u32 {
        self.max_chunk_bytes
    }

    /// Returns `true` while this stream is open and has not been revoked.
    pub fn is_active(&self) -> bool {
        !self.closed.load(Ordering::Acquire) && !self.revoked.load(Ordering::Acquire)
    }

    /// Returns `true` once mid-stream kernel revocation has been observed.
    pub fn is_revoked(&self) -> bool {
        self.revoked.load(Ordering::Acquire)
    }

    /// Reads captured S16LE PCM samples into `dst`, failing closed with
    /// [`ServiceClientError::Revoked`] immediately once revoked (zero samples leaked post-revoke).
    pub fn read_pcm(&self, dst: &mut [u8]) -> Result<usize, ServiceClientError> {
        if self.revoked.load(Ordering::Acquire) || self.closed.load(Ordering::Acquire) {
            return Err(ServiceClientError::Revoked);
        }
        let res = lock_client(&self.client).mic_read_into(self.lease_id, dst);
        if let Err(ServiceClientError::Revoked) = res {
            self.mark_revoked();
        }
        res
    }

    /// Explicitly closes the microphone stream and drops the active capture indicator.
    pub fn close(self) -> Result<(), ServiceClientError> {
        if self.closed.swap(true, Ordering::AcqRel) {
            return Ok(());
        }
        if !self.revoked.load(Ordering::Acquire) {
            self.active_streams.fetch_sub(1, Ordering::AcqRel);
            lock_client(&self.client).mic_close(self.lease_id)
        } else {
            Ok(())
        }
    }

    fn mark_revoked(&self) {
        if !self.revoked.swap(true, Ordering::AcqRel) {
            self.permission.store(PERM_DENIED, Ordering::Release);
            self.revocations_observed.fetch_add(1, Ordering::AcqRel);
            if !self.closed.swap(true, Ordering::AcqRel) {
                self.active_streams.fetch_sub(1, Ordering::AcqRel);
            }
            publish_microphone_permission();
        }
    }
}

impl<T: ServiceIpcTransport> Drop for IpcMicStreamHandle<T> {
    fn drop(&mut self) {
        if !self.closed.swap(true, Ordering::AcqRel) && !self.revoked.load(Ordering::Acquire) {
            self.active_streams.fetch_sub(1, Ordering::AcqRel);
            let _ = lock_client(&self.client).mic_close(self.lease_id);
        }
    }
}

/// Capability-scoped `cranpose_services::HttpClient` sending strictly `https://` requests over IPC.
pub struct IpcHttpClient<T: ServiceIpcTransport> {
    client: SharedIpcClient<T>,
}

impl<T: ServiceIpcTransport> IpcHttpClient<T> {
    /// Creates a TLS-only IPC HTTP client sharing `client`.
    pub fn new(client: SharedIpcClient<T>) -> Self {
        Self { client }
    }
}

impl<T: ServiceIpcTransport + Send + Sync + 'static> HttpClient for IpcHttpClient<T> {
    fn send<'a>(
        &'a self,
        request: &'a HttpRequest,
        control: HttpControl,
    ) -> HttpFuture<'a, HttpResponse> {
        Box::pin(async move {
            if control.is_cancelled() {
                return Err(HttpError::Cancelled);
            }
            let wire_method = match request.method {
                HttpMethod::Get => WireHttpMethod::Get,
                HttpMethod::Head => WireHttpMethod::Head,
                HttpMethod::Post => WireHttpMethod::Post,
                HttpMethod::Put => WireHttpMethod::Put,
                HttpMethod::Delete => WireHttpMethod::Delete,
                HttpMethod::Propfind => {
                    return Err(HttpError::RequestFailed {
                        url: request.url.clone(),
                        message: String::from("unsupported HTTP method over TLS IPC"),
                    });
                }
            };
            let mut headers = request.headers.clone();
            if let Some(offset) = request.resume_from {
                headers.push((String::from("Range"), format!("bytes={offset}-")));
            }
            let body = request.body.as_deref().unwrap_or(&[]);
            let reply = lock_client(&self.client)
                .tls_https_url_request(wire_method, &request.url, &headers, body)
                .map_err(|err| HttpError::RequestFailed {
                    url: request.url.clone(),
                    message: String::from(client_err_label(err)),
                })?;
            let total = reply.body.len() as u64;
            control.report(HttpProgress {
                transferred: total,
                total: Some(total),
            });
            let lower_headers = reply
                .headers
                .into_iter()
                .map(|(k, v)| (k.to_ascii_lowercase(), v))
                .collect();
            let resp = HttpResponse::new(
                request.url.clone(),
                reply.status_code,
                http_body_ref(BytesBody::new(reply.body)),
            )
            .with_headers(lower_headers)
            .with_content_length(Some(total));
            Ok(resp)
        })
    }
}

/// Capability-scoped `cranpose_services::BlobStore` backed by private-namespace `ScopedStorage` IPC.
pub struct IpcBlobStore<T: ServiceIpcTransport> {
    client: SharedIpcClient<T>,
}

impl<T: ServiceIpcTransport> IpcBlobStore<T> {
    /// Creates a scoped binary blob store sharing `client`.
    pub fn new(client: SharedIpcClient<T>) -> Self {
        Self { client }
    }
}

fn map_blob_err(err: ServiceClientError, segment: &str) -> BlobStoreError {
    match err {
        ServiceClientError::Invalid => BlobStoreError::InvalidKey(String::from(segment)),
        other => BlobStoreError::Io(String::from(client_err_label(other))),
    }
}

impl<T: ServiceIpcTransport + Send + Sync + 'static> BlobStore for IpcBlobStore<T> {
    fn read(&self, namespace: &str, key: &str) -> Result<Option<Vec<u8>>, BlobStoreError> {
        lock_client(&self.client)
            .storage_ns_read(namespace, key)
            .map_err(|err| map_blob_err(err, key))
    }

    fn write(&self, namespace: &str, key: &str, data: &[u8]) -> Result<(), BlobStoreError> {
        lock_client(&self.client)
            .storage_ns_write(namespace, key, data)
            .map_err(|err| map_blob_err(err, key))
    }

    fn remove(&self, namespace: &str, key: &str) -> Result<(), BlobStoreError> {
        lock_client(&self.client)
            .storage_ns_delete(namespace, key)
            .map_err(|err| map_blob_err(err, key))
    }

    fn list_keys(&self, namespace: &str) -> Result<Vec<String>, BlobStoreError> {
        lock_client(&self.client)
            .storage_ns_list(namespace)
            .map_err(|err| map_blob_err(err, namespace))
    }
}

/// Capability-scoped `cranpose_services::PreferencesStore` bound to one granted namespace over IPC.
pub struct IpcPreferencesStore<T: ServiceIpcTransport> {
    client: SharedIpcClient<T>,
    namespace: String,
}

impl<T: ServiceIpcTransport> IpcPreferencesStore<T> {
    /// Creates a scoped preferences store for `namespace`.
    pub fn new(client: SharedIpcClient<T>, namespace: impl Into<String>) -> Self {
        Self {
            client,
            namespace: namespace.into(),
        }
    }
}

impl<T: ServiceIpcTransport + Send + Sync + 'static> PreferencesStore for IpcPreferencesStore<T> {
    fn get(&self, key: &str) -> Option<String> {
        lock_client(&self.client)
            .prefs_get(&self.namespace, key)
            .ok()
            .flatten()
    }

    fn set(&self, key: &str, value: &str) -> Result<(), PreferencesError> {
        lock_client(&self.client)
            .prefs_set(&self.namespace, key, value)
            .map_err(|err| PreferencesError::Io(String::from(client_err_label(err))))
    }

    fn remove(&self, key: &str) -> Result<(), PreferencesError> {
        lock_client(&self.client)
            .prefs_remove(&self.namespace, key)
            .map_err(|err| PreferencesError::Io(String::from(client_err_label(err))))
    }

    fn keys(&self) -> Vec<String> {
        lock_client(&self.client)
            .prefs_keys(&self.namespace)
            .unwrap_or_default()
    }

    fn clear(&self) -> Result<(), PreferencesError> {
        let keys = self.keys();
        for key in keys {
            self.remove(&key)?;
        }
        Ok(())
    }
}

/// Configuration used to register a full set of IPC-backed `cranpose-services` providers.
#[derive(Clone, Debug)]
pub struct IpcServicesConfig {
    pub camera_device_id: u32,
    pub camera_device_label: String,
    pub preferences_namespace: String,
}

/// Installed set of `cranpose-services` providers all sharing one versioned `cranos-abi` client.
pub struct IpcServicesBundle<T: ServiceIpcTransport> {
    pub audio: Arc<IpcAudioPlayer<T>>,
    pub camera: Arc<IpcCameraProvider<T>>,
    pub mic: Arc<IpcMicrophoneProvider<T>>,
    pub http: Arc<IpcHttpClient<T>>,
    pub blobs: Arc<IpcBlobStore<T>>,
    pub prefs: Arc<IpcPreferencesStore<T>>,
}

/// Installs all 6 IPC-backed `cranpose-services` providers globally into Cranpose's registries.
pub fn install_ipc_services<T: ServiceIpcTransport + Send + Sync + 'static>(
    client: SharedIpcClient<T>,
    cfg: IpcServicesConfig,
) -> IpcServicesBundle<T> {
    let audio = Arc::new(IpcAudioPlayer::new(Arc::clone(&client)));
    let camera = Arc::new(IpcCameraProvider::new(
        Arc::clone(&client),
        cfg.camera_device_id,
        cfg.camera_device_label,
    ));
    let mic = Arc::new(IpcMicrophoneProvider::new(Arc::clone(&client)));
    let http = Arc::new(IpcHttpClient::new(Arc::clone(&client)));
    let blobs = Arc::new(IpcBlobStore::new(Arc::clone(&client)));
    let prefs = Arc::new(IpcPreferencesStore::new(client, cfg.preferences_namespace));

    set_platform_audio(Arc::clone(&audio) as Arc<dyn AudioPlayer>);
    set_platform_camera(Arc::clone(&camera) as Arc<dyn Camera>);
    set_platform_microphone_access(Some(Arc::clone(&mic) as Arc<dyn MicrophoneAccess>));
    set_platform_http_client(Arc::clone(&http) as Arc<dyn HttpClient>);
    set_platform_blob_store(Arc::clone(&blobs) as Arc<dyn BlobStore>);
    set_platform_preferences(Arc::clone(&prefs) as Arc<dyn PreferencesStore>);

    IpcServicesBundle {
        audio,
        camera,
        mic,
        http,
        blobs,
        prefs,
    }
}

/// Clears all IPC-backed `cranpose-services` platform registries (tests and teardown).
pub fn uninstall_ipc_services() {
    clear_platform_audio();
    clear_platform_camera();
    set_platform_microphone_access(None);
    clear_platform_http_client();
    clear_platform_blob_store();
    clear_platform_preferences();
}
