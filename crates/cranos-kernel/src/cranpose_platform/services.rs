use alloc::string::String;
use alloc::sync::Arc;

use cranos_runtime::kernel_naga_net_input_pal_hotpath::unix_ns_to_ms_clamped;
use cranpose_audio::backend::set_platform_input;
use cranpose_services::blob_store::set_platform_blob_store;
use cranpose_services::clock::{ClockProvider, set_platform_clock};
use cranpose_services::entropy::{EntropyError, EntropyProvider, set_platform_entropy};
use cranpose_services::push::{PushPlatform, PushProvider, PushToken, set_platform_push_provider};
use cranpose_services::sockets::set_platform_sockets;

use crate::{cpu, local_time, pal};

use super::audio_input::CranosAudioInputBackend;
use super::blob_store::CranosBlobStore;
use super::sockets::CranosSocketProvider;

struct CranosClockProvider;

impl ClockProvider for CranosClockProvider {
    fn unix_time_ms(&self) -> u64 {
        unix_ns_to_ms_clamped(local_time::unix_now_ns(), local_time::unix_or_built())
    }

    fn monotonic_nanos(&self) -> u64 {
        cpu::now_nanos()
    }
}

struct CranosEntropyProvider;

impl EntropyProvider for CranosEntropyProvider {
    fn fill_bytes(&self, out: &mut [u8]) -> Result<(), EntropyError> {
        pal::fill_random(out).map_err(|err| EntropyError::Unavailable(String::from(err)))
    }
}

struct CranosPushProvider;

impl PushProvider for CranosPushProvider {
    fn current_token(&self) -> Option<PushToken> {
        None
    }

    fn request_registration(&self) {}

    fn platform(&self) -> PushPlatform {
        PushPlatform::LocalOnly
    }
}

/// Installs all CranOS backends for Cranpose's unified platform services.
pub fn install() {
    set_platform_sockets(Arc::new(CranosSocketProvider));
    set_platform_clock(Arc::new(CranosClockProvider));
    set_platform_entropy(Arc::new(CranosEntropyProvider));
    set_platform_blob_store(Arc::new(CranosBlobStore));
    set_platform_push_provider(Arc::new(CranosPushProvider));
    set_platform_input(Arc::new(CranosAudioInputBackend));
}
