use alloc::vec;
use alloc::vec::Vec;
use rand_core::{CryptoRng, Error as RandError, RngCore};

use crate::sync::SpinMutex;
use cranos_runtime::kernel_wifi_pci_naga_tls_hotpath::{
    TLS_LEAF_DER_INITIAL_CAP, reset_tls_leaf_der,
};

const TLS_RX_RECORD_CAP: usize = 32_768;
const TLS_TX_RECORD_CAP: usize = 8_192;

struct TlsScratch {
    rx_rec: Vec<u8>,
    tx_rec: Vec<u8>,
    leaf_der: Vec<u8>,
}

static TLS_SCRATCH_POOL: SpinMutex<Option<TlsScratch>> = SpinMutex::new(None);

pub(super) struct TlsScratchGuard(Option<TlsScratch>);

impl TlsScratchGuard {
    pub(super) fn acquire() -> Self {
        let existing = TLS_SCRATCH_POOL.lock().take();
        let scratch = existing.unwrap_or_else(|| TlsScratch {
            rx_rec: vec![0u8; TLS_RX_RECORD_CAP],
            tx_rec: vec![0u8; TLS_TX_RECORD_CAP],
            leaf_der: Vec::with_capacity(TLS_LEAF_DER_INITIAL_CAP),
        });
        Self(Some(scratch))
    }

    pub(super) fn buffers_mut(&mut self) -> (&mut [u8], &mut [u8], &mut Vec<u8>) {
        let s = self.0.as_mut().expect("TlsScratchGuard active");
        (&mut s.rx_rec, &mut s.tx_rec, &mut s.leaf_der)
    }
}

impl Drop for TlsScratchGuard {
    fn drop(&mut self) {
        if let Some(mut scratch) = self.0.take() {
            scratch.rx_rec.fill(0);
            scratch.tx_rec.fill(0);
            reset_tls_leaf_der(&mut scratch.leaf_der);
            let mut slot = TLS_SCRATCH_POOL.lock();
            if slot.is_none() {
                *slot = Some(scratch);
            }
        }
    }
}

pub(super) struct Random;

impl RngCore for Random {
    fn next_u32(&mut self) -> u32 {
        u32::from_le_bytes(crate::pal::random())
    }

    fn next_u64(&mut self) -> u64 {
        u64::from_le_bytes(crate::pal::random())
    }

    fn fill_bytes(&mut self, dest: &mut [u8]) {
        let _ = crate::pal::fill_random(dest);
    }

    fn try_fill_bytes(&mut self, dest: &mut [u8]) -> Result<(), RandError> {
        self.fill_bytes(dest);
        Ok(())
    }
}

impl CryptoRng for Random {}
