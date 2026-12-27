//! Pure-Rust bare-metal TLS 1.3 client with Mozilla root CA X.509 verification.
//!
//! Uses `embedded-tls` (blocking, zero C, zero `getrandom`) with `rustls-webpki` and
//! `webpki-roots`, pure-Rust RustCrypto signature verifiers (ECDSA P-256/P-384, Ed25519,
//! RSA PKCS#1 v1.5, RSA-PSS), CMOS RTC UTC validity checks and the random source of the kernel.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;
use digest::Digest;
use embedded_io::ErrorType;
use embedded_io_async::{Read as AsyncRead, Write as AsyncWrite};
use embedded_tls::{
    Aes128GcmSha256, Aes256GcmSha384, CertificateEntryRef, CertificateRef, CertificateVerifyRef,
    CryptoProvider, SignatureScheme, TlsCipherSuite, TlsConfig, TlsConnection, TlsContext,
    TlsError, TlsVerifier,
};
use rand_core::{CryptoRng, Error as RandError, RngCore};
use rsa::pkcs1::DecodeRsaPublicKey;
use rustls_pki_types::{
    AlgorithmIdentifier, CertificateDer, InvalidSignature, ServerName,
    SignatureVerificationAlgorithm, UnixTime, alg_id,
};
use sha2::{Sha256, Sha384, Sha512};
use signature::Verifier;
use webpki::{EndEntityCert, KeyUsage};

use crate::cpu;
use crate::local_time;
use crate::net::AsyncTcpStream;
use crate::sync::SpinMutex;
use cranos_runtime::http_wire::{TLS13_VERIFY_MSG_MAX, build_tls13_certificate_verify_msg};
use cranos_runtime::kernel_mmio_snap_tls_hotpath::{
    TlsHostBuf, tls_next_read_take, tls_read_deadline_ns, write_tls_connect_err_into,
};
use cranos_runtime::kernel_prep_bulk_worker_tls_hotpath::{
    tcp_io_error_kind_label, tls_bounded_read_cap,
};
use cranos_runtime::kernel_wifi_pci_naga_tls_hotpath::{
    TLS_LEAF_DER_INITIAL_CAP, format_tls13_failed_err, reset_tls_leaf_der,
};

const TLS_RX_RECORD_CAP: usize = 32_768;
const TLS_TX_RECORD_CAP: usize = 8_192;
const MAX_STACK_INTERMEDIATES: usize = 8;

struct TlsScratch {
    rx_rec: Vec<u8>,
    tx_rec: Vec<u8>,
    leaf_der: Vec<u8>,
}

static TLS_SCRATCH_POOL: SpinMutex<Option<TlsScratch>> = SpinMutex::new(None);

struct TlsScratchGuard(Option<TlsScratch>);

impl TlsScratchGuard {
    fn acquire() -> Self {
        let existing = TLS_SCRATCH_POOL.lock().take();
        let scratch = existing.unwrap_or_else(|| TlsScratch {
            rx_rec: vec![0u8; TLS_RX_RECORD_CAP],
            tx_rec: vec![0u8; TLS_TX_RECORD_CAP],
            leaf_der: Vec::with_capacity(TLS_LEAF_DER_INITIAL_CAP),
        });
        Self(Some(scratch))
    }

    fn buffers_mut(&mut self) -> (&mut [u8], &mut [u8], &mut Vec<u8>) {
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

struct Random;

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

// ---- Pure-Rust SignatureVerificationAlgorithm adapters for rustls-webpki ----

macro_rules! rsa_pkcs1_alg {
    ($name:ident, $hash:ty, $sig_oid:expr) => {
        #[derive(Debug)]
        struct $name;
        impl SignatureVerificationAlgorithm for $name {
            fn public_key_alg_id(&self) -> AlgorithmIdentifier {
                alg_id::RSA_ENCRYPTION
            }
            fn signature_alg_id(&self) -> AlgorithmIdentifier {
                $sig_oid
            }
            fn verify_signature(
                &self,
                public_key: &[u8],
                message: &[u8],
                signature: &[u8],
            ) -> Result<(), InvalidSignature> {
                let pk =
                    rsa::RsaPublicKey::from_pkcs1_der(public_key).map_err(|_| InvalidSignature)?;
                let vk = rsa::pkcs1v15::VerifyingKey::<$hash>::new(pk);
                let sig =
                    rsa::pkcs1v15::Signature::try_from(signature).map_err(|_| InvalidSignature)?;
                vk.verify(message, &sig).map_err(|_| InvalidSignature)
            }
        }
    };
}

macro_rules! rsa_pss_alg {
    ($name:ident, $hash:ty, $sig_oid:expr) => {
        #[derive(Debug)]
        struct $name;
        impl SignatureVerificationAlgorithm for $name {
            fn public_key_alg_id(&self) -> AlgorithmIdentifier {
                alg_id::RSA_ENCRYPTION
            }
            fn signature_alg_id(&self) -> AlgorithmIdentifier {
                $sig_oid
            }
            fn verify_signature(
                &self,
                public_key: &[u8],
                message: &[u8],
                signature: &[u8],
            ) -> Result<(), InvalidSignature> {
                let pk =
                    rsa::RsaPublicKey::from_pkcs1_der(public_key).map_err(|_| InvalidSignature)?;
                let vk = rsa::pss::VerifyingKey::<$hash>::new(pk);
                let sig = rsa::pss::Signature::try_from(signature).map_err(|_| InvalidSignature)?;
                vk.verify(message, &sig).map_err(|_| InvalidSignature)
            }
        }
    };
}

rsa_pkcs1_alg!(RsaPkcs1Sha256, Sha256, alg_id::RSA_PKCS1_SHA256);
rsa_pkcs1_alg!(RsaPkcs1Sha384, Sha384, alg_id::RSA_PKCS1_SHA384);
rsa_pkcs1_alg!(RsaPkcs1Sha512, Sha512, alg_id::RSA_PKCS1_SHA512);
rsa_pss_alg!(RsaPssSha256, Sha256, alg_id::RSA_PSS_SHA256);
rsa_pss_alg!(RsaPssSha384, Sha384, alg_id::RSA_PSS_SHA384);
rsa_pss_alg!(RsaPssSha512, Sha512, alg_id::RSA_PSS_SHA512);

#[derive(Debug)]
struct EcdsaP256Sha256;
impl SignatureVerificationAlgorithm for EcdsaP256Sha256 {
    fn public_key_alg_id(&self) -> AlgorithmIdentifier {
        alg_id::ECDSA_P256
    }
    fn signature_alg_id(&self) -> AlgorithmIdentifier {
        alg_id::ECDSA_SHA256
    }
    fn verify_signature(
        &self,
        public_key: &[u8],
        message: &[u8],
        signature: &[u8],
    ) -> Result<(), InvalidSignature> {
        let vk =
            p256::ecdsa::VerifyingKey::from_sec1_bytes(public_key).map_err(|_| InvalidSignature)?;
        let sig = p256::ecdsa::DerSignature::from_bytes(signature).map_err(|_| InvalidSignature)?;
        vk.verify(message, &sig).map_err(|_| InvalidSignature)
    }
}

#[derive(Debug)]
struct EcdsaP384Sha384;
impl SignatureVerificationAlgorithm for EcdsaP384Sha384 {
    fn public_key_alg_id(&self) -> AlgorithmIdentifier {
        alg_id::ECDSA_P384
    }
    fn signature_alg_id(&self) -> AlgorithmIdentifier {
        alg_id::ECDSA_SHA384
    }
    fn verify_signature(
        &self,
        public_key: &[u8],
        message: &[u8],
        signature: &[u8],
    ) -> Result<(), InvalidSignature> {
        let vk =
            p384::ecdsa::VerifyingKey::from_sec1_bytes(public_key).map_err(|_| InvalidSignature)?;
        let sig = p384::ecdsa::DerSignature::from_bytes(signature).map_err(|_| InvalidSignature)?;
        vk.verify(message, &sig).map_err(|_| InvalidSignature)
    }
}

#[derive(Debug)]
struct Ed25519Alg;
impl SignatureVerificationAlgorithm for Ed25519Alg {
    fn public_key_alg_id(&self) -> AlgorithmIdentifier {
        alg_id::ED25519
    }
    fn signature_alg_id(&self) -> AlgorithmIdentifier {
        alg_id::ED25519
    }
    fn verify_signature(
        &self,
        public_key: &[u8],
        message: &[u8],
        signature: &[u8],
    ) -> Result<(), InvalidSignature> {
        let key_bytes: [u8; 32] = public_key.try_into().map_err(|_| InvalidSignature)?;
        let vk =
            ed25519_dalek::VerifyingKey::from_bytes(&key_bytes).map_err(|_| InvalidSignature)?;
        let sig = ed25519_dalek::Signature::from_slice(signature).map_err(|_| InvalidSignature)?;
        vk.verify(message, &sig).map_err(|_| InvalidSignature)
    }
}

static ALL_ALGS: &[&dyn SignatureVerificationAlgorithm] = &[
    &EcdsaP256Sha256,
    &EcdsaP384Sha384,
    &Ed25519Alg,
    &RsaPssSha256,
    &RsaPssSha384,
    &RsaPssSha512,
    &RsaPkcs1Sha256,
    &RsaPkcs1Sha384,
    &RsaPkcs1Sha512,
];

fn scheme_to_alg(
    s: SignatureScheme,
) -> Result<&'static dyn SignatureVerificationAlgorithm, TlsError> {
    match s {
        SignatureScheme::EcdsaSecp256r1Sha256 => Ok(&EcdsaP256Sha256),
        SignatureScheme::EcdsaSecp384r1Sha384 => Ok(&EcdsaP384Sha384),
        SignatureScheme::Ed25519 => Ok(&Ed25519Alg),
        SignatureScheme::RsaPssRsaeSha256 | SignatureScheme::RsaPssPssSha256 => Ok(&RsaPssSha256),
        SignatureScheme::RsaPssRsaeSha384 | SignatureScheme::RsaPssPssSha384 => Ok(&RsaPssSha384),
        SignatureScheme::RsaPssRsaeSha512 | SignatureScheme::RsaPssPssSha512 => Ok(&RsaPssSha512),
        SignatureScheme::RsaPkcs1Sha256 => Ok(&RsaPkcs1Sha256),
        SignatureScheme::RsaPkcs1Sha384 => Ok(&RsaPkcs1Sha384),
        SignatureScheme::RsaPkcs1Sha512 => Ok(&RsaPkcs1Sha512),
        _ => Err(TlsError::InvalidSignatureScheme),
    }
}

struct MozillaWebPkiVerifier<'a> {
    host: TlsHostBuf,
    leaf_der: &'a mut Vec<u8>,
    transcript_hash: [u8; 64],
    transcript_hash_len: u8,
}

impl<'a> MozillaWebPkiVerifier<'a> {
    fn new(leaf_der: &'a mut Vec<u8>) -> Self {
        leaf_der.clear();
        Self {
            host: TlsHostBuf::new(),
            leaf_der,
            transcript_hash: [0u8; 64],
            transcript_hash_len: 0,
        }
    }

    fn host_str(&self) -> Option<&str> {
        self.host.as_str()
    }
}

impl<CS: TlsCipherSuite> TlsVerifier<CS> for MozillaWebPkiVerifier<'_> {
    fn set_hostname_verification(&mut self, hostname: &str) -> Result<(), TlsError> {
        self.host.set(hostname);
        Ok(())
    }

    fn verify_certificate(
        &mut self,
        transcript: &CS::Hash,
        cert: CertificateRef,
    ) -> Result<(), TlsError> {
        let mut leaf: Option<&[u8]> = None;
        let mut stack_intermediates: [CertificateDer<'_>; MAX_STACK_INTERMEDIATES] =
            core::array::from_fn(|_| CertificateDer::from(&[][..]));
        let mut stack_count = 0usize;
        let mut overflow_intermediates: Vec<CertificateDer<'_>> = Vec::new();

        for entry in &cert.entries {
            if let CertificateEntryRef::X509(der) = entry {
                if leaf.is_none() {
                    leaf = Some(der);
                } else if overflow_intermediates.is_empty() && stack_count < MAX_STACK_INTERMEDIATES
                {
                    stack_intermediates[stack_count] = CertificateDer::from(*der);
                    stack_count += 1;
                } else {
                    if overflow_intermediates.is_empty() {
                        overflow_intermediates.reserve(cert.entries.len());
                        overflow_intermediates
                            .extend(stack_intermediates[..stack_count].iter().cloned());
                    }
                    overflow_intermediates.push(CertificateDer::from(*der));
                }
            }
        }
        let leaf = leaf.ok_or(TlsError::InvalidCertificate)?;
        let leaf_cert = CertificateDer::from(leaf);
        let intermediates: &[CertificateDer<'_>] = if overflow_intermediates.is_empty() {
            &stack_intermediates[..stack_count]
        } else {
            &overflow_intermediates
        };
        let ee = EndEntityCert::try_from(&leaf_cert).map_err(|_| TlsError::InvalidCertificate)?;

        // Without a time nobody can tell a good certificate from an old one.
        let Some(unix_secs) = local_time::unix_now().and_then(|now| u64::try_from(now).ok()) else {
            crate::kprintln!("[tls] the time is unknown, so no certificate counts");
            return Err(TlsError::InvalidCertificate);
        };
        let now = UnixTime::since_unix_epoch(core::time::Duration::from_secs(unix_secs));
        ee.verify_for_usage(
            ALL_ALGS,
            webpki_roots::TLS_SERVER_ROOTS,
            intermediates,
            now,
            KeyUsage::server_auth(),
            None,
            None,
        )
        .map_err(|e| {
            crate::kprintln!(
                "[tls] cert verify failed for {:?}: {:?}",
                self.host_str(),
                e
            );
            TlsError::InvalidCertificate
        })?;

        if let Some(host) = self.host_str() {
            let sname = ServerName::try_from(host).map_err(|_| TlsError::InvalidCertificate)?;
            ee.verify_is_valid_for_subject_name(&sname).map_err(|e| {
                crate::kprintln!("[tls] hostname verify failed for {}: {:?}", host, e);
                TlsError::InvalidCertificate
            })?;
        }

        self.leaf_der.clear();
        self.leaf_der.extend_from_slice(leaf);
        let digest = transcript.clone().finalize();
        let digest_bytes = digest.as_slice();
        if digest_bytes.is_empty() || digest_bytes.len() > self.transcript_hash.len() {
            return Err(TlsError::InvalidCertificate);
        }
        self.transcript_hash[..digest_bytes.len()].copy_from_slice(digest_bytes);
        self.transcript_hash_len = digest_bytes.len() as u8;
        Ok(())
    }

    fn verify_signature(&mut self, verify: CertificateVerifyRef) -> Result<(), TlsError> {
        let hash_len = self.transcript_hash_len as usize;
        if self.leaf_der.is_empty() || hash_len == 0 {
            return Err(TlsError::InvalidCertificate);
        }
        let leaf_cert = CertificateDer::from(self.leaf_der.as_slice());
        let ee = EndEntityCert::try_from(&leaf_cert).map_err(|_| TlsError::InvalidCertificate)?;
        let alg = scheme_to_alg(verify.signature_scheme)?;

        let mut msg_buf = [0u8; TLS13_VERIFY_MSG_MAX];
        let msg_len =
            build_tls13_certificate_verify_msg(&self.transcript_hash[..hash_len], &mut msg_buf)
                .ok_or(TlsError::InvalidCertificate)?;

        ee.verify_signature(alg, &msg_buf[..msg_len], verify.signature)
            .map_err(|e| {
                crate::kprintln!(
                    "[tls] handshake sig verify failed ({:?}) for {:?}: {:?}",
                    verify.signature_scheme,
                    self.host_str(),
                    e
                );
                TlsError::InvalidSignature
            })
    }
}

struct CranOsProvider<'a, CS: TlsCipherSuite> {
    verifier: MozillaWebPkiVerifier<'a>,
    _cs: core::marker::PhantomData<CS>,
}

impl<'a, CS: TlsCipherSuite> CranOsProvider<'a, CS> {
    fn new(leaf_der: &'a mut Vec<u8>) -> Self {
        Self {
            verifier: MozillaWebPkiVerifier::new(leaf_der),
            _cs: core::marker::PhantomData,
        }
    }
}

impl<CS: TlsCipherSuite> CryptoProvider for CranOsProvider<'_, CS> {
    type CipherSuite = CS;
    type Signature = [u8; 0];

    fn rng(&mut self) -> impl rand_core::CryptoRngCore {
        Random
    }

    fn verifier(&mut self) -> Result<&mut impl TlsVerifier<Self::CipherSuite>, TlsError> {
        Ok(&mut self.verifier)
    }
}

#[derive(Debug)]
struct TcpIoErr(embedded_io::ErrorKind);

fn error_kind_tag(kind: embedded_io::ErrorKind) -> u8 {
    match kind {
        embedded_io::ErrorKind::Other => 0,
        embedded_io::ErrorKind::NotFound => 1,
        embedded_io::ErrorKind::PermissionDenied => 2,
        embedded_io::ErrorKind::ConnectionRefused => 3,
        embedded_io::ErrorKind::ConnectionReset => 4,
        embedded_io::ErrorKind::ConnectionAborted => 5,
        embedded_io::ErrorKind::NotConnected => 6,
        embedded_io::ErrorKind::AddrInUse => 7,
        embedded_io::ErrorKind::AddrNotAvailable => 8,
        embedded_io::ErrorKind::BrokenPipe => 9,
        embedded_io::ErrorKind::AlreadyExists => 10,
        embedded_io::ErrorKind::InvalidInput => 11,
        embedded_io::ErrorKind::InvalidData => 12,
        embedded_io::ErrorKind::TimedOut => 13,
        embedded_io::ErrorKind::Interrupted => 14,
        embedded_io::ErrorKind::Unsupported => 15,
        embedded_io::ErrorKind::OutOfMemory => 16,
        embedded_io::ErrorKind::WriteZero => 17,
        _ => 0,
    }
}

impl fmt::Display for TcpIoErr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("tcp io error: ")?;
        f.write_str(tcp_io_error_kind_label(error_kind_tag(self.0)))
    }
}

impl core::error::Error for TcpIoErr {}

impl embedded_io::Error for TcpIoErr {
    fn kind(&self) -> embedded_io::ErrorKind {
        self.0
    }
}

struct AsyncTlsSocket {
    inner: AsyncTcpStream,
}

impl ErrorType for AsyncTlsSocket {
    type Error = TcpIoErr;
}

impl AsyncRead for AsyncTlsSocket {
    async fn read(&mut self, buf: &mut [u8]) -> Result<usize, Self::Error> {
        self.inner
            .read_async(buf)
            .await
            .map_err(|_| TcpIoErr(embedded_io::ErrorKind::TimedOut))
    }
}

impl AsyncWrite for AsyncTlsSocket {
    async fn write(&mut self, buf: &[u8]) -> Result<usize, Self::Error> {
        self.inner
            .write_all_async(buf)
            .await
            .map(|()| buf.len())
            .map_err(|_| TcpIoErr(embedded_io::ErrorKind::BrokenPipe))
    }

    async fn flush(&mut self) -> Result<(), Self::Error> {
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct TlsExchangeReq<'a> {
    ip: [u8; 4],
    host: &'a str,
    port: u16,
    request: &'a [u8],
    max_bytes: usize,
    timeout_ms: u64,
}

async fn exchange_with_suite_async<CS: TlsCipherSuite + 'static>(
    req: TlsExchangeReq<'_>,
    rx_rec: &mut [u8],
    tx_rec: &mut [u8],
    leaf_der: &mut Vec<u8>,
) -> Result<Vec<u8>, TlsError> {
    let tcp = AsyncTcpStream::connect(req.ip, req.port, req.timeout_ms)
        .await
        .map_err(|_| TlsError::IoError)?;
    let sock = AsyncTlsSocket { inner: tcp };
    let config = TlsConfig::new()
        .with_server_name(req.host)
        .enable_rsa_signatures();
    let mut conn: TlsConnection<'_, AsyncTlsSocket, CS> = TlsConnection::new(sock, rx_rec, tx_rec);
    conn.open(TlsContext::new(
        &config,
        CranOsProvider::<CS>::new(leaf_der),
    ))
    .await?;

    let mut sent = 0usize;
    while sent < req.request.len() {
        let n = conn.write(&req.request[sent..]).await?;
        if n == 0 {
            return Err(TlsError::ConnectionClosed);
        }
        sent += n;
    }
    conn.flush().await?;

    let mut out = Vec::with_capacity(req.max_bytes.min(8_192));
    let mut chunk = [0u8; 4096];
    let deadline = tls_read_deadline_ns(cpu::now_nanos(), req.timeout_ms);
    let mut read_err = false;
    while out.len() < req.max_bytes && cpu::now_nanos() < deadline {
        let read_cap = tls_bounded_read_cap(out.len(), req.max_bytes, chunk.len());
        match conn.read(&mut chunk[..read_cap]).await {
            Ok(0) => break,
            Ok(n) => {
                let take = tls_next_read_take(n, out.len(), req.max_bytes);
                out.extend_from_slice(&chunk[..take]);
                if take < n || crate::web::http_response_complete(&out) {
                    break;
                }
            }
            Err(TlsError::ConnectionClosed) => break,
            Err(e) => {
                if !out.is_empty() {
                    read_err = true;
                    break;
                }
                return Err(e);
            }
        }
    }
    if !read_err {
        let _ = conn.close().await;
    }
    Ok(out)
}

/// Connects over non-blocking TLS 1.3 with full Mozilla root CA verification, sends `request`,
/// and reads up to `max_bytes` of decrypted response payload.
pub async fn https_exchange_async(
    ip: [u8; 4],
    host: &str,
    port: u16,
    request: &[u8],
    max_bytes: usize,
    timeout_ms: u64,
) -> Result<Vec<u8>, String> {
    let mut scratch = TlsScratchGuard::acquire();
    let req = TlsExchangeReq {
        ip,
        host,
        port,
        request,
        max_bytes,
        timeout_ms,
    };
    let (rx_rec, tx_rec, leaf_der) = scratch.buffers_mut();
    match exchange_with_suite_async::<Aes128GcmSha256>(req, rx_rec, tx_rec, leaf_der).await {
        Ok(data) => Ok(data),
        Err(TlsError::IoError) => {
            let mut msg = String::with_capacity(48 + host.len());
            write_tls_connect_err_into(&mut msg, host);
            Err(msg)
        }
        Err(first_err) => {
            rx_rec.fill(0);
            tx_rec.fill(0);
            leaf_der.fill(0);
            leaf_der.clear();
            exchange_with_suite_async::<Aes256GcmSha384>(req, rx_rec, tx_rec, leaf_der)
                .await
                .map_err(|e| format_tls13_failed_err(host, &first_err, &e))
        }
    }
}
