//! Pure-Rust bare-metal TLS 1.3 client with Mozilla root CA X.509 verification.
//!
//! Uses `embedded-tls` (blocking, zero C, zero `getrandom`) with `rustls-webpki` and
//! `webpki-roots`, pure-Rust RustCrypto signature verifiers (ECDSA P-256/P-384, Ed25519,
//! RSA PKCS#1 v1.5, RSA-PSS), CMOS RTC UTC validity checks, and an `RDRAND` + RDTSC
//! SHA-256 CSPRNG.

use alloc::format;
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
use webpki::{EndEntityCert, KeyUsage};
use sha2::{Sha256, Sha384, Sha512};
use signature::Verifier;

use crate::cpu;
use crate::local_time;
use crate::net::AsyncTcpStream;

/// Hardware-seeded SHA-256 counter-mode CSPRNG (`RDRAND` when supported + RDTSC + the time).
struct HwRng {
    state: [u8; 32],
    counter: u64,
    buf: [u8; 32],
    buf_pos: usize,
}

impl HwRng {
    fn new() -> Self {
        let mut h = Sha256::new();
        let has_rdrand = cpuid_has_rdrand();
        for i in 0..8u64 {
            if has_rdrand && let Some(v) = rdrand64() {
                h.update(v.to_le_bytes());
            }
            h.update(cpu::now_nanos().to_le_bytes());
            h.update(rdtsc().to_le_bytes());
            h.update(i.to_le_bytes());
        }
        h.update(local_time::unix_now_ns().unwrap_or_default().to_le_bytes());
        let digest = h.finalize();
        let mut state = [0u8; 32];
        state.copy_from_slice(&digest);
        Self {
            state,
            counter: 1,
            buf: [0u8; 32],
            buf_pos: 32,
        }
    }

    fn refill(&mut self) {
        let mut h = Sha256::new();
        h.update(self.state);
        h.update(self.counter.to_le_bytes());
        h.update(rdtsc().to_le_bytes());
        if cpuid_has_rdrand() && let Some(v) = rdrand64() {
            h.update(v.to_le_bytes());
        }
        self.counter = self.counter.wrapping_add(1);
        let out = h.finalize();
        self.buf.copy_from_slice(&out);
        self.buf_pos = 0;
        let mut hs = Sha256::new();
        hs.update(self.state);
        hs.update(out);
        self.state.copy_from_slice(&hs.finalize());
    }
}

impl RngCore for HwRng {
    fn next_u32(&mut self) -> u32 {
        let mut b = [0u8; 4];
        self.fill_bytes(&mut b);
        u32::from_le_bytes(b)
    }

    fn next_u64(&mut self) -> u64 {
        let mut b = [0u8; 8];
        self.fill_bytes(&mut b);
        u64::from_le_bytes(b)
    }

    fn fill_bytes(&mut self, dest: &mut [u8]) {
        let mut off = 0usize;
        while off < dest.len() {
            if self.buf_pos >= self.buf.len() {
                self.refill();
            }
            let take = (dest.len() - off).min(self.buf.len() - self.buf_pos);
            dest[off..off + take].copy_from_slice(&self.buf[self.buf_pos..self.buf_pos + take]);
            self.buf_pos += take;
            off += take;
        }
    }

    fn try_fill_bytes(&mut self, dest: &mut [u8]) -> Result<(), RandError> {
        self.fill_bytes(dest);
        Ok(())
    }
}

impl CryptoRng for HwRng {}

#[inline]
fn rdtsc() -> u64 {
    let lo: u32;
    let hi: u32;
    unsafe {
        core::arch::asm!("rdtsc", out("eax") lo, out("edx") hi, options(nomem, nostack));
    }
    ((hi as u64) << 32) | (lo as u64)
}

#[inline]
fn cpuid_has_rdrand() -> bool {
    let ecx: u32;
    unsafe {
        core::arch::asm!(
            "push rbx",
            "mov eax, 1",
            "cpuid",
            "pop rbx",
            out("ecx") ecx,
            out("eax") _,
            out("edx") _,
            options(nomem),
        );
    }
    (ecx & (1 << 30)) != 0
}

#[inline]
fn rdrand64() -> Option<u64> {
    for _ in 0..8 {
        let val: u64;
        let ok: u8;
        unsafe {
            core::arch::asm!(
                "rdrand {v}",
                "setc {ok}",
                v = out(reg) val,
                ok = out(reg_byte) ok,
                options(nomem, nostack),
            );
        }
        if ok != 0 {
            return Some(val);
        }
    }
    None
}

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
                let pk = rsa::RsaPublicKey::from_pkcs1_der(public_key).map_err(|_| InvalidSignature)?;
                let vk = rsa::pkcs1v15::VerifyingKey::<$hash>::new(pk);
                let sig = rsa::pkcs1v15::Signature::try_from(signature).map_err(|_| InvalidSignature)?;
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
                let pk = rsa::RsaPublicKey::from_pkcs1_der(public_key).map_err(|_| InvalidSignature)?;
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
        let vk = p256::ecdsa::VerifyingKey::from_sec1_bytes(public_key)
            .map_err(|_| InvalidSignature)?;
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
        let vk = p384::ecdsa::VerifyingKey::from_sec1_bytes(public_key)
            .map_err(|_| InvalidSignature)?;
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
        let vk = ed25519_dalek::VerifyingKey::from_bytes(&key_bytes)
            .map_err(|_| InvalidSignature)?;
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

fn scheme_to_alg(s: SignatureScheme) -> Result<&'static dyn SignatureVerificationAlgorithm, TlsError> {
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

struct MozillaWebPkiVerifier {
    host: Option<String>,
    leaf_der: Vec<u8>,
    transcript_hash: Vec<u8>,
}

impl MozillaWebPkiVerifier {
    fn new() -> Self {
        Self {
            host: None,
            leaf_der: Vec::new(),
            transcript_hash: Vec::new(),
        }
    }
}

impl<CS: TlsCipherSuite> TlsVerifier<CS> for MozillaWebPkiVerifier {
    fn set_hostname_verification(&mut self, hostname: &str) -> Result<(), TlsError> {
        self.host = Some(String::from(hostname));
        Ok(())
    }

    fn verify_certificate(
        &mut self,
        transcript: &CS::Hash,
        cert: CertificateRef,
    ) -> Result<(), TlsError> {
        let mut ders: Vec<&[u8]> = Vec::with_capacity(cert.entries.len());
        for entry in &cert.entries {
            if let CertificateEntryRef::X509(der) = entry {
                ders.push(der);
            }
        }
        let (&leaf, rest) = ders.split_first().ok_or(TlsError::InvalidCertificate)?;
        let leaf_cert = CertificateDer::from(leaf);
        let intermediates: Vec<CertificateDer<'_>> =
            rest.iter().map(|&d| CertificateDer::from(d)).collect();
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
            &intermediates,
            now,
            KeyUsage::server_auth(),
            None,
            None,
        )
        .map_err(|e| {
            crate::kprintln!("[tls] cert verify failed for {:?}: {:?}", self.host, e);
            TlsError::InvalidCertificate
        })?;

        if let Some(ref host) = self.host {
            let sname = ServerName::try_from(host.as_str())
                .map_err(|_| TlsError::InvalidCertificate)?;
            ee.verify_is_valid_for_subject_name(&sname).map_err(|e| {
                crate::kprintln!("[tls] hostname verify failed for {}: {:?}", host, e);
                TlsError::InvalidCertificate
            })?;
        }

        self.leaf_der.clear();
        self.leaf_der.extend_from_slice(leaf);
        let digest = transcript.clone().finalize();
        self.transcript_hash.clear();
        self.transcript_hash.extend_from_slice(digest.as_slice());
        Ok(())
    }

    fn verify_signature(&mut self, verify: CertificateVerifyRef) -> Result<(), TlsError> {
        if self.leaf_der.is_empty() || self.transcript_hash.is_empty() {
            return Err(TlsError::InvalidCertificate);
        }
        let leaf_cert = CertificateDer::from(self.leaf_der.as_slice());
        let ee = EndEntityCert::try_from(&leaf_cert).map_err(|_| TlsError::InvalidCertificate)?;
        let alg = scheme_to_alg(verify.signature_scheme)?;

        // RFC 8446 Section 4.4.3: 64 spaces + context string + 0x00 + transcript hash.
        const CTX: &[u8] = b"TLS 1.3, server CertificateVerify";
        let mut msg = Vec::with_capacity(64 + CTX.len() + 1 + self.transcript_hash.len());
        msg.resize(64, 0x20);
        msg.extend_from_slice(CTX);
        msg.push(0x00);
        msg.extend_from_slice(&self.transcript_hash);

        ee.verify_signature(alg, &msg, verify.signature)
            .map_err(|e| {
                crate::kprintln!(
                    "[tls] handshake sig verify failed ({:?}) for {:?}: {:?}",
                    verify.signature_scheme,
                    self.host,
                    e
                );
                TlsError::InvalidSignature
            })
    }
}

struct CranOsProvider<CS: TlsCipherSuite> {
    verifier: MozillaWebPkiVerifier,
    _cs: core::marker::PhantomData<CS>,
}

impl<CS: TlsCipherSuite> CranOsProvider<CS> {
    fn new() -> Self {
        Self {
            verifier: MozillaWebPkiVerifier::new(),
            _cs: core::marker::PhantomData,
        }
    }
}

impl<CS: TlsCipherSuite> CryptoProvider for CranOsProvider<CS> {
    type CipherSuite = CS;
    type Signature = [u8; 0];

    fn rng(&mut self) -> impl rand_core::CryptoRngCore {
        HwRng::new()
    }

    fn verifier(&mut self) -> Result<&mut impl TlsVerifier<Self::CipherSuite>, TlsError> {
        Ok(&mut self.verifier)
    }
}

#[derive(Debug)]
struct TcpIoErr(embedded_io::ErrorKind);

impl fmt::Display for TcpIoErr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "tcp io error: {:?}", self.0)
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

async fn exchange_with_suite_async<CS: TlsCipherSuite + 'static>(
    ip: [u8; 4],
    host: &str,
    port: u16,
    request: &[u8],
    max_bytes: usize,
    timeout_ms: u64,
) -> Result<Vec<u8>, TlsError> {
    let tcp = AsyncTcpStream::connect(ip, port, timeout_ms)
        .await
        .map_err(|_| TlsError::IoError)?;
    let sock = AsyncTlsSocket { inner: tcp };
    let mut rx_rec = vec![0u8; 32_768];
    let mut tx_rec = vec![0u8; 8_192];
    let config = TlsConfig::new()
        .with_server_name(host)
        .enable_rsa_signatures();
    let mut conn: TlsConnection<'_, AsyncTlsSocket, CS> =
        TlsConnection::new(sock, &mut rx_rec, &mut tx_rec);
    conn.open(TlsContext::new(&config, CranOsProvider::<CS>::new()))
        .await?;

    let mut sent = 0usize;
    while sent < request.len() {
        let n = conn.write(&request[sent..]).await?;
        if n == 0 {
            return Err(TlsError::ConnectionClosed);
        }
        sent += n;
    }
    conn.flush().await?;

    let mut out = Vec::new();
    let mut chunk = [0u8; 4096];
    let deadline = cpu::now_nanos() + timeout_ms.saturating_mul(2) * 1_000_000;
    let mut read_err = false;
    while out.len() < max_bytes && cpu::now_nanos() < deadline {
        match conn.read(&mut chunk).await {
            Ok(0) => break,
            Ok(n) => {
                let take = n.min(max_bytes - out.len());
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
    match exchange_with_suite_async::<Aes128GcmSha256>(ip, host, port, request, max_bytes, timeout_ms)
        .await
    {
        Ok(data) => Ok(data),
        Err(TlsError::IoError) => Err(format!("TLS 1.3 TCP connect failed for {}", host)),
        Err(first_err) => {
            exchange_with_suite_async::<Aes256GcmSha384>(
                ip, host, port, request, max_bytes, timeout_ms,
            )
            .await
            .map_err(|e| {
                format!(
                    "TLS 1.3 failed for {} (aes128={:?}, aes256={:?})",
                    host, first_err, e
                )
            })
        }
    }
}
