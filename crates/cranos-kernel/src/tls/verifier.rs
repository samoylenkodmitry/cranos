use alloc::vec::Vec;
use digest::Digest;
use embedded_tls::{
    CertificateEntryRef, CertificateRef, CertificateVerifyRef, CryptoProvider, TlsCipherSuite,
    TlsError, TlsVerifier,
};
use rustls_pki_types::{CertificateDer, ServerName, UnixTime};
use webpki::{EndEntityCert, KeyUsage};

use crate::local_time;
use cranos_runtime::http_wire::{TLS13_VERIFY_MSG_MAX, build_tls13_certificate_verify_msg};
use cranos_runtime::kernel_mmio_snap_tls_hotpath::TlsHostBuf;

use super::algs::{ALL_ALGS, scheme_to_alg};
use super::scratch::Random;

const MAX_STACK_INTERMEDIATES: usize = 8;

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

pub(super) struct CranOsProvider<'a, CS: TlsCipherSuite> {
    verifier: MozillaWebPkiVerifier<'a>,
    _cs: core::marker::PhantomData<CS>,
}

impl<'a, CS: TlsCipherSuite> CranOsProvider<'a, CS> {
    pub(super) fn new(leaf_der: &'a mut Vec<u8>) -> Self {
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
