use embedded_tls::{SignatureScheme, TlsError};
use rsa::pkcs1::DecodeRsaPublicKey;
use rustls_pki_types::{
    AlgorithmIdentifier, InvalidSignature, SignatureVerificationAlgorithm, alg_id,
};
use sha2::{Sha256, Sha384, Sha512};
use signature::Verifier;

// Pure-Rust SignatureVerificationAlgorithm adapters for rustls-webpki.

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

pub(super) static ALL_ALGS: &[&dyn SignatureVerificationAlgorithm] = &[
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

pub(super) fn scheme_to_alg(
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
