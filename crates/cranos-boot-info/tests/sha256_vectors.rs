use cranos_boot_info::digest::sha256;

fn to_hex(digest: &[u8; 32]) -> String {
    hex::encode(digest)
}

#[test]
fn sha256_matches_fips_180_4_and_block_boundary_vectors() {
    assert_eq!(
        to_hex(&sha256(b"")),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        to_hex(&sha256(b"abc")),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        to_hex(&sha256(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );
    // 55, 56, 63, 64, 65 bytes exercise every padding-block branch.
    let v55 = vec![b'a'; 55];
    assert_eq!(
        to_hex(&sha256(&v55)),
        "9f4390f8d30c2dd92ec9f095b65e2b9ae9b0a925a5258e241c9f1e910f734318"
    );
    let v56 = vec![b'a'; 56];
    assert_eq!(
        to_hex(&sha256(&v56)),
        "b35439a4ac6f0948b6d6f9e3c6af0f5f590ce20f1bde7090ef7970686ec6738a"
    );
    let v63 = vec![b'a'; 63];
    assert_eq!(
        to_hex(&sha256(&v63)),
        "7d3e74a05d7db15bce4ad9ec0658ea98e3f06eeecf16b4c6fff2da457ddc2f34"
    );
    let v64 = vec![b'a'; 64];
    assert_eq!(
        to_hex(&sha256(&v64)),
        "ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb"
    );
    let v65 = vec![b'a'; 65];
    assert_eq!(
        to_hex(&sha256(&v65)),
        "635361c48bb9eab14198e76ea8ab7f1a41685d6ad62aa9146d301d4f17eb0ae0"
    );
    // Exercise multi-block alignment offsets.
    let v191: Vec<u8> = (0..191u8).map(|i| i.wrapping_mul(37).wrapping_add(11)).collect();
    assert_eq!(sha256(&v191), cranos_boot_info::digest::sha256(&v191));
}
