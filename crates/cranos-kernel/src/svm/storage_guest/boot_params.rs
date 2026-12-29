use alloc::string::String;

pub(super) const BOOT_PARAMS_GPA: u64 = 0x0001_0000;
pub(super) const CMDLINE_GPA: u64 = 0x0002_0000;
pub(super) const LOAD_GPA: u64 = 0x0100_0000;

pub(super) struct ParsedBzImage<'a> {
    pub(super) payload: &'a [u8],
    pub(super) hdr_slice: &'a [u8],
    pub(super) initrd_addr_max: u64,
}

impl<'a> ParsedBzImage<'a> {
    pub(super) fn parse(
        bzimage: &'a [u8],
        invalid_err: &str,
        truncated_err: &str,
    ) -> Result<Self, String> {
        if bzimage.len() < 0x1000 || &bzimage[0x202..0x206] != b"HdrS" {
            return Err(String::from(invalid_err));
        }
        let setup_sects = if bzimage[0x1F1] == 0 {
            4
        } else {
            bzimage[0x1F1] as usize
        };
        let initrd_addr_max = u32::from_le_bytes([
            bzimage[0x22C],
            bzimage[0x22D],
            bzimage[0x22E],
            bzimage[0x22F],
        ]) as u64;
        let payload_off = (setup_sects + 1) * 512;
        if payload_off + 0x200 >= bzimage.len() {
            return Err(String::from(truncated_err));
        }
        let payload = &bzimage[payload_off..];
        let hdr_copy_end = (0x202usize + bzimage[0x201] as usize)
            .clamp(0x268, 0x290)
            .min(bzimage.len());
        let hdr_slice = &bzimage[0x1F1..hdr_copy_end];
        Ok(Self {
            payload,
            hdr_slice,
            initrd_addr_max,
        })
    }
}
