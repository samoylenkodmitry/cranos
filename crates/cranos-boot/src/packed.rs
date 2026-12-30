//! The kernel inside the EFI, packed with LZ4. The firmware reads the whole EFI at each power-on, and this reading
//! needs far more time than the unpacking.
//!
//! The format: `MAGIC`, the length of the plain start, the length of the file, the plain start of the file with the
//! headers of the kernel, the packed length of each block and then the blocks. All numbers have 32 bits.

pub const MAGIC: [u8; 8] = *b"CRANPAK1";
/// Plain bytes in a block. Only the last block is shorter.
pub const BLOCK: usize = 8 << 20;

pub struct Packed<'a> {
    /// The start of the file. The program headers name all parts of the kernel.
    pub head: &'a [u8],
    /// The length of the whole file.
    pub len: usize,
    sizes: &'a [u8],
    blocks: &'a [u8],
}

fn number(bytes: &[u8]) -> Option<usize> {
    Some(u32::from_le_bytes(bytes.get(..4)?.try_into().ok()?) as usize)
}

impl<'a> Packed<'a> {
    pub fn parse(bytes: &'a [u8]) -> Option<Self> {
        let rest = bytes.strip_prefix(&MAGIC)?;
        let (head, len) = (number(rest)?, number(rest.get(4..)?)?);
        let count = len.checked_sub(head)?.div_ceil(BLOCK);
        let (head, rest) = rest.get(8..)?.split_at_checked(head)?;
        let (sizes, blocks) = rest.split_at_checked(4 * count)?;
        Some(Self { head, len, sizes, blocks })
    }

    /// Write the file without its plain start to `out`. The length of `out` must fit exactly.
    pub fn unpack(&self, out: &mut [u8]) -> Option<()> {
        if out.len() != self.len - self.head.len() {
            return None;
        }
        let mut blocks = self.blocks;
        for (size, out) in self.sizes.chunks_exact(4).zip(out.chunks_mut(BLOCK)) {
            let (block, rest) = blocks.split_at_checked(number(size)?)?;
            (lz4_flex::block::decompress_into(block, out).ok()? == out.len()).then_some(())?;
            blocks = rest;
        }
        blocks.is_empty().then_some(())
    }
}
