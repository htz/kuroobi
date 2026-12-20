//! Weights files as the engines read them: zstd-compressed, as they ship, or as the trainer wrote them.

use std::io::{BufReader, Read};
use std::path::Path;

/// The shape `eval.zst` and `endgame.zst` share; a build reads only its own. It goes up when either file's layout,
/// the networks' sizes or the pattern set changes.
pub const FORMAT: u32 = 1;

#[cfg(not(target_arch = "wasm32"))]
const ZSTD_MAGIC: [u8; 4] = [0x28, 0xB5, 0x2F, 0xFD];

/// The file's contents, decompressed when it starts with a zstd frame.
pub fn open(path: &Path) -> std::io::Result<Box<dyn Read>> {
    let f = BufReader::with_capacity(1 << 17, std::fs::File::open(path)?);
    #[cfg(not(target_arch = "wasm32"))]
    return unpacked(f);
    #[cfg(target_arch = "wasm32")]
    Ok(Box::new(f))
}

#[cfg(not(target_arch = "wasm32"))]
fn unpacked(mut f: BufReader<std::fs::File>) -> std::io::Result<Box<dyn Read>> {
    use std::io::BufRead;
    if f.fill_buf()?.starts_with(&ZSTD_MAGIC) {
        return Ok(Box::new(BufReader::with_capacity(
            1 << 20,
            zstd::Decoder::with_buffer(f)?,
        )));
    }
    Ok(Box::new(f))
}

/// Little-endian words a block at a time: one `write_all` per word made a 13 GB checkpoint take 16 s.
pub(crate) fn write_words<T: Copy, const N: usize>(
    w: &mut impl std::io::Write,
    xs: &[T],
    le: impl Fn(T) -> [u8; N],
) -> std::io::Result<()> {
    const BLOCK: usize = 1 << 16;
    let mut buf = Vec::with_capacity(BLOCK * N);
    for chunk in xs.chunks(BLOCK) {
        buf.clear();
        for &x in chunk {
            buf.extend_from_slice(&le(x));
        }
        w.write_all(&buf)?;
    }
    Ok(())
}

/// The reading twin of [`write_words`], a block at a time.
pub(crate) fn read_words<T, const N: usize>(
    r: &mut (impl Read + ?Sized),
    xs: &mut [T],
    from: impl Fn([u8; N]) -> T,
) -> std::io::Result<()> {
    const BLOCK: usize = 1 << 16;
    let mut buf = vec![0u8; BLOCK.min(xs.len()) * N];
    for chunk in xs.chunks_mut(BLOCK) {
        let b = &mut buf[..chunk.len() * N];
        r.read_exact(b)?;
        for (x, &w) in chunk.iter_mut().zip(b.as_chunks::<N>().0) {
            *x = from(w);
        }
    }
    Ok(())
}

pub(crate) fn bad(what: &str) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, what)
}

/// Opens a shipped file: what it is, this build's format, and the pattern set it was trained on.
pub(crate) fn write_stamp(
    w: &mut (impl std::io::Write + ?Sized),
    magic: &[u8; 8],
    patterns: u64,
) -> std::io::Result<()> {
    w.write_all(magic)?;
    w.write_all(&FORMAT.to_le_bytes())?;
    w.write_all(&patterns.to_le_bytes())
}

/// Reads the rest of a stamp after its magic, refusing a file made for another build.
pub(crate) fn check_stamp(r: &mut (impl Read + ?Sized), patterns: u64) -> std::io::Result<()> {
    let format = u32::from_le_bytes(read_array(r)?);
    if format != FORMAT {
        return Err(bad(&format!(
            "weights format {format}; this build reads {FORMAT}"
        )));
    }
    if u64::from_le_bytes(read_array(r)?) != patterns {
        return Err(bad("trained on another pattern set"));
    }
    Ok(())
}

pub(crate) fn read_array<const N: usize>(r: &mut (impl Read + ?Sized)) -> std::io::Result<[u8; N]> {
    let mut b = [0u8; N];
    r.read_exact(&mut b)?;
    Ok(b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_a_compressed_file_and_a_plain_one_alike() {
        let dir = std::env::temp_dir().join(format!("kuroobi-wf-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let data: Vec<u8> = (0..200_000u32).map(|i| (i * 7 % 251) as u8).collect();
        let plain = dir.join("plain.bin");
        std::fs::write(&plain, &data).unwrap();
        let packed = dir.join("packed.bin");
        std::fs::write(&packed, zstd::encode_all(data.as_slice(), 3).unwrap()).unwrap();
        for p in [&plain, &packed] {
            let mut got = Vec::new();
            open(p).unwrap().read_to_end(&mut got).unwrap();
            assert!(got == data, "{}", p.display());
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
