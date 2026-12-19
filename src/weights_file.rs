//! Weights files as the engines read them: zstd-compressed, as they ship, or as the trainer wrote them.

use std::io::{BufReader, Read};
use std::path::Path;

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
