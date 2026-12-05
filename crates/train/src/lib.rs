//! What the training tools share.

use std::io::Write;
use std::path::Path;

/// Writes a weights file as it ships: zstd-compressed, which the engines' loader reads as it reads a plain one.
pub fn write_shipped(
    path: &Path,
    body: impl FnOnce(&mut dyn Write) -> std::io::Result<()>,
) -> std::io::Result<()> {
    let tmp = path.with_extension("tmp");
    {
        let f = std::io::BufWriter::new(std::fs::File::create(&tmp)?);
        // 19 is zstd's strongest level short of --ultra: 611 MB of NNUE rows to 181 MB in about two minutes.
        let mut z = zstd::Encoder::new(f, 19)?;
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get() as u32);
        z.multithread(threads)?;
        z.include_contentsize(false)?;
        body(&mut z)?;
        let f = z.finish()?.into_inner().map_err(|e| e.into_error())?;
        f.sync_all()?;
    }
    std::fs::rename(&tmp, path)
}
