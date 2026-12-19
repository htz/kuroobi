//! What the training tools share.

use std::io::Write;
use std::path::Path;
use std::str::FromStr;

/// Writes a weights file as it ships: zstd-compressed, which the engines' loader reads as it reads a plain one.
pub fn write_shipped(
    path: &Path,
    body: impl FnOnce(&mut dyn Write) -> std::io::Result<()>,
) -> std::io::Result<()> {
    if path.extension().is_none_or(|e| e != "zst") {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "a compressed weights file is named *.zst",
        ));
    }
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

/// The value after `flag` on the command line.
pub fn value(flag: &str, args: &mut impl Iterator<Item = String>) -> Result<String, String> {
    args.next().ok_or_else(|| format!("{flag} needs a value"))
}

/// [`value`] as a number, or whatever else `T` parses from.
pub fn num<T: FromStr>(flag: &str, args: &mut impl Iterator<Item = String>) -> Result<T, String> {
    let v = value(flag, args)?;
    v.parse()
        .map_err(|_| format!("{flag} {v}: not a valid value"))
}

pub fn shuffle<T>(v: &mut [T], mut rand: impl FnMut() -> u64) {
    for i in (1..v.len()).rev() {
        v.swap(i, (rand() % (i as u64 + 1)) as usize);
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_missing_or_unreadable_value_names_its_flag() {
        let args = |v: &[&str]| {
            v.iter()
                .map(|s| s.to_string())
                .collect::<Vec<_>>()
                .into_iter()
        };
        assert_eq!(super::num("--max", &mut args(&["12"])), Ok(12));
        assert!(super::num::<u32>("--max", &mut args(&["x"])).is_err_and(|e| e.contains("--max x")));
        assert!(
            super::num::<u32>("--max", &mut args(&[])).is_err_and(|e| e.contains("--max needs"))
        );
    }

    #[test]
    fn a_compressed_file_is_only_written_under_a_zst_name() {
        let dir = std::env::temp_dir().join(format!("kuroobi-ship-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let body = |w: &mut dyn std::io::Write| w.write_all(b"rows");
        assert!(super::write_shipped(&dir.join("eval.bin"), body).is_err());
        assert!(!dir.join("eval.bin").exists());
        super::write_shipped(&dir.join("eval.zst"), body).unwrap();
        assert!(dir.join("eval.zst").exists());
        std::fs::remove_dir_all(&dir).ok();
    }
}
