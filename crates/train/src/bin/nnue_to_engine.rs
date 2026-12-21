//! Writes a trained NNUE as it ships, its feature tables as the i16 rows the search reads, zstd-compressed:
//! `nnue_to_engine IN.bin OUT.zst`. Training keeps the f32 file; the output cannot be trained further.

use std::path::Path;
use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [input, output] = args.as_slice() else {
        eprintln!("usage: nnue_to_engine IN.bin OUT.zst");
        return ExitCode::FAILURE;
    };
    let t0 = std::time::Instant::now();
    eprintln!("reading {input}");
    let mut nn = kuroobi::nnue::Nnue::new(kuroobi::pattern::KUROOBI_PATTERNS_UNTIED);
    if let Err(e) = nn.load(Path::new(input)) {
        eprintln!("{input}: {e}");
        return ExitCode::FAILURE;
    }
    eprintln!("writing {output}");
    let written = train::write_shipped(Path::new(output), |mut w| nn.write_rows(&mut w));
    if let Err(e) = written {
        eprintln!("{output}: {e}");
        return ExitCode::FAILURE;
    }
    eprintln!("done in {:.1}s", t0.elapsed().as_secs_f64());
    ExitCode::SUCCESS
}
