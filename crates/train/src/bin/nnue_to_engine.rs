//! Writes a trained NNUE as the engines load it, its feature tables as the i16 rows the search reads:
//! `nnue_to_engine IN.bin OUT.bin`. Training keeps the f32 file; the output cannot be trained further.

use std::path::Path;
use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [input, output] = args.as_slice() else {
        eprintln!("usage: nnue_to_engine IN.bin OUT.bin");
        return ExitCode::FAILURE;
    };
    let mut nn = kuroobi::nnue::Nnue::new(kuroobi::pattern::NNUE_PATTERNS);
    if let Err(e) = nn.load(Path::new(input)) {
        eprintln!("{input}: {e}");
        return ExitCode::FAILURE;
    }
    let written = std::fs::File::create(output).and_then(|f| {
        let mut w = std::io::BufWriter::new(f);
        nn.write_rows(&mut w)?;
        std::io::Write::flush(&mut w)
    });
    if let Err(e) = written {
        eprintln!("{output}: {e}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
