//! Writes a trained NNUE as the web model the browser loads: `nnue_to_web IN.bin OUT.bin`.
//! `nnue_to_web --order IN.bin OUT.bin` (built with `--features order-nnue`) writes the order network, `endgame.bin`.

use std::path::Path;
use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (order, input, output) = match args.as_slice() {
        [i, o] => (false, i, o),
        [flag, i, o] if flag == "--order" && cfg!(feature = "order-nnue") => (true, i, o),
        _ => {
            eprintln!("usage: nnue_to_web [--order] IN.bin OUT.bin");
            return ExitCode::FAILURE;
        }
    };
    let t0 = std::time::Instant::now();
    eprintln!("reading {input}");
    let mut bytes = Vec::new();
    let written = if order {
        order_web(input, &mut bytes)
    } else {
        web(input, &mut bytes)
    };
    if let Err(e) = written {
        eprintln!("{input}: {e}");
        return ExitCode::FAILURE;
    }
    eprintln!("writing {output}");
    if let Err(e) = std::fs::write(output, &bytes) {
        eprintln!("{output}: {e}");
        return ExitCode::FAILURE;
    }
    println!(
        "{output}: {} bytes in {:.1}s",
        bytes.len(),
        t0.elapsed().as_secs_f64()
    );
    ExitCode::SUCCESS
}

fn web(input: &str, bytes: &mut Vec<u8>) -> std::io::Result<()> {
    let mut nn = kuroobi::nnue::Nnue::new(kuroobi::pattern::KUROOBI_PATTERNS_UNTIED);
    nn.load_f32(Path::new(input))?;
    nn.write_web(bytes)
}

#[cfg(feature = "order-nnue")]
fn order_web(input: &str, bytes: &mut Vec<u8>) -> std::io::Result<()> {
    let mut nn = kuroobi::nnue::OrderNnue::new(kuroobi::pattern::KUROOBI_PATTERNS);
    nn.load_f32(Path::new(input))?;
    nn.write_web(bytes)
}

#[cfg(not(feature = "order-nnue"))]
fn order_web(_: &str, _: &mut Vec<u8>) -> std::io::Result<()> {
    unreachable!("--order is only accepted with --features order-nnue")
}
