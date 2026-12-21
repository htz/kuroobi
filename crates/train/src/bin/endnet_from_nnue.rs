//! Writes the endgame network (`endgame.zst`) out of one `nnue_train --endgame` trained.
use std::process::ExitCode;

#[cfg(feature = "nnue-web")]
fn main() -> ExitCode {
    eprintln!("this build trains the web's networks only");
    ExitCode::FAILURE
}

#[cfg(not(feature = "nnue-web"))]
fn main() -> ExitCode {
    use kuroobi::endnet::EndNet;
    use kuroobi::nnue::{EndDims, NnueOf};
    use kuroobi::pattern::KUROOBI_PATTERNS_UNTIED;
    use std::path::Path;

    let a: Vec<String> = std::env::args().skip(1).collect();
    let [from, to] = &a[..] else {
        eprintln!("usage: endnet_from_nnue <trained.bin> <endgame.zst>");
        return ExitCode::FAILURE;
    };
    let t0 = std::time::Instant::now();
    eprintln!("reading {from}");
    let mut nn = NnueOf::<EndDims>::new(KUROOBI_PATTERNS_UNTIED);
    if let Err(e) = nn.load_f32(Path::new(from)) {
        eprintln!("{from}: {e}");
        return ExitCode::FAILURE;
    }
    eprintln!("writing {to}");
    let net = EndNet::from_weights(&nn.to_end_net());
    if let Err(e) = train::write_shipped(Path::new(to), |mut w| net.write_to(&mut w)) {
        eprintln!("{to}: {e}");
        return ExitCode::FAILURE;
    }
    eprintln!("done in {:.1}s", t0.elapsed().as_secs_f64());
    ExitCode::SUCCESS
}
