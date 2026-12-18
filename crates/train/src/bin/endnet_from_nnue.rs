//! Writes the endgame network (`endgame.bin`) out of one `nnue_train --endgame` trained.
use std::process::ExitCode;

#[cfg(any(feature = "nnue-web", feature = "order-nnue"))]
fn main() -> ExitCode {
    eprintln!("this build trains the web's networks only");
    ExitCode::FAILURE
}

#[cfg(not(any(feature = "nnue-web", feature = "order-nnue")))]
fn main() -> ExitCode {
    use kuroobi::endnet::EndNet;
    use kuroobi::nnue::{EndDims, NnueOf};
    use kuroobi::pattern::KUROOBI_PATTERNS_UNTIED;
    use std::path::Path;

    let a: Vec<String> = std::env::args().skip(1).collect();
    let [from, to] = &a[..] else {
        eprintln!("usage: endnet_from_nnue <trained.bin> <endgame.bin>");
        return ExitCode::FAILURE;
    };
    let mut nn = NnueOf::<EndDims>::new(KUROOBI_PATTERNS_UNTIED);
    if let Err(e) = nn.load_f32(Path::new(from)) {
        eprintln!("{from}: {e}");
        return ExitCode::FAILURE;
    }
    let net = EndNet::from_weights(&nn.to_end_net());
    if let Err(e) = train::write_shipped(Path::new(to), |mut w| net.write_to(&mut w)) {
        eprintln!("{to}: {e}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
