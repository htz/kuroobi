//! Measures the ProbCut sigma of one NNUE model and writes it into that model's own weights file.

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicUsize, Ordering};

use kuroobi::clock::{ClockSearch, PROBE_DEPTH};
use kuroobi::midgame::{mpc_reduced_depth, NnueSearch, SharedTt};
use kuroobi::nnue::{MpcAlpha, MpcSigma, MpcTable, Nnue};
use kuroobi::pattern::KUROOBI_PATTERNS_UNTIED;
use kuroobi::trainer::load_examples_binary;

const DISC_LIMIT: f32 = 64.0;

/// Where the fit starts.
const FIT_START: [f32; MpcSigma::LEN] =
    [-0.068941, 0.368775, -0.713476, 0.010223, 0.647219, 4.050545];

struct Cell {
    empties: f64,
    e_lo: u32,
    e_hi: u32,
    depth: u32,
    pc_depth: u32,
    n: usize,
    rms: f32,
}

fn solve(mut a: [[f64; NP]; NP], mut b: [f64; NP]) -> Option<[f64; NP]> {
    let n = NP;
    for col in 0..n {
        let piv = (col..n).max_by(|&i, &j| {
            a[i][col]
                .abs()
                .partial_cmp(&a[j][col].abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        })?;
        if a[piv][col].abs() < 1e-12 {
            return None;
        }
        a.swap(col, piv);
        b.swap(col, piv);
        for row in (col + 1)..n {
            let f = a[row][col] / a[col][col];
            let (above, from_row) = a.split_at_mut(row);
            for (x, y) in from_row[0].iter_mut().zip(above[col].iter()).skip(col) {
                *x -= f * y;
            }
            b[row] -= f * b[col];
        }
    }
    let mut x = [0.0; NP];
    for row in (0..n).rev() {
        let mut s = b[row];
        for k in (row + 1)..n {
            s -= a[row][k] * x[k];
        }
        x[row] = s / a[row][row];
    }
    Some(x)
}

const NP: usize = 5;

fn model(t: &[f64; NP], e: f64, d: f64, p: f64) -> (f64, [f64; NP]) {
    let s = e + t[0] * d + t[1] * p;
    let f = t[2] * s * s + t[3] * s + t[4];
    let ds = 2.0 * t[2] * s + t[3];
    (f, [ds * d, ds * p, s * s, s, 1.0])
}

fn to_coefficients(t: &[f64; NP]) -> [f32; MpcSigma::LEN] {
    [
        1.0,
        t[0] as f32,
        t[1] as f32,
        t[2] as f32,
        t[3] as f32,
        t[4] as f32,
    ]
}

fn to_free(v: [f32; MpcSigma::LEN]) -> [f64; NP] {
    let a = v[0] as f64;
    [
        v[1] as f64 / a,
        v[2] as f64 / a,
        v[3] as f64 * a * a,
        v[4] as f64 * a,
        v[5] as f64,
    ]
}

fn fit(cells: &[Cell], start: [f32; MpcSigma::LEN]) -> ([f32; MpcSigma::LEN], f64) {
    let mut t = to_free(start);
    let cost = |t: &[f64; NP]| -> f64 {
        cells
            .iter()
            .map(|c| {
                let w = (c.n as f64).sqrt();
                let (f, _) = model(t, c.empties, c.depth as f64, c.pc_depth as f64);
                let r = w * (f - c.rms as f64);
                r * r
            })
            .sum()
    };
    let mut best = cost(&t);
    let mut lambda = 1e-3f64;
    for _ in 0..500 {
        let mut ata = [[0.0f64; NP]; NP];
        let mut atb = [0.0f64; NP];
        for c in cells {
            let w = (c.n as f64).sqrt();
            let (f, g) = model(&t, c.empties, c.depth as f64, c.pc_depth as f64);
            let r = w * (c.rms as f64 - f);
            for i in 0..NP {
                atb[i] += w * g[i] * r;
                for j in 0..NP {
                    ata[i][j] += w * g[i] * w * g[j];
                }
            }
        }
        let mut improved = false;
        for _ in 0..12 {
            let mut damped = ata;
            for (i, row) in damped.iter_mut().enumerate() {
                row[i] += lambda * (1.0 + ata[i][i]);
            }
            let Some(step) = solve(damped, atb) else {
                lambda *= 10.0;
                continue;
            };
            let mut cand = t;
            for i in 0..NP {
                cand[i] += step[i];
            }
            let c = cost(&cand);
            if c.is_finite() && c < best {
                t = cand;
                best = c;
                lambda = (lambda * 0.3).max(1e-12);
                improved = true;
                break;
            }
            lambda *= 10.0;
        }
        if !improved {
            break;
        }
    }
    let wsum: f64 = cells.iter().map(|c| c.n as f64).sum();
    (to_coefficients(&t), (best / wsum.max(1.0)).sqrt())
}

struct Args {
    paths: Vec<PathBuf>,
    stride: usize,
    threads: usize,
    max_positions: usize,
    max_depth: u32,
    depths: Vec<u32>,
    min_empties: u32,
    max_empties: u32,
    min_cell: usize,
    empties_bin: u32,
    csv: Option<PathBuf>,
    from_csv: Option<PathBuf>,
    show_cells: bool,
    write: bool,
    alpha: bool,
    alpha_per_stage: usize,
    model: bool,
}

fn parse_args() -> Args {
    let mut a = Args {
        paths: Vec::new(),
        stride: 997usize, // prime stride decorrelates from file order
        max_positions: 2000usize,
        threads: std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4),
        max_depth: 12u32,
        depths: Vec::new(),
        min_empties: 20u32,
        max_empties: 58u32,
        min_cell: 20usize,
        empties_bin: 3u32,
        csv: None,
        from_csv: None,
        show_cells: false,
        write: false,
        alpha: false,
        alpha_per_stage: 2000usize,
        model: false,
    };

    // An unparsable value keeps the default.
    fn set<T: std::str::FromStr>(slot: &mut T, v: Option<String>) {
        if let Some(x) = v.and_then(|v| v.parse().ok()) {
            *slot = x;
        }
    }
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--threads" => set(&mut a.threads, it.next()),
            "--stride" => set(&mut a.stride, it.next()),
            "--max" => set(&mut a.max_positions, it.next()),
            "--max-depth" => set(&mut a.max_depth, it.next()),
            "--min-empties" => set(&mut a.min_empties, it.next()),
            "--max-empties" => set(&mut a.max_empties, it.next()),
            "--min-cell" => set(&mut a.min_cell, it.next()),
            "--empties-bin" => {
                let mut n = 0u32;
                set(&mut n, it.next());
                if n >= 1 {
                    a.empties_bin = n;
                }
            }
            "--csv" => a.csv = it.next().map(PathBuf::from),
            "--from-csv" => a.from_csv = it.next().map(PathBuf::from),
            "--cells" => a.show_cells = true,
            "--write" => a.write = true,
            "--alpha" => a.alpha = true,
            "--model" => a.model = true,
            "--alpha-per-stage" => set(&mut a.alpha_per_stage, it.next()),
            "--depths" => {
                if let Some(v) = it.next() {
                    a.depths = v.split(',').filter_map(|x| x.trim().parse().ok()).collect();
                }
            }
            _ => a.paths.push(PathBuf::from(arg)),
        }
    }
    a
}

fn main() -> ExitCode {
    let Args {
        mut paths,
        stride,
        threads,
        max_positions,
        max_depth,
        mut depths,
        min_empties,
        max_empties,
        min_cell,
        empties_bin,
        csv,
        from_csv,
        show_cells,
        write,
        alpha,
        alpha_per_stage,
        model,
    } = parse_args();
    let want_data = from_csv.is_none();
    if paths.is_empty() || (want_data && paths.len() < 2) {
        eprintln!(
            "usage: nnue_mpccalib [--threads N] [--stride N] [--max N] [--max-depth 12] \
             [--depths a,b,c] [--min-empties 20] [--max-empties 58] \
             [--min-cell 20] [--empties-bin 3] [--csv out.csv] [--cells] [--model] [--write] \
             <trained.bin> <file.rec>..."
        );
        return ExitCode::FAILURE;
    }
    let nnue_path = paths.remove(0);

    if alpha {
        return calibrate_alpha(&nnue_path, &paths, stride, alpha_per_stage, threads, write);
    }
    if model && depths.is_empty() {
        depths = (0..=max_depth).collect();
    }
    let pairs = if model {
        Vec::new()
    } else {
        let Some(pairs) = depth_pairs(max_depth, &mut depths) else {
            return ExitCode::FAILURE;
        };
        pairs
    };
    let rows = match &from_csv {
        Some(path) => read_csv(path, &mut depths),
        None => measure(
            &nnue_path,
            &paths,
            &depths,
            model,
            Scan {
                stride,
                min_empties,
                max_empties,
                max_positions,
                threads,
            },
        ),
    };
    let Ok(rows) = rows else {
        return ExitCode::FAILURE;
    };
    if let Some(path) = &csv {
        write_csv(path, &depths, &rows);
    }
    let kept = keep_finite(&rows);
    if kept.is_empty() {
        eprintln!("nothing left to fit");
        return ExitCode::FAILURE;
    }
    if model {
        let Some(m) = fit_table(&kept, &depths, min_empties, max_empties, min_cell) else {
            eprintln!("too few cells to fit a table; measure more positions");
            return ExitCode::FAILURE;
        };
        report_table(&m);
        if !write {
            println!(
                "not written (pass --write to store this in {})",
                nnue_path.display()
            );
            return ExitCode::SUCCESS;
        }
        if !rewrite_model(&nnue_path, |nn| nn.set_mpc_table(Some(m))) {
            return ExitCode::FAILURE;
        }
        println!("table written to {}", nnue_path.display());
        return ExitCode::SUCCESS;
    }
    let cells = build_cells(&kept, &pairs, &depths, empties_bin, min_cell);
    eprintln!(
        "{} cells with at least {min_cell} samples, over {} (depth, pc_depth) pairs",
        cells.len(),
        pairs.len()
    );
    if cells.len() < 12 {
        eprintln!("too few cells to fit six coefficients; measure more positions");
        return ExitCode::FAILURE;
    }

    let (coef, rmse) = fit(&cells, FIT_START);
    let sigma = MpcSigma::from_array(coef);
    report_pairs(&cells, &pairs, &sigma, coef, rmse);
    if show_cells {
        report_cells(&cells, &sigma);
    }
    report_span(&pairs, &sigma);

    if !write {
        println!(
            "not written (pass --write to store this in {})",
            nnue_path.display()
        );
        return ExitCode::SUCCESS;
    }
    if from_csv.is_some() {
        eprintln!(
            "warning: these values were measured by an earlier run, not by this one -- \
             writing them is only correct if {} holds those same weights",
            nnue_path.display()
        );
    }
    if !rewrite_model(&nnue_path, |nn| nn.set_mpc_sigma(Some(sigma))) {
        return ExitCode::FAILURE;
    }
    println!("sigma written to {}", nnue_path.display());
    ExitCode::SUCCESS
}

fn load_quantized(nnue_path: &Path) -> Option<std::sync::Arc<Nnue>> {
    let mut nn = Nnue::new(KUROOBI_PATTERNS_UNTIED);
    if let Err(err) = nn.load(nnue_path) {
        eprintln!("failed to load {}: {err}", nnue_path.display());
        return None;
    }
    nn.quantize();
    Some(std::sync::Arc::new(nn))
}

fn rewrite_model(nnue_path: &Path, set: impl FnOnce(&mut Nnue)) -> bool {
    let mut nn = Nnue::new(KUROOBI_PATTERNS_UNTIED);
    if let Err(err) = nn.load(nnue_path) {
        eprintln!("failed to re-read {}: {err}", nnue_path.display());
        return false;
    }
    set(&mut nn);
    if let Err(err) = nn.save(nnue_path) {
        eprintln!("failed to write {}: {err}", nnue_path.display());
        return false;
    }
    true
}

struct Scan {
    stride: usize,
    min_empties: u32,
    max_empties: u32,
    max_positions: usize,
    threads: usize,
}

/// The (depth, pc_depth) pairs to fit, and the depths they need searched.
fn depth_pairs(max_depth: u32, depths: &mut Vec<u32>) -> Option<Vec<(u32, u32)>> {
    let mut pairs: Vec<(u32, u32)> = Vec::new();
    for d in kuroobi::midgame::MPC_MIN_DEPTH..=max_depth {
        let p = mpc_reduced_depth(d);
        if p >= 1 && p < d {
            pairs.push((d, p));
        }
    }
    if depths.is_empty() {
        for &(d, p) in &pairs {
            depths.push(d);
            depths.push(p);
        }
        depths.sort_unstable();
        depths.dedup();
    }
    let pairs: Vec<(u32, u32)> = pairs
        .into_iter()
        .filter(|(d, p)| depths.contains(d) && depths.contains(p))
        .collect();
    if pairs.is_empty() {
        eprintln!("no (depth, pc_depth) pair is covered by --depths");
        return None;
    }
    Some(pairs)
}

fn read_csv(path: &Path, depths: &mut Vec<u32>) -> Result<Vec<(u32, Vec<f32>)>, ()> {
    let text = match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(err) => {
            eprintln!("failed to read {}: {err}", path.display());
            return Err(());
        }
    };
    let mut it = text.lines();
    let Some(header) = it.next() else {
        eprintln!("{} is empty", path.display());
        return Err(());
    };
    *depths = header
        .split(',')
        .skip(1)
        .filter_map(|c| c.trim().strip_prefix('d')?.parse().ok())
        .collect();
    let mut out = Vec::new();
    for line in it {
        let mut f = line.split(',');
        let Some(Ok(e)) = f.next().map(str::parse::<u32>) else {
            continue;
        };
        let vals: Vec<f32> = f.filter_map(|v| v.trim().parse().ok()).collect();
        if vals.len() == depths.len() {
            out.push((e, vals));
        }
    }
    eprintln!(
        "re-fitting {} rows from {} at depths {:?}",
        out.len(),
        path.display(),
        depths
    );
    Ok(out)
}

/// Values at `depths` of positions from `paths`: the midgame search's, or with `clock` the game
/// search's, deepened on one table per position (NaN where the depth reaches the end). Without ProbCut;
/// the midgame search clears its table before every depth.
fn measure(
    nnue_path: &Path,
    paths: &[PathBuf],
    depths: &[u32],
    clock: bool,
    Scan {
        stride,
        min_empties,
        max_empties,
        max_positions,
        threads,
    }: Scan,
) -> Result<Vec<(u32, Vec<f32>)>, ()> {
    let nn = load_quantized(nnue_path).ok_or(())?;

    let mut boards = Vec::new();
    'outer: for path in paths {
        let examples = match load_examples_binary(path) {
            Ok(ex) => ex,
            Err(err) => {
                eprintln!("failed to load {}: {err}", path.display());
                return Err(());
            }
        };
        for ex in examples.iter().step_by(stride) {
            let board = ex.board();
            let empties = 64 - (board.black | board.white).count_ones();
            if !(min_empties..=max_empties).contains(&empties) || board.movable() == 0 {
                continue;
            }
            boards.push(board);
            if boards.len() >= max_positions {
                break 'outer;
            }
        }
    }
    eprintln!(
        "measuring {} positions at depths {:?} on {threads} threads",
        boards.len(),
        depths
    );

    let next = AtomicUsize::new(0);
    Ok(std::thread::scope(|s| {
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                let (next, boards, depths) = (&next, &boards, &depths);
                let nn = nn.clone();
                s.spawn(move || {
                    let tt = std::sync::Arc::new(SharedTt::new(18));
                    let mut search = NnueSearch::new(nn.clone(), tt.clone());
                    search.threads = 1; // sequential search keeps the tree fixed
                    let mut game = clock.then(|| ClockSearch::without_probcut(nn, 20));
                    let mut out = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(board) = boards.get(i) else { break };
                        let empties = 64 - (board.black | board.white).count_ones();
                        let vals = match &mut game {
                            Some(g) => {
                                let reach: Vec<u32> =
                                    depths.iter().copied().filter(|&d| d < empties).collect();
                                let mut got = g.values_at(board, &reach).into_iter();
                                depths
                                    .iter()
                                    .map(|&d| match d < empties {
                                        true => got.next().flatten().map_or(f32::NAN, |v| v as f32),
                                        false => f32::NAN,
                                    })
                                    .collect()
                            }
                            None => depths
                                .iter()
                                .map(|&d| {
                                    tt.clear();
                                    search.best_move_deadline(board, d, None).1
                                })
                                .collect(),
                        };
                        out.push((empties, vals));
                    }
                    out
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().unwrap())
            .collect()
    }))
}

fn write_csv(path: &Path, depths: &[u32], rows: &[(u32, Vec<f32>)]) {
    use std::io::Write;
    match std::fs::File::create(path) {
        Ok(f) => {
            let mut w = std::io::BufWriter::new(f);
            let _ = write!(w, "empties");
            for d in depths {
                let _ = write!(w, ",d{d}");
            }
            let _ = writeln!(w);
            for (e, v) in rows {
                let _ = write!(w, "{e}");
                for x in v {
                    let _ = write!(w, ",{x:.3}");
                }
                let _ = writeln!(w);
            }
            eprintln!("raw values written to {}", path.display());
        }
        Err(err) => eprintln!("could not write {}: {err}", path.display()),
    }
}

/// Rows holding a terminal value would dominate the fit.
fn keep_finite(rows: &[(u32, Vec<f32>)]) -> Vec<&(u32, Vec<f32>)> {
    let mut dropped = 0usize;
    let kept: Vec<&(u32, Vec<f32>)> = rows
        .iter()
        .filter(|(_, v)| {
            let ok = v.iter().all(|x| x.is_nan() || x.abs() <= DISC_LIMIT);
            if !ok {
                dropped += 1;
            }
            ok
        })
        .collect();
    eprintln!(
        "excluded {dropped} of {} rows holding a terminal value (|v| > {DISC_LIMIT:.0}), {} left",
        rows.len(),
        kept.len()
    );
    kept
}

fn build_cells(
    kept: &[&(u32, Vec<f32>)],
    pairs: &[(u32, u32)],
    depths: &[u32],
    empties_bin: u32,
    min_cell: usize,
) -> Vec<Cell> {
    let idx = |d: u32| depths.iter().position(|&x| x == d).unwrap();
    struct Acc {
        n: usize,
        sq: f64,
        e_sum: f64,
        e_lo: u32,
        e_hi: u32,
    }
    let mut acc: std::collections::BTreeMap<(u32, u32, u32), Acc> = Default::default();
    for (e, v) in kept {
        for &(d, p) in pairs {
            let err = (v[idx(d)] - v[idx(p)]) as f64;
            let slot = acc.entry((*e / empties_bin, d, p)).or_insert(Acc {
                n: 0,
                sq: 0.0,
                e_sum: 0.0,
                e_lo: u32::MAX,
                e_hi: 0,
            });
            slot.n += 1;
            slot.sq += err * err;
            slot.e_sum += *e as f64;
            slot.e_lo = slot.e_lo.min(*e);
            slot.e_hi = slot.e_hi.max(*e);
        }
    }
    let cells: Vec<Cell> = acc
        .iter()
        .filter(|(_, a)| a.n >= min_cell)
        .map(|(&(_, depth, pc_depth), a)| Cell {
            empties: a.e_sum / a.n as f64,
            e_lo: a.e_lo,
            e_hi: a.e_hi,
            depth,
            pc_depth,
            n: a.n,
            rms: (a.sq / a.n as f64).sqrt() as f32,
        })
        .collect();
    cells
}

fn report_pairs(
    cells: &[Cell],
    pairs: &[(u32, u32)],
    sigma: &MpcSigma,
    coef: [f32; MpcSigma::LEN],
    rmse: f64,
) {
    println!(
        "{:>5} {:>4} {:>8} {:>9} {:>8} {:>8}",
        "depth", "pc", "n", "empties", "measured", "fitted"
    );
    for &(d, p) in pairs {
        let sel: Vec<&Cell> = cells
            .iter()
            .filter(|c| c.depth == d && c.pc_depth == p)
            .collect();
        if sel.is_empty() {
            continue;
        }
        let n: usize = sel.iter().map(|c| c.n).sum();
        let sq: f64 = sel
            .iter()
            .map(|c| (c.rms as f64).powi(2) * c.n as f64)
            .sum();
        let meas = (sq / n as f64).sqrt();
        let lo = sel.iter().map(|c| c.e_lo).min().unwrap();
        let hi = sel.iter().map(|c| c.e_hi).max().unwrap();
        let mid = (lo + hi) / 2;
        let fitted = sigma.value(mid, d, p);
        println!(
            "{d:>5} {p:>4} {n:>8} {:>9} {meas:>8.3} {fitted:>8.3}",
            format!("{lo}-{hi}")
        );
    }
    println!(
        "a={:.6} b={:.6} c={:.6} qa={:.6} qb={:.6} qc={:.6}   (weighted rmse {rmse:.4})",
        coef[0], coef[1], coef[2], coef[3], coef[4], coef[5]
    );
}

fn report_cells(cells: &[Cell], sigma: &MpcSigma) {
    println!();
    println!(
        "{:>5} {:>4} {:>9} {:>8} {:>8} {:>8} {:>8}",
        "depth", "pc", "empties", "n", "measured", "fitted", "err"
    );
    for c in cells {
        let f = sigma.value(c.empties.round() as u32, c.depth, c.pc_depth);
        println!(
            "{:>5} {:>4} {:>9} {:>8} {:>8.3} {:>8.3} {:>+8.3}",
            c.depth,
            c.pc_depth,
            format!("{}-{}", c.e_lo, c.e_hi),
            c.n,
            c.rms,
            f,
            f - c.rms
        );
    }
}

fn report_span(pairs: &[(u32, u32)], sigma: &MpcSigma) {
    let (mut worst_lo, mut worst_hi) = (f32::MAX, 0.0f32);
    let mut floored = 0usize;
    for e in 1..=60u32 {
        for &(d, p) in pairs {
            let sv = e as f32 * sigma.a + d as f32 * sigma.b + p as f32 * sigma.c;
            let raw = sigma.qa * sv * sv + sigma.qb * sv + sigma.qc;
            if raw < 1.0 {
                floored += 1;
            }
            worst_lo = worst_lo.min(raw);
            worst_hi = worst_hi.max(raw);
        }
    }
    println!(
        "over 1..60 empties x {} pairs: raw sigma spans {worst_lo:.2}..{worst_hi:.2}, {floored} \
         of {} cells hit the 1.0 floor",
        pairs.len(),
        60 * pairs.len()
    );
}

const ALPHA_EMPTIES: [u32; 6] = [22, 28, 34, 40, 46, 52];
const ALPHA_DEPTHS: [u32; 3] = [10, 14, 18];
/// Pseudo-samples at a ratio of 1 added to every cell, so thin cells stay near 1.
const ALPHA_PRIOR: f64 = 12.0;

/// Unlike sigma, measured with ProbCut on: α scales the cut as the search makes it.
fn calibrate_alpha(
    nnue_path: &Path,
    paths: &[PathBuf],
    stride: usize,
    per_stage: usize,
    threads: usize,
    write: bool,
) -> ExitCode {
    let Some(nn) = load_quantized(nnue_path) else {
        return ExitCode::FAILURE;
    };

    let mut boards: Vec<kuroobi::Board> = Vec::new();
    let mut per = [0usize; ALPHA_EMPTIES.len()];
    'outer: for path in paths {
        let examples = match load_examples_binary(path) {
            Ok(ex) => ex,
            Err(err) => {
                eprintln!("failed to load {}: {err}", path.display());
                return ExitCode::FAILURE;
            }
        };
        for ex in examples.iter().step_by(stride.max(1)) {
            let board = ex.board();
            let empties = 64 - (board.black | board.white).count_ones();
            let Some(k) = ALPHA_EMPTIES.iter().position(|&e| e == empties) else {
                continue;
            };
            if per[k] >= per_stage || board.movable() == 0 {
                continue;
            }
            per[k] += 1;
            boards.push(board);
            if per.iter().all(|&n| n >= per_stage) {
                break 'outer;
            }
        }
    }
    eprintln!(
        "alpha: {} positions ({per:?} per empty count) on {threads} threads",
        boards.len()
    );

    let mut depths: Vec<u32> = ALPHA_DEPTHS
        .iter()
        .flat_map(|&d| [d, mpc_reduced_depth(d)])
        .collect();
    depths.sort_unstable();
    depths.dedup();
    let next = AtomicUsize::new(0);
    let rows: Vec<(u32, u32, u32, Vec<f32>)> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                let (next, boards, depths, nn) = (&next, &boards, &depths, nn.clone());
                s.spawn(move || {
                    let tt = std::sync::Arc::new(SharedTt::new(20));
                    let mut search = NnueSearch::new(nn, tt.clone());
                    search.threads = 1;
                    search.mpc = true;
                    let mut out = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(board) = boards.get(i) else { break };
                        let mut opp = *board;
                        opp.pass();
                        let vals = depths
                            .iter()
                            .map(|&d| {
                                tt.clear();
                                search.best_move_deadline(board, d, None).1
                            })
                            .collect();
                        out.push((
                            board.empty_count() as u32,
                            board.movable_count() as u32,
                            opp.movable_count() as u32,
                            vals,
                        ));
                    }
                    out
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().unwrap())
            .collect()
    });

    let at = |d: u32| depths.iter().position(|&x| x == d).unwrap();
    let b = MpcAlpha::BUCKETS;
    let (ne, nd) = (ALPHA_EMPTIES.len(), ALPHA_DEPTHS.len());
    let mut cells = vec![0.0f32; nd * ne * b * b];
    for (di, &d) in ALPHA_DEPTHS.iter().enumerate() {
        let (hi, lo) = (at(d), at(mpc_reduced_depth(d)));
        for (ei, &e) in ALPHA_EMPTIES.iter().enumerate() {
            let errs: Vec<(u32, u32, f64)> = rows
                .iter()
                .filter(|r| r.0 == e && r.3[hi].abs() <= DISC_LIMIT && r.3[lo].abs() <= DISC_LIMIT)
                .map(|r| (r.1, r.2, (r.3[hi] - r.3[lo]) as f64))
                .collect();
            if errs.is_empty() {
                continue;
            }
            let rms = (errs.iter().map(|x| x.2 * x.2).sum::<f64>() / errs.len() as f64).sqrt();
            let mut sum = vec![(0.0f64, 0usize); b * b];
            for &(own, opp, err) in &errs {
                let c = &mut sum[MpcAlpha::bucket(own) * b + MpcAlpha::bucket(opp)];
                c.0 += (err / rms).powi(2);
                c.1 += 1;
            }
            for (ci, &(s2, n)) in sum.iter().enumerate() {
                let r = ((s2 + ALPHA_PRIOR) / (n as f64 + ALPHA_PRIOR)).sqrt();
                cells[(di * ne + ei) * b * b + ci] = r as f32;
            }
            println!(
                "depth {d:2} <- {:2}, {e} empties: rms {rms:.2} discs over {}",
                mpc_reduced_depth(d),
                errs.len()
            );
        }
    }
    let table = MpcAlpha {
        depths: ALPHA_DEPTHS.to_vec(),
        empties: ALPHA_EMPTIES.to_vec(),
        cells,
    };
    let (lo, hi) = table
        .cells
        .iter()
        .fold((f32::MAX, f32::MIN), |(a, z), &v| (a.min(v), z.max(v)));
    println!("alpha spans {lo:.2}..{hi:.2}");
    if !write {
        println!(
            "not written (pass --write to store this in {})",
            nnue_path.display()
        );
        return ExitCode::SUCCESS;
    }
    if !rewrite_model(nnue_path, |nn| nn.set_mpc_alpha(Some(table))) {
        return ExitCode::FAILURE;
    }
    println!("alpha written to {}", nnue_path.display());
    ExitCode::SUCCESS
}

/// Rows of each empties count pool its neighbours within this many, weighted less the further off.
const TABLE_WINDOW: u32 = 4;

/// Per empties count and search depth: mean and sigma of the depth's value minus its probe's
/// (`PROBE_DEPTH`), as measured. A depth with too few samples takes the shallower one's cell.
fn fit_table(
    kept: &[&(u32, Vec<f32>)],
    depths: &[u32],
    min_empties: u32,
    max_empties: u32,
    min_cell: usize,
) -> Option<MpcTable> {
    let col = |d: u32| depths.iter().position(|&x| x == d);
    let pairs: Vec<(u32, usize, usize)> = depths
        .iter()
        .filter_map(|&d| {
            let p = *PROBE_DEPTH.get(d as usize)?;
            Some((d, col(d)?, col(u32::try_from(p).ok()?)?))
        })
        .collect();
    let table_depths: Vec<u32> = pairs.iter().map(|p| p.0).collect();
    if table_depths.is_empty() {
        return None;
    }
    let (mut empties, mut cells) = (Vec::new(), Vec::new());
    for e in min_empties..=max_empties {
        let mut row: Vec<[f32; 2]> = Vec::new();
        for &(_, i, j) in &pairs {
            let (mut count, mut n, mut sum, mut sq) = (0usize, 0.0f64, 0.0f64, 0.0f64);
            for (re, v) in kept {
                let off = re.abs_diff(e);
                if off > TABLE_WINDOW || v[i].is_nan() || v[j].is_nan() {
                    continue;
                }
                let w = f64::from(TABLE_WINDOW + 1 - off);
                let x = f64::from(v[i] - v[j]);
                count += 1;
                n += w;
                sum += w * x;
                sq += w * x * x;
            }
            let cell = (count >= min_cell).then(|| {
                let mu = sum / n;
                [
                    mu as f32,
                    ((sq / n - mu * mu).max(0.0).sqrt() as f32).max(1.0),
                ]
            });
            match (cell, row.last()) {
                (Some(c), _) => row.push(c),
                (None, Some(&last)) => row.push(last),
                (None, None) => break,
            }
        }
        if row.len() == pairs.len() {
            empties.push(e);
            cells.extend(row);
        }
    }
    (!empties.is_empty()).then_some(MpcTable {
        empties,
        depths: table_depths,
        cells,
    })
}

fn report_table(t: &MpcTable) {
    print!("empties");
    for d in &t.depths {
        print!(" {:>9}", format!("d{d}"));
    }
    println!("   (mean/sigma)");
    for &e in &t.empties {
        print!("{e:7}");
        for &d in &t.depths {
            let (mu, s) = t.value(e, d);
            print!(" {:>9}", format!("{mu:+.1}/{s:.1}"));
        }
        println!();
    }
}
