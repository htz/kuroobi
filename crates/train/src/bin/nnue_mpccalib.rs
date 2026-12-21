//! Measures the ProbCut table of one NNUE model and writes it into that model's own weights file.

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicUsize, Ordering};

use kuroobi::clock::{ClockSearch, PROBE_DEPTH};
use kuroobi::nnue::{MpcTable, Nnue};
use kuroobi::pattern::KUROOBI_PATTERNS_UNTIED;
use kuroobi::trainer::load_examples_binary;
use train::{num, value};

const DISC_LIMIT: f32 = 64.0;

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
    csv: Option<PathBuf>,
    from_csv: Option<PathBuf>,
    write: bool,
}

fn parse_args() -> Result<Args, String> {
    let mut a = Args {
        paths: Vec::new(),
        stride: 997, // prime, so it does not follow the file's order
        max_positions: 2000,
        threads: std::thread::available_parallelism().map_or(4, |n| n.get()),
        max_depth: 12,
        depths: Vec::new(),
        min_empties: 20,
        max_empties: 58,
        min_cell: 20,
        csv: None,
        from_csv: None,
        write: false,
    };
    let args = &mut std::env::args().skip(1);
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--threads" => a.threads = num(&flag, args)?,
            "--stride" => a.stride = num(&flag, args)?,
            "--max" => a.max_positions = num(&flag, args)?,
            "--max-depth" => a.max_depth = num(&flag, args)?,
            "--min-empties" => a.min_empties = num(&flag, args)?,
            "--max-empties" => a.max_empties = num(&flag, args)?,
            "--min-cell" => a.min_cell = num(&flag, args)?,
            "--csv" => a.csv = Some(PathBuf::from(value(&flag, args)?)),
            "--from-csv" => a.from_csv = Some(PathBuf::from(value(&flag, args)?)),
            "--write" => a.write = true,
            "--depths" => {
                a.depths = value(&flag, args)?
                    .split(',')
                    .map(|d| d.trim().parse())
                    .collect::<Result<_, _>>()
                    .map_err(|e| format!("{flag}: {e}"))?
            }
            other if other.starts_with('-') => return Err(format!("unknown option {other}")),
            file => a.paths.push(PathBuf::from(file)),
        }
    }
    if a.threads == 0 || a.stride == 0 {
        return Err("--threads and --stride must be at least 1".into());
    }
    if a.depths.is_empty() {
        a.depths = (0..=a.max_depth).collect();
    }
    Ok(a)
}

fn main() -> ExitCode {
    let mut a = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::FAILURE;
        }
    };
    if a.paths.is_empty() || (a.from_csv.is_none() && a.paths.len() < 2) {
        eprintln!(
            "usage: nnue_mpccalib [--threads N] [--stride N] [--max N] [--max-depth 12] \
             [--depths a,b,c] [--min-empties 20] [--max-empties 58] \
             [--min-cell 20] [--csv out.csv] [--from-csv in.csv] [--write] \
             <trained.bin> <file.rec>..."
        );
        return ExitCode::FAILURE;
    }
    let nnue_path = a.paths.remove(0);
    let rows = match &a.from_csv {
        Some(path) => read_csv(path, &mut a.depths),
        None => measure(&nnue_path, &a),
    };
    let Ok(rows) = rows else {
        return ExitCode::FAILURE;
    };
    if let Some(path) = &a.csv {
        write_csv(path, &a.depths, &rows);
    }
    let kept = keep_finite(&rows);
    let Some(table) = fit_table(&kept, &a.depths, a.min_empties, a.max_empties, a.min_cell) else {
        eprintln!("too few cells to fit a table; measure more positions");
        return ExitCode::FAILURE;
    };
    report_table(&table);
    if !a.write {
        println!(
            "not written (pass --write to store this in {})",
            nnue_path.display()
        );
        return ExitCode::SUCCESS;
    }
    if a.from_csv.is_some() {
        eprintln!(
            "warning: these values were measured by an earlier run, not by this one -- \
             writing them is only correct if {} holds those same weights",
            nnue_path.display()
        );
    }
    if let Err(e) = write_table(&nnue_path, table) {
        eprintln!("failed to write {}: {e}", nnue_path.display());
        return ExitCode::FAILURE;
    }
    println!("table written to {}", nnue_path.display());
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

fn write_table(nnue_path: &Path, table: MpcTable) -> std::io::Result<()> {
    let mut nn = Nnue::new(KUROOBI_PATTERNS_UNTIED);
    nn.load_f32(nnue_path)?;
    nn.set_mpc_table(Some(table));
    nn.save(nnue_path)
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

/// The search's values at `depths` of positions from `paths`, without ProbCut, deepened on one table
/// per position (NaN where the depth reaches the end).
fn measure(
    nnue_path: &Path,
    Args {
        paths,
        stride,
        threads,
        max_positions,
        depths,
        min_empties,
        max_empties,
        ..
    }: &Args,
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
        for ex in examples.iter().step_by(*stride) {
            let board = ex.board();
            let empties = 64 - (board.black | board.white).count_ones();
            if !(*min_empties..=*max_empties).contains(&empties) || board.movable() == 0 {
                continue;
            }
            boards.push(board);
            if boards.len() >= *max_positions {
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
    let done = AtomicUsize::new(0);
    let start = std::time::Instant::now();
    let total = boards.len();
    Ok(std::thread::scope(|s| {
        let handles: Vec<_> = (0..*threads)
            .map(|_| {
                let (next, done, boards, depths) = (&next, &done, &boards, depths);
                let nn = nn.clone();
                s.spawn(move || {
                    let mut search = ClockSearch::new(nn, 20, 1, None);
                    search.set_probcut(false);
                    let mut out = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(board) = boards.get(i) else { break };
                        let empties = 64 - (board.black | board.white).count_ones();
                        let reach: Vec<u32> =
                            depths.iter().copied().filter(|&d| d < empties).collect();
                        let mut got = search.values_at(board, &reach).into_iter();
                        let vals = depths
                            .iter()
                            .map(|&d| match d < empties {
                                true => got.next().flatten().map_or(f32::NAN, |v| v as f32),
                                false => f32::NAN,
                            })
                            .collect();
                        out.push((empties, vals));
                        let n = done.fetch_add(1, Ordering::Relaxed) + 1;
                        if n % 10 == 0 || n == total {
                            let secs = start.elapsed().as_secs();
                            let eta = secs * (total - n) as u64 / n as u64;
                            eprintln!(
                                "  {n}/{total} positions  {}m{:02}s elapsed, ~{}m{:02}s left",
                                secs / 60,
                                secs % 60,
                                eta / 60,
                                eta % 60
                            );
                        }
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
