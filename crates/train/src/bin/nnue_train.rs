//! Trainer for the NNUE-style evaluator ([`kuroobi::nnue`]).

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use kuroobi::nnue::STAGE_COUNT;
use kuroobi::nnue::{AdamState, Dims, GradSinkOf, MainDims, NnueOf};
#[cfg(not(any(feature = "nnue-web", feature = "order-nnue")))]
use kuroobi::nnue::{EndDims, Nnue};
use kuroobi::pattern::{self, Pattern};
use kuroobi::record::{self, Filter, TeacherPolicy};
use kuroobi::trainer::{
    load_examples_filtered_into, load_examples_range_into, Example, SelectBy, SymPlan, ValError,
};

const LOOKAHEAD_K: u32 = 6;

fn cosine_factor(t: f32) -> f32 {
    0.5 * (1.0 + (std::f32::consts::PI * t).cos())
}

/// A stage's held-out error, and its summed gap between the quantized and the float network.
#[derive(Clone, Copy, Default)]
struct StageVal {
    err: ValError,
    grid: f64,
}

/// The evals run in parallel; the sums run in example order, so the figures do not depend on the thread count.
fn val_by_stage<D: Dims>(nn: &mut NnueOf<D>, val: &[Example]) -> Vec<StageVal> {
    nn.quantize();
    let nn = &*nn;
    let mut evals = vec![(0.0f32, 0.0f32); val.len()];
    let parts = std::thread::available_parallelism().map_or(1, |n| n.get());
    let per = val.len().div_ceil(parts).max(1);
    std::thread::scope(|scope| {
        for (out, exs) in evals.chunks_mut(per).zip(val.chunks(per)) {
            scope.spawn(move || {
                for (o, ex) in out.iter_mut().zip(exs) {
                    let board = ex.board();
                    let ix = nn.indices(ex.black, ex.white);
                    *o = (
                        nn.eval_from_indices(&ix, &board),
                        nn.eval_indices(&board, &ix),
                    );
                }
            });
        }
    });
    let mut acc = vec![StageVal::default(); STAGE_COUNT];
    for (ex, &(q, f)) in val.iter().zip(&evals) {
        let a = &mut acc[kuroobi::nnue::stage(&ex.board())];
        a.err.add(q as f64 - ex.score as f64);
        a.grid += (q - f).abs() as f64;
    }
    acc
}

fn pooled(acc: &[StageVal]) -> StageVal {
    let mut t = StageVal::default();
    for a in acc {
        t.err.merge(&a.err);
        t.grid += a.grid;
    }
    t
}

/// The score selection runs on: the pooled error, or with `stages` the mean of those stages' errors.
fn select_score(acc: &[StageVal], by: SelectBy, stages: Option<(usize, usize)>) -> f64 {
    match stages {
        None => pooled(acc).err.score(by),
        Some((lo, hi)) => {
            acc[lo..=hi].iter().map(|a| a.err.score(by)).sum::<f64>() / (hi - lo + 1) as f64
        }
    }
}

fn print_stage_table(acc: &[StageVal]) {
    println!("  stage  empties       n      MSE      MAE     bias   spread     grid");
    for (st, a) in acc.iter().enumerate() {
        if a.err.n == 0.0 {
            continue;
        }
        let (mse, mae, bias, sd) = a.err.stats();
        println!(
            "  {:>5}  {:>7}  {:>6}  {:>7.3}  {:>7.3}  {:>+7.3}  {:>7.3}  {:>7.3}",
            st,
            60 - st,
            a.err.n as u64,
            mse,
            mae,
            bias,
            sd,
            a.grid / a.err.n
        );
    }
}

const DEFAULT_MAX_EXAMPLES: usize = 48_000_000;

struct Shard {
    parts: Vec<(usize, usize, usize)>,
    examples: usize,
}

fn shards(counts: &[usize], order: &[usize], max: usize) -> Vec<Shard> {
    let mut out: Vec<Shard> = Vec::new();
    let mut cur = Shard {
        parts: Vec::new(),
        examples: 0,
    };
    for &i in order {
        let n = counts[i];
        if !cur.parts.is_empty() && cur.examples + n > max {
            out.push(std::mem::replace(
                &mut cur,
                Shard {
                    parts: Vec::new(),
                    examples: 0,
                },
            ));
        }
        cur.parts.push((i, 0, n));
        cur.examples += n;
    }
    if !cur.parts.is_empty() {
        out.push(cur);
    }
    out
}

fn interleaved_shards(counts: &[usize], rot: &[usize], max: usize) -> Vec<Shard> {
    let total: usize = counts.iter().sum();
    let s = total.div_ceil(max).max(1);
    (0..s)
        .map(|k| {
            let mut shard = Shard {
                parts: Vec::new(),
                examples: 0,
            };
            for (i, &n) in counts.iter().enumerate() {
                let (lo, hi) = (k * n / s, (k + 1) * n / s);
                let len = hi - lo;
                if len == 0 {
                    continue;
                }
                let start = (lo + rot[i]) % n;
                if start + len <= n {
                    shard.parts.push((i, start, len));
                } else {
                    shard.parts.push((i, start, n - start));
                    shard.parts.push((i, 0, len - (n - start)));
                }
                shard.examples += len;
            }
            shard
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn train_pass_minibatch<D: Dims>(
    nn: &mut NnueOf<D>,
    adam: &mut AdamState,
    sinks: &mut Vec<GradSinkOf<D>>,
    examples: &[Example],
    threads: usize,
    batch: usize,
    lr_for_step: &mut impl FnMut() -> f32,
    wd: f32,
    sym: SymPlan,
    heads_only: bool,
) -> f64 {
    let threads = threads.max(1);
    while sinks.len() < threads {
        sinks.push(GradSinkOf::<D>::new(threads));
    }
    let mut sq_total = 0.0f64;
    for (bno, chunk) in examples.chunks(batch.max(1)).enumerate() {
        let bno = bno as u64;
        const PIECE: usize = 256;
        let pieces = chunk.len().div_ceil(PIECE);
        let next = std::sync::atomic::AtomicUsize::new(0);
        let next = &next;
        let nn_ref = &*nn;
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for sink in sinks[..threads].iter_mut() {
                handles.push(scope.spawn(move || {
                    sink.clear();
                    let mut s = 0.0f64;
                    loop {
                        let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if k >= pieces {
                            break;
                        }
                        let lo = k * PIECE;
                        let hi = ((k + 1) * PIECE).min(chunk.len());
                        let mut rs = sym.stream((k as u64 + 1) * 0x1000 + bno + 1);
                        for ex in &chunk[lo..hi] {
                            let ex = sym.apply(ex, &mut rs);
                            let board = ex.board();
                            let stage = kuroobi::nnue::stage(&board);
                            let mob = NnueOf::<D>::mob_index(&board);
                            let ix = nn_ref.indices(ex.black, ex.white);
                            s += nn_ref.grad_black_into(&ix, stage, mob, ex.score, sink) as f64;
                        }
                    }
                    s
                }));
            }
            for h in handles {
                sq_total += h.join().unwrap();
            }
        });
        if heads_only {
            for s in sinks[..threads].iter_mut() {
                s.keep_stage_heads_only();
            }
        }
        let lr = lr_for_step();
        nn.apply_adamw_batch(
            &mut sinks[..threads],
            adam,
            lr,
            wd,
            1.0 / chunk.len() as f32,
        );
    }
    sq_total
}

#[derive(Default)]
struct CkptHeader {
    epoch: usize,
    mb_step: u64,
    mb_total_steps: u64,
    plateau_lr: f32,
    stale: usize,
    best: f64,
    best_train: f64,
    rng: u64,
}

const CKPT_MAGIC: &[u8; 8] = b"BBRVCK03";
/// Before the shared read-out's moments were kept.
const CKPT_MAGIC_NO_FACTOR: &[u8; 8] = b"BBRVCK02";
const CKPT_HEADER_LEN: usize = 512;

fn write_checkpoint<D: Dims>(
    path: &std::path::Path,
    nn: &NnueOf<D>,
    adam: &AdamState,
    h: &CkptHeader,
) -> std::io::Result<()> {
    use std::io::Write;
    let tmp = path.with_extension("part");
    {
        let f = std::fs::File::create(&tmp)?;
        let mut w = std::io::BufWriter::with_capacity(1 << 20, f);
        let text = format!(
            "epoch {}\nmb_step {}\nmb_total_steps {}\nplateau_lr {}\nstale {}\nbest {}\n\
             best_train {}\nrng {}\n",
            h.epoch,
            h.mb_step,
            h.mb_total_steps,
            h.plateau_lr,
            h.stale,
            h.best,
            h.best_train,
            h.rng
        );
        let mut head = [b' '; CKPT_HEADER_LEN];
        let bytes = text.as_bytes();
        if bytes.len() > CKPT_HEADER_LEN {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "checkpoint header does not fit",
            ));
        }
        head[..bytes.len()].copy_from_slice(bytes);
        w.write_all(CKPT_MAGIC)?;
        w.write_all(&head)?;
        // The network's length goes before it; it is filled in once the network is written.
        use std::io::Seek;
        let at = w.stream_position()?;
        w.write_all(&0u64.to_le_bytes())?;
        nn.write_to(&mut w)?;
        let end = w.stream_position()?;
        w.seek(std::io::SeekFrom::Start(at))?;
        w.write_all(&(end - at - 8).to_le_bytes())?;
        w.seek(std::io::SeekFrom::Start(end))?;
        adam.write_state(&mut w)?;
        w.flush()?;
    }
    std::fs::rename(&tmp, path)
}

fn read_checkpoint<D: Dims>(
    path: &std::path::Path,
    nn: &mut NnueOf<D>,
    adam: &mut AdamState,
) -> std::io::Result<CkptHeader> {
    use std::io::Read;
    let f = std::fs::File::open(path)?;
    let mut r = std::io::BufReader::with_capacity(1 << 20, f);
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    if &magic != CKPT_MAGIC && &magic != CKPT_MAGIC_NO_FACTOR {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "not a checkpoint",
        ));
    }
    let mut head = [0u8; CKPT_HEADER_LEN];
    r.read_exact(&mut head)?;
    let mut h = CkptHeader::default();
    for line in String::from_utf8_lossy(&head).lines() {
        let mut it = line.split_whitespace();
        let (Some(k), Some(v)) = (it.next(), it.next()) else {
            continue;
        };
        match k {
            "epoch" => h.epoch = v.parse().unwrap_or(0),
            "mb_step" => h.mb_step = v.parse().unwrap_or(0),
            "mb_total_steps" => h.mb_total_steps = v.parse().unwrap_or(0),
            "plateau_lr" => h.plateau_lr = v.parse().unwrap_or(0.0),
            "stale" => h.stale = v.parse().unwrap_or(0),
            "best" => h.best = v.parse().unwrap_or(f64::INFINITY),
            "best_train" => h.best_train = v.parse().unwrap_or(f64::INFINITY),
            "rng" => h.rng = v.parse().unwrap_or(0),
            _ => {}
        }
    }
    let mut u8b = [0u8; 8];
    r.read_exact(&mut u8b)?;
    let bin_len = u64::from_le_bytes(u8b) as usize;
    let mut bin = (&mut r).take(bin_len as u64);
    nn.read_from(&mut bin)?;
    std::io::copy(&mut bin, &mut std::io::sink())?;
    adam.read_state(&mut r, &magic == CKPT_MAGIC)?;
    Ok(h)
}

struct Args {
    epochs: usize,
    lr: f32,
    decay: f32,
    cosine: bool,
    plateau: usize,
    select_by: SelectBy,
    val_by_stage_report: bool,
    plateau_factor: f32,
    plateau_min: f32,
    wd: f32,
    minibatch: usize,
    adam: bool,
    sym_train: bool,
    lookahead: bool,
    gpu: bool,
    threads: usize,
    limit: Option<usize>,
    filter: Filter,
    policy: TeacherPolicy,
    out: PathBuf,
    val_files: Vec<PathBuf>,
    data_files: Vec<PathBuf>,
    max_examples: usize,
    interleave: bool,
    val_cap: Option<usize>,
    init: Option<PathBuf>,
    init_from_web: Option<PathBuf>,
    checkpoint: Option<PathBuf>,
    resume: Option<PathBuf>,
    start_epoch: usize,
    keep_every: usize,
    keep_best: usize,
    train_stages: Option<(usize, usize)>,
    select_stages: Option<(usize, usize)>,
    factor_heads: bool,
    order: bool,
    endgame: bool,
    init_from_nnue: Option<PathBuf>,
}

fn parse_args() -> Result<Args, String> {
    let mut a = Args {
        epochs: 10,
        lr: 0.02,
        decay: 1.0,
        cosine: false,
        plateau: 0,
        select_by: SelectBy::Mse,
        val_by_stage_report: false,
        plateau_factor: 0.5,
        plateau_min: 1e-6,
        wd: 0.0,
        minibatch: 0,
        adam: false,
        sym_train: false,
        lookahead: false,
        gpu: false,
        threads: 1,
        limit: None,
        filter: Filter::NONE,
        policy: TeacherPolicy::DEFAULT,
        out: PathBuf::from("weights/eval.bin"),
        val_files: Vec::new(),
        data_files: Vec::new(),
        max_examples: DEFAULT_MAX_EXAMPLES,
        interleave: false,
        val_cap: None,
        init: None,
        init_from_web: None,
        checkpoint: None,
        resume: None,
        start_epoch: 1,
        keep_every: 0,
        keep_best: 0,
        train_stages: None,
        select_stages: None,
        factor_heads: false,
        order: false,
        endgame: false,
        init_from_nnue: None,
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        if a.filter.take_flag(&flag, &mut it)? {
            continue;
        }
        let mut value = || it.next().ok_or_else(|| format!("{flag} needs a value"));
        fn num<T: std::str::FromStr>(flag: &str, v: String) -> Result<T, String> {
            v.parse().map_err(|_| format!("{flag} {v}: not a number"))
        }
        match flag.as_str() {
            "--epochs" => a.epochs = num(&flag, value()?)?,
            "--lr" => a.lr = num(&flag, value()?)?,
            "--decay" => a.decay = num(&flag, value()?)?,
            "--cosine" => a.cosine = true,
            "--plateau" => a.plateau = num(&flag, value()?)?,
            "--select-by" => a.select_by = value()?.parse()?,
            "--val-by-stage" => a.val_by_stage_report = true,
            "--train-stages" => {
                let v = value()?;
                let r = v
                    .split_once('-')
                    .and_then(|(lo, hi)| Some((lo.parse().ok()?, hi.parse().ok()?)));
                match r {
                    Some((lo, hi)) if kuroobi::nnue::owns_whole_buckets(lo, hi) => {
                        a.train_stages = Some((lo, hi))
                    }
                    _ => {
                        return Err(format!(
                            "--train-stages {v}: needs LO-HI covering whole 10-stage buckets, e.g. 50-59"
                        ))
                    }
                }
            }
            "--select-stages" => {
                let v = value()?;
                let r = v
                    .split_once('-')
                    .and_then(|(lo, hi)| Some((lo.parse().ok()?, hi.parse().ok()?)));
                match r {
                    Some((lo, hi)) if lo <= hi && hi < STAGE_COUNT => {
                        a.select_stages = Some((lo, hi))
                    }
                    _ => return Err(format!("--select-stages {v}: needs LO-HI, e.g. 38-46")),
                }
            }
            "--order" if cfg!(feature = "order-nnue") => a.order = true,
            "--endgame" if cfg!(not(any(feature = "nnue-web", feature = "order-nnue"))) => {
                a.endgame = true
            }
            "--init-from-nnue" => a.init_from_nnue = Some(PathBuf::from(value()?)),
            "--plateau-factor" => a.plateau_factor = num(&flag, value()?)?,
            "--plateau-min" => a.plateau_min = num(&flag, value()?)?,
            "--wd" => a.wd = num(&flag, value()?)?,
            "--minibatch" => a.minibatch = num(&flag, value()?)?,
            "--adam" => a.adam = true,
            "--search-value-to-ply" => {
                a.policy.search_value_to_ply = Some(num(&flag, value()?)?);
            }
            "--sym-train" => a.sym_train = true,
            "--lookahead" => a.lookahead = true,
            "--gpu" => a.gpu = true,
            "--factor-heads" => a.factor_heads = true,
            "--threads" => a.threads = num(&flag, value()?)?,
            "--limit" => a.limit = Some(num(&flag, value()?)?),
            "--out" => a.out = PathBuf::from(value()?),
            "--val" => a.val_files.push(PathBuf::from(value()?)),
            "--max-examples" => a.max_examples = num(&flag, value()?)?,
            "--interleave" => a.interleave = true,
            "--val-cap" => a.val_cap = Some(num(&flag, value()?)?),
            "--init" => a.init = Some(PathBuf::from(value()?)),
            "--init-from-web" => a.init_from_web = Some(PathBuf::from(value()?)),
            "--checkpoint" => a.checkpoint = Some(PathBuf::from(value()?)),
            "--resume" => a.resume = Some(PathBuf::from(value()?)),
            "--start-epoch" => a.start_epoch = num(&flag, value()?)?,
            "--keep-every" => a.keep_every = num(&flag, value()?)?,
            "--keep-best" => a.keep_best = num(&flag, value()?)?,
            other if other.starts_with('-') => return Err(format!("unknown option {other}")),
            file => a.data_files.push(PathBuf::from(file)),
        }
    }
    Ok(a)
}

fn main() -> ExitCode {
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::FAILURE;
        }
    };
    if args.order {
        // `--order` is only accepted with the feature.
        #[cfg(feature = "order-nnue")]
        return run::<kuroobi::nnue::OrderDims>(args, pattern::KUROOBI_PATTERNS, None);
    }
    #[cfg(not(any(feature = "nnue-web", feature = "order-nnue")))]
    if args.endgame {
        return run_endgame(args);
    }
    run::<MainDims>(args, pattern::KUROOBI_PATTERNS_UNTIED, None)
}

/// The endgame network: the phase tables and output layer of `--init-from-nnue`, trained alone.
#[cfg(not(any(feature = "nnue-web", feature = "order-nnue")))]
fn run_endgame(args: Args) -> ExitCode {
    let mut nn = NnueOf::<EndDims>::new(pattern::KUROOBI_PATTERNS_UNTIED);
    if let Some(p) = &args.init_from_nnue {
        let mut from = Nnue::new(pattern::KUROOBI_PATTERNS_UNTIED);
        if let Err(e) = from.load(p) {
            eprintln!("load {} failed: {e}", p.display());
            return ExitCode::FAILURE;
        }
        nn.start_from(&from);
    }
    run::<EndDims>(args, pattern::KUROOBI_PATTERNS_UNTIED, Some(nn))
}

/// Trains the network of size `D` on `patterns`: the engine's, with `--order` the one that orders the web's solve, or with `--endgame` the endgame network.
fn run<D: Dims>(args: Args, patterns: &'static [Pattern], start: Option<NnueOf<D>>) -> ExitCode {
    let Args {
        epochs,
        lr,
        decay,
        cosine,
        plateau,
        select_by,
        val_by_stage_report,
        plateau_factor,
        plateau_min,
        wd,
        minibatch,
        adam,
        sym_train,
        lookahead,
        gpu,
        threads,
        limit,
        filter,
        policy,
        out,
        val_files,
        data_files,
        max_examples,
        interleave,
        val_cap,
        init,
        init_from_web,
        mut checkpoint,
        resume,
        start_epoch,
        keep_every,
        keep_best,
        train_stages,
        select_stages,
        factor_heads,
        order: _,
        endgame: _,
        init_from_nnue: _,
    } = args;
    if data_files.is_empty() {
        eprintln!(
            "usage: nnue_train [--epochs n] [--lr f] [--plateau n] [--limit n] [--val f]... [--out p] <file.rec>..."
        );
        return ExitCode::FAILURE;
    }
    if minibatch == 0 || !adam {
        eprintln!("nnue_train needs --adam --minibatch n");
        return ExitCode::FAILURE;
    }
    if factor_heads && (!gpu || train_stages.is_some()) {
        eprintln!("--factor-heads needs --gpu and move every stage, so not with --train-stages");
        return ExitCode::FAILURE;
    }
    if keep_best > 0 && val_files.is_empty() {
        eprintln!("--keep-best ranks epochs by val; pass --val");
        return ExitCode::FAILURE;
    }
    // Weight decay and the lookahead pull touch every weight, gradient or not.
    if train_stages.is_some() && (wd != 0.0 || lookahead) {
        eprintln!("--train-stages needs --wd 0 and no --lookahead");
        return ExitCode::FAILURE;
    }

    let load_parts = |parts: &[(usize, usize, usize)]| -> std::io::Result<Vec<Example>> {
        let mut v = Vec::new();
        for &(i, start, len) in parts {
            load_examples_range_into(&data_files[i], &mut v, start, len, &filter, &policy)?;
        }
        Ok(v)
    };
    let counts = match size_files(&data_files, limit) {
        Ok(c) => c,
        Err(()) => return ExitCode::FAILURE,
    };
    let total: usize = counts.iter().sum();
    // Val ignores --limit: it would keep only the earliest stages.
    let mut val = Vec::new();
    for f in &val_files {
        if let Err(e) = load_examples_filtered_into(f, &mut val, None, &filter, &policy) {
            eprintln!("failed to load val {}: {e}", f.display());
            return ExitCode::FAILURE;
        }
    }
    let val_cap = val_cap.unwrap_or(400_000);
    if val.len() > val_cap {
        let step = val.len() / val_cap;
        val = val.iter().step_by(step).copied().collect();
    }
    println!(
        "train {} records in {} files (shard budget {}) / val {} / filter {} / teacher {}",
        total,
        data_files.len(),
        max_examples,
        val.len(),
        filter.describe(),
        policy.describe()
    );

    if checkpoint.is_none() {
        checkpoint.clone_from(&resume);
    }
    if [resume.is_some(), init.is_some(), init_from_web.is_some()]
        .iter()
        .filter(|&&b| b)
        .count()
        > 1
    {
        eprintln!("--resume, --init and --init-from-web all set the weights; pass one");
        return ExitCode::FAILURE;
    }
    let started = start.is_some();
    let mut nn = start.unwrap_or_else(|| NnueOf::<D>::new(patterns));
    match &init {
        Some(p) => match nn.load_f32(p) {
            Ok(()) => println!("resumed from {}", p.display()),
            Err(e) => {
                eprintln!("load {} failed: {e}", p.display());
                return ExitCode::FAILURE;
            }
        },
        None if started => {}
        None => {
            nn.init_weights();
            if let Some(p) = &init_from_web {
                let read = std::fs::File::open(p).and_then(|f| {
                    nn.init_from_web(
                        pattern::KUROOBI_PATTERNS_UNTIED,
                        &mut std::io::BufReader::new(f),
                    )
                });
                match read {
                    Ok(()) => println!("tables from {}", p.display()),
                    Err(e) => {
                        eprintln!("init from {} failed: {e}", p.display());
                        return ExitCode::FAILURE;
                    }
                }
            }
        }
    }
    nn.set_mpc_sigma(None);
    println!(
        "nnue: masks={} H={} features={}",
        patterns.iter().map(|p| p.masks.len()).sum::<usize>(),
        D::H,
        nn.n_features()
    );

    let mut sinks: Vec<GradSinkOf<D>> = Vec::new();
    let mut mb_step: u64 = 0;
    let mut mb_step_done: u64 = 0;
    let base_lr = lr;
    let mut mb_total_steps: u64 = 0;
    println!("adam: moments {} MB", nn.table_len() * 2 * 4 / 1_000_000);
    let mut adam_state = AdamState::new(&nn);
    adam_state.wd = wd;
    if lookahead {
        adam_state.set_lookahead(LOOKAHEAD_K, 0.5);
        println!("adam: lookahead k={LOOKAHEAD_K} alpha=0.5");
    }

    #[cfg(not(feature = "gpu"))]
    if gpu {
        eprintln!("--gpu needs a build with the gpu feature (on by default)");
        return ExitCode::FAILURE;
    }

    let rng_state = std::cell::Cell::new(0x9E3779B97F4A7C15u64);
    let rand = || xorshift(&rng_state);
    let start = (!val.is_empty()).then(|| val_by_stage(&mut nn, &val));
    let mut best = start.as_ref().map_or(f64::INFINITY, |acc| {
        select_score(acc, select_by, select_stages)
    });
    let mut best_train = f64::INFINITY;
    if let Some(acc) = start.as_ref().filter(|_| best.is_finite()) {
        report_start_val(acc, select_by, select_stages, val_by_stage_report);
    }
    let mut sched = Sched {
        plateau_lr: lr,
        stale: 0,
        first_epoch: 1,
        virtual_done: 0,
    };
    match enter_schedule(start_epoch, epochs, resume.is_some(), lr) {
        Ok(Some((first, done))) => {
            sched.first_epoch = first;
            sched.virtual_done = done;
        }
        Ok(None) => {}
        Err(()) => return ExitCode::FAILURE,
    }
    if let Some(path) = &resume {
        let Ok(h) = apply_resume(path, &mut nn, &mut adam_state, &mut sched, &rng_state) else {
            return ExitCode::FAILURE;
        };
        mb_step = h.mb_step;
        mb_step_done = h.mb_step;
        mb_total_steps = h.mb_total_steps;
        best = h.best;
        best_train = if h.best_train > 0.0 {
            h.best_train
        } else {
            f64::INFINITY
        };
        if sched.first_epoch > epochs {
            println!("nothing left to do: --epochs {epochs} already reached");
            return ExitCode::SUCCESS;
        }
    }
    let Sched {
        mut plateau_lr,
        mut stale,
        first_epoch,
        virtual_done,
    } = sched;
    #[cfg(feature = "gpu")]
    let mut gpu_trainer = gpu.then(|| {
        let la = if lookahead {
            (LOOKAHEAD_K, 0.5)
        } else {
            (0, 0.0)
        };
        let factors = kuroobi::nnue::gpu::Factors {
            heads: factor_heads,
        };
        let mut g = kuroobi::nnue::gpu::GpuTrainer::new(&nn, minibatch, &adam_state, la, factors);
        g.set_heads_only(train_stages.is_some());
        g
    });

    let mut next_epoch = None;
    // The epoch's files are written behind the next epoch, which reads the network but does not change it until its last shard.
    let mut nn = std::sync::Arc::new(nn);
    let mut adam_state = std::sync::Arc::new(adam_state);
    let mut saver: Option<std::thread::JoinHandle<Result<(), ()>>> = None;
    let best_list = out.with_extension("best.txt");
    let mut kept_best = if resume.is_some() && keep_best > 0 {
        match read_best_list(&best_list) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("read {} failed: {e}", best_list.display());
                return ExitCode::FAILURE;
            }
        }
    } else {
        Vec::new()
    };
    let saved = |saver: &mut Option<std::thread::JoinHandle<Result<(), ()>>>| {
        saver
            .take()
            .is_none_or(|h| h.join().expect("saver").is_ok())
    };
    for epoch in first_epoch..=epochs {
        let t = Instant::now();
        if epoch == first_epoch && mb_total_steps <= mb_step_done {
            mb_total_steps = u64::MAX;
        }
        let cur_lr = if plateau > 0 {
            plateau_lr
        } else if cosine {
            let t = (epoch as f32 - 1.0) / epochs as f32;
            lr * cosine_factor(t)
        } else {
            lr * decay.powi(epoch as i32 - 1)
        };

        let (plan, mut next) = match next_epoch.take() {
            Some((plan, first)) => (plan, Some(first)),
            None => (epoch_plan(interleave, &counts, max_examples, &rand), None),
        };
        let mut ahead_rng = None;
        let mut sq_total = 0.0f64;
        let mut seen = 0usize;
        let tprof = std::env::var_os("KUROOBI_TRAIN_PROF").is_some();
        #[cfg(feature = "gpu")]
        let want_ckpt = checkpoint.is_some();
        let (mut t_load, mut t_pass) = (0.0f64, 0.0f64);
        // The next shard loads and shuffles behind the GPU pass, from the generator state the pass leaves untouched.
        let prefetch = gpu;
        let load_shuffled = |parts: &[(usize, usize, usize)], rand: &dyn Fn() -> u64| {
            let mut examples = load_parts(parts)?;
            if let Some((lo, hi)) = train_stages {
                examples.retain(|ex| (lo..=hi).contains(&kuroobi::nnue::stage(&ex.board())));
            }
            shuffle(&mut examples, rand);
            Ok::<_, std::io::Error>(examples)
        };
        for (si, shard) in plan.iter().enumerate() {
            if (!gpu || si + 1 == plan.len()) && !saved(&mut saver) {
                return ExitCode::FAILURE;
            }
            let t_l = Instant::now();
            let loaded = next
                .take()
                .unwrap_or_else(|| load_shuffled(&shard.parts, &rand));
            let examples = match loaded {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("load failed: {e}");
                    return ExitCode::FAILURE;
                }
            };
            t_load += t_l.elapsed().as_secs_f64();
            let ts = Instant::now();
            let sym_seed = if sym_train { rand() | 1 } else { 0 };
            let ahead = plan.get(si + 1).filter(|_| prefetch);
            // Past the last shard, the next epoch's plan and first shard draw from the generator in the order they would after it.
            let cross = prefetch && ahead.is_none() && epoch < epochs;
            let load_ahead = &load_shuffled;
            let counts = &counts;
            let (sq, rows) = std::thread::scope(|scope| {
                let worker = (ahead.is_some() || cross).then(|| {
                    let seed = rng_state.get();
                    scope.spawn(move || {
                        let rng = std::cell::Cell::new(seed);
                        let rand = || xorshift(&rng);
                        let next_plan =
                            cross.then(|| epoch_plan(interleave, counts, max_examples, &rand));
                        let parts = match (&next_plan, ahead) {
                            (Some(p), _) => p.first().map_or(&[][..], |s| &s.parts[..]),
                            (None, Some(nx)) => &nx.parts[..],
                            (None, None) => &[][..],
                        };
                        let r = load_ahead(parts, &rand);
                        (next_plan, r, rng.get())
                    })
                });
                let mut sq = 0.0f64;
                let mut rows = 0usize;
                {
                    let sym = SymPlan {
                        seed: sym_seed,
                        fixed: None,
                    };
                    rows += examples.len();
                    let entry_t = virtual_done as f32 / epochs as f32;
                    let mut lr_fn = || {
                        let lr = if cosine {
                            let t = if mb_total_steps == u64::MAX {
                                entry_t
                            } else {
                                mb_step as f32 / mb_total_steps.max(1) as f32
                            };
                            const ETA_MIN: f32 = 1e-8;
                            ETA_MIN + (base_lr - ETA_MIN) * cosine_factor(t.min(1.0))
                        } else {
                            cur_lr
                        };
                        mb_step += 1;
                        lr
                    };
                    macro_rules! cpu_pass {
                        () => {
                            train_pass_minibatch(
                                std::sync::Arc::get_mut(&mut nn).expect("saved"),
                                std::sync::Arc::get_mut(&mut adam_state).expect("saved"),
                                &mut sinks,
                                &examples,
                                threads,
                                minibatch,
                                &mut lr_fn,
                                wd,
                                sym,
                                train_stages.is_some(),
                            )
                        };
                    }
                    #[cfg(feature = "gpu")]
                    let pass = match gpu_trainer.as_mut() {
                        Some(g) => {
                            let sq = g.train_shard(&nn, &examples, threads, &mut lr_fn, wd, sym);
                            if si + 1 == plan.len() {
                                let nn = std::sync::Arc::get_mut(&mut nn).expect("saved");
                                if want_ckpt {
                                    let ad = std::sync::Arc::get_mut(&mut adam_state);
                                    g.download_state(nn, ad.expect("saved"));
                                } else {
                                    g.download(nn);
                                }
                            }
                            sq
                        }
                        None => cpu_pass!(),
                    };
                    #[cfg(not(feature = "gpu"))]
                    let pass = cpu_pass!();
                    sq += pass;
                }
                if let Some(w) = worker {
                    let (next_plan, r, state) = w.join().expect("shard prefetch");
                    match next_plan {
                        Some(p) => {
                            next_epoch = Some((p, r));
                            ahead_rng = Some(state);
                        }
                        None => {
                            rng_state.set(state);
                            next = Some(r);
                        }
                    }
                }
                (sq, rows)
            });
            sq_total += sq;
            seen += rows;
            println!(
                "  epoch {epoch} shard {}/{}: {} examples, train {:.4}  ({:.1}s, {:.0} pos/s)",
                si + 1,
                plan.len(),
                examples.len(),
                sq / rows as f64,
                ts.elapsed().as_secs_f32(),
                rows as f32 / ts.elapsed().as_secs_f32(),
            );
            t_pass += ts.elapsed().as_secs_f64();
        }
        if epoch == first_epoch {
            let per_epoch = mb_step - mb_step_done;
            if virtual_done > 0 {
                let skipped = per_epoch * virtual_done as u64;
                mb_step_done += skipped;
                mb_step += skipped;
            }
            mb_total_steps = mb_step_done + per_epoch * (epochs - first_epoch + 1) as u64;
        }
        let train_mse = sq_total / seen.max(1) as f64;
        let (vm, is_best) = report_epoch(
            std::sync::Arc::get_mut(&mut nn).expect("saved"),
            &val,
            (select_by, select_stages),
            val_by_stage_report,
            EpochLine {
                epoch,
                epochs,
                train_mse,
                seen,
                secs: t.elapsed().as_secs_f32(),
                best,
                best_train,
            },
            tprof.then_some((t_load, t_pass)),
        );
        if !gpu {
            let ad = std::sync::Arc::get_mut(&mut adam_state).expect("saved");
            std::sync::Arc::get_mut(&mut nn)
                .expect("saved")
                .settle_adam(ad, cur_lr, wd);
        }
        let h = CkptHeader {
            epoch,
            mb_step,
            mb_total_steps,
            plateau_lr,
            stale,
            best: if is_best { vm } else { best },
            best_train: if is_best { train_mse } else { best_train },
            rng: rng_state.get(),
        };
        if is_best {
            println!("  saved {}", out.display());
        }
        let every = |e: usize| keep_every > 0 && e.is_multiple_of(keep_every);
        let mut evict = None;
        let mut best_text = None;
        if keep_best > 0 {
            kept_best.push((epoch, vm, train_mse));
            kept_best.sort_by(|a, b| {
                if beats(a.1, a.2, b.1, b.2) {
                    std::cmp::Ordering::Less
                } else if beats(b.1, b.2, a.1, a.2) {
                    std::cmp::Ordering::Greater
                } else {
                    std::cmp::Ordering::Equal
                }
            });
            if kept_best.len() > keep_best {
                let (e, _, _) = kept_best.pop().expect("over the limit");
                evict =
                    (e != epoch && !every(e)).then(|| out.with_extension(format!("ep{e:02}.bin")));
            }
            best_text = Some(
                kept_best
                    .iter()
                    .map(|(e, v, t)| format!("{e} {v} {t}\n"))
                    .collect::<String>(),
            );
        }
        let ranked = kept_best.iter().any(|k| k.0 == epoch);
        let keep =
            (every(epoch) || ranked).then(|| out.with_extension(format!("ep{epoch:02}.bin")));
        let best_list_w = best_list.clone();
        let (nn_w, ad_w) = (nn.clone(), adam_state.clone());
        let (out_w, ckpt_w) = (out.clone(), checkpoint.clone());
        if let Some(state) = ahead_rng {
            rng_state.set(state);
        }
        saver = Some(std::thread::spawn(move || {
            save_epoch(&nn_w, &out_w, ckpt_w.as_deref(), &ad_w, &h, is_best)?;
            if let Some(kept) = keep {
                // The same bytes as last.bin; on APFS the copy is a clone.
                if let Err(e) = std::fs::copy(out_w.with_extension("last.bin"), &kept) {
                    eprintln!("save {} failed: {e}", kept.display());
                    return Err(());
                }
            }
            if let Some(old) = evict {
                if let Err(e) = std::fs::remove_file(&old) {
                    if e.kind() != std::io::ErrorKind::NotFound {
                        eprintln!("remove {} failed: {e}", old.display());
                        return Err(());
                    }
                }
            }
            if let Some(text) = best_text {
                if let Err(e) = std::fs::write(&best_list_w, text) {
                    eprintln!("save {} failed: {e}", best_list_w.display());
                    return Err(());
                }
            }
            Ok(())
        }));
        if is_best {
            best = vm;
            best_train = train_mse;
        }
        if plateau > 0
            && plateau_step(
                &mut plateau_lr,
                &mut stale,
                is_best,
                (plateau, plateau_factor, plateau_min),
            )
        {
            break;
        }
    }
    if !saved(&mut saver) {
        return ExitCode::FAILURE;
    }
    if best.is_finite() && !val.is_empty() {
        println!("best val {best:.4}");
    }
    ExitCode::SUCCESS
}

/// `--keep-best`'s ranking as the last epoch left it: one `epoch val train` line per kept file, best first.
fn read_best_list(path: &std::path::Path) -> std::io::Result<Vec<(usize, f64, f64)>> {
    let text = match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e),
    };
    let bad =
        |l: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, format!("bad line {l:?}"));
    text.lines()
        .map(|l| {
            let mut f = l.split_whitespace();
            let e = f
                .next()
                .and_then(|x| x.parse().ok())
                .ok_or_else(|| bad(l))?;
            let v = f
                .next()
                .and_then(|x| x.parse().ok())
                .ok_or_else(|| bad(l))?;
            let t = f
                .next()
                .and_then(|x| x.parse().ok())
                .ok_or_else(|| bad(l))?;
            Ok((e, v, t))
        })
        .collect()
}

fn xorshift(rng: &std::cell::Cell<u64>) -> u64 {
    let mut state = rng.get();
    let out = kuroobi::trainer::xorshift64star(&mut state);
    rng.set(state);
    out
}

fn shuffle<T>(v: &mut [T], rand: &dyn Fn() -> u64) {
    for i in (1..v.len()).rev() {
        let j = (rand() % (i as u64 + 1)) as usize;
        v.swap(i, j);
    }
}

struct EpochLine {
    epoch: usize,
    epochs: usize,
    train_mse: f64,
    seen: usize,
    secs: f32,
    best: f64,
    best_train: f64,
}

/// Equal at the printed four decimals counts as a tie, and the tie goes to the lower training error.
fn beats(vm: f64, train: f64, best: f64, best_train: f64) -> bool {
    let (a, b) = ((vm * 1e4).round(), (best * 1e4).round());
    a < b || (a == b && train < best_train)
}

/// Validates, prints the epoch's line, and returns the score selection runs on and whether it is the best so far.
fn report_epoch<D: Dims>(
    nn: &mut NnueOf<D>,
    val: &[Example],
    (select_by, stages): (SelectBy, Option<(usize, usize)>),
    table: bool,
    line: EpochLine,
    prof: Option<(f64, f64)>,
) -> (f64, bool) {
    let t_v = Instant::now();
    let acc = val_by_stage(nn, val);
    if let Some((load, pass)) = prof {
        eprintln!(
            "train prof: load {load:.2}s pass {pass:.2}s val {:.2}s",
            t_v.elapsed().as_secs_f64()
        );
    }
    let tot = pooled(&acc);
    let (vmse, vmae, vbias, vsd) = tot.err.stats();
    let vgrid = tot.grid / tot.err.n.max(1.0);
    let vm = select_score(&acc, select_by, stages);
    let is_best = beats(vm, line.train_mse, line.best, line.best_train);
    let marker = if is_best { " *best" } else { "" };
    let EpochLine {
        epoch,
        epochs,
        train_mse,
        seen,
        secs,
        ..
    } = line;
    println!(
        "epoch {epoch:>2}/{epochs}: train {train_mse:.4}  val mse {vmse:.4} mae {vmae:.4} \
         bias {vbias:+.4} spread {vsd:.4} grid {vgrid:.3}{marker}  ({secs:.1}s, {:.0} pos/s)",
        seen as f32 / secs,
    );
    if table {
        print_stage_table(&acc);
    }
    (vm, is_best)
}

struct Sched {
    plateau_lr: f32,
    stale: usize,
    first_epoch: usize,
    virtual_done: usize,
}

fn size_files(files: &[PathBuf], limit: Option<usize>) -> Result<Vec<usize>, ()> {
    let mut c = Vec::with_capacity(files.len());
    for f in files {
        match record::count(f) {
            Ok(n) => c.push(limit.map_or(n, |l| n.min(l))),
            Err(e) => {
                eprintln!("cannot size {}: {e}", f.display());
                return Err(());
            }
        }
    }
    Ok(c)
}

fn report_start_val(
    acc: &[StageVal],
    select_by: SelectBy,
    stages: Option<(usize, usize)>,
    table: bool,
) {
    let (m, a, b, sd) = pooled(acc).err.stats();
    let over = stages.map_or(String::new(), |(lo, hi)| format!(" over stages {lo}-{hi}"));
    println!(
        "starting val mse {m:.4} mae {a:.4} bias {b:+.4} spread {sd:.4}  \
         (selecting on {select_by}{over})"
    );
    if table {
        print_stage_table(acc);
    }
}

/// (first epoch, epochs treated as already run), or None when starting at 1.
fn enter_schedule(
    start_epoch: usize,
    epochs: usize,
    resuming: bool,
    lr: f32,
) -> Result<Option<(usize, usize)>, ()> {
    if start_epoch <= 1 {
        return Ok(None);
    }
    if resuming {
        eprintln!("--start-epoch and --resume both set the schedule's position; pick one");
        return Err(());
    }
    if start_epoch > epochs {
        eprintln!("--start-epoch {start_epoch} is past --epochs {epochs}");
        return Err(());
    }
    let done = start_epoch - 1;
    let f = cosine_factor(done as f32 / epochs as f32);
    println!(
        "entering the schedule at epoch {start_epoch}/{epochs}: lr {:.8} ({f:.3} of {lr:.8})",
        lr * f
    );
    Ok(Some((start_epoch, done)))
}

fn apply_resume<D: Dims>(
    path: &Path,
    nn: &mut NnueOf<D>,
    ad: &mut AdamState,
    sched: &mut Sched,
    rng: &std::cell::Cell<u64>,
) -> Result<CkptHeader, ()> {
    let h = match read_checkpoint(path, nn, ad) {
        Ok(h) => h,
        Err(e) => {
            eprintln!("resume {} failed: {e}", path.display());
            return Err(());
        }
    };
    sched.first_epoch = h.epoch + 1;
    sched.plateau_lr = h.plateau_lr;
    sched.stale = h.stale;
    rng.set(h.rng);
    println!(
        "resumed {} at epoch {} (next {}), best {:.4}, lr {:.8}",
        path.display(),
        h.epoch,
        sched.first_epoch,
        h.best,
        sched.plateau_lr
    );
    Ok(h)
}

fn epoch_plan(
    interleave: bool,
    counts: &[usize],
    max_examples: usize,
    rand: &dyn Fn() -> u64,
) -> Vec<Shard> {
    if interleave {
        let rot: Vec<usize> = counts
            .iter()
            .map(|&n| (rand() % n.max(1) as u64) as usize)
            .collect();
        return interleaved_shards(counts, &rot, max_examples);
    }
    let mut order: Vec<usize> = (0..counts.len()).collect();
    shuffle(&mut order, rand);
    shards(counts, &order, max_examples)
}

fn save_epoch<D: Dims>(
    nn: &NnueOf<D>,
    out: &Path,
    checkpoint: Option<&Path>,
    ad: &AdamState,
    h: &CkptHeader,
    is_best: bool,
) -> Result<(), ()> {
    if let Err(e) = nn.save(&out.with_extension("last.bin")) {
        eprintln!("save failed: {e}");
        return Err(());
    }
    if let Some(path) = checkpoint {
        if let Err(e) = write_checkpoint(path, nn, ad, h) {
            eprintln!("checkpoint failed: {e}");
            return Err(());
        }
        if is_best {
            let b = path.with_extension("best.ckpt");
            if let Err(e) = std::fs::copy(path, &b) {
                eprintln!("keeping {}: {e}", b.display());
            }
        }
    }
    if is_best {
        if let Err(e) = nn.save(out) {
            eprintln!("save failed: {e}");
            return Err(());
        }
    }
    Ok(())
}

/// True once the rate has reached its floor and training should stop.
fn plateau_step(
    plateau_lr: &mut f32,
    stale: &mut usize,
    is_best: bool,
    (plateau, factor, min): (usize, f32, f32),
) -> bool {
    if is_best {
        *stale = 0;
        return false;
    }
    *stale += 1;
    if *stale < plateau {
        return false;
    }
    *plateau_lr *= factor;
    *stale = 0;
    println!("  {plateau} epochs without a best -> lr {:.8}", *plateau_lr);
    if *plateau_lr < min {
        println!("  rate floor reached; stopping");
        return true;
    }
    false
}

#[cfg(test)]
mod shard_tests {
    use super::*;

    #[test]
    fn a_tie_at_four_decimals_goes_to_the_lower_training_error() {
        assert!(beats(11.83619, 10.39, 11.83621, 10.40));
        assert!(!beats(11.83619, 10.41, 11.83621, 10.40));
        assert!(beats(11.8361, 10.50, 11.8362, 10.40));
        assert!(!beats(11.8363, 10.00, 11.8362, 10.40));
    }

    #[test]
    fn interleaving_gives_every_shard_a_slice_of_every_file() {
        let counts = [1_000usize, 250, 7, 400];
        let rot = [999usize, 0, 5, 123];
        let plan = interleaved_shards(&counts, &rot, 600);
        assert_eq!(plan.len(), 3);
        let mut seen = [vec![0u8; 1_000], vec![0; 250], vec![0; 7], vec![0; 400]];
        for shard in &plan {
            assert!(shard.examples <= 600);
            let mut n = 0;
            for &(i, start, len) in &shard.parts {
                assert!(start + len <= counts[i]);
                for c in &mut seen[i][start..start + len] {
                    *c += 1;
                }
                n += len;
            }
            assert_eq!(n, shard.examples);
            let big: usize = shard.parts.iter().filter(|p| p.0 == 0).map(|p| p.2).sum();
            assert!((333..=334).contains(&big));
        }
        assert!(seen.iter().flatten().all(|&c| c == 1));
    }
}
