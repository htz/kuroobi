//! Trains the endgame network ([`kuroobi::endnet`]) on `.rec` records of 11 to 30 empties.
//!
//! Threads update the shared weights without locks: rows collide rarely, and the read-outs average over the collisions.
// The update loops index parallel arrays of one width.
#![allow(clippy::needless_range_loop)]

use kuroobi::bitboard::symmetry;
use kuroobi::endnet::{
    bucket, feature_rows, mobility_input, rows, EndIndexer, EndNet, EndNetWeights, BUCKETS, MASKS,
    PLIES, WIDTH,
};
use kuroobi::nnue::Nnue;
use kuroobi::pattern::NNUE_PATTERNS;
use kuroobi::record::{Record, ScoreKind, SIZE};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

const USAGE: &str =
    "usage: endnet_train --out <endgame.bin> (--from <weights.f32> | --nnue <nnue.bin>)
  [--epochs <n>] [--lr <x>] [--batch <n>] [--threads <n>]
  [--extra <file.rec>] [--repeat <n>] <file.rec>...
The f32 weights are written beside the output as <out>.f32 after every epoch.";

/// Rows round to i8 at `kuroobi::endnet::ONE`, so training holds them where they round without clipping.
const ROW_CLIP: f32 = 127.0 / 255.0;
/// Read-outs learn this many times faster than rows; the mobility weights a fifth of that.
const OUT_LR: f32 = 20.0;
const MOBILITY_LR: f32 = 0.2;
const B1: f32 = 0.9;
const B2: f32 = 0.999;
const EPS: f32 = 1e-8;
const VAL: usize = 400_000;

struct Args {
    out: PathBuf,
    from: Option<PathBuf>,
    nnue: Option<PathBuf>,
    extra: Option<PathBuf>,
    repeat: usize,
    epochs: usize,
    lr: f32,
    batch: usize,
    threads: usize,
    files: Vec<PathBuf>,
}

fn parse_args() -> Result<Args, String> {
    let mut a = Args {
        out: PathBuf::new(),
        from: None,
        nnue: None,
        extra: None,
        repeat: 1,
        epochs: 1,
        lr: 2e-4,
        batch: 1024,
        threads: std::thread::available_parallelism().map_or(1, |n| n.get()),
        files: Vec::new(),
    };
    let mut it = std::env::args().skip(1);
    while let Some(f) = it.next() {
        let mut val = || it.next().ok_or(format!("{f} needs a value"));
        fn num<T: std::str::FromStr>(v: String) -> Result<T, String> {
            v.parse().map_err(|_| format!("bad number {v}"))
        }
        match f.as_str() {
            "--out" => a.out = val()?.into(),
            "--from" => a.from = Some(val()?.into()),
            "--nnue" => a.nnue = Some(val()?.into()),
            "--extra" => a.extra = Some(val()?.into()),
            "--repeat" => a.repeat = num(val()?)?,
            "--epochs" => a.epochs = num(val()?)?,
            "--lr" => a.lr = num(val()?)?,
            "--batch" => a.batch = num(val()?)?,
            "--threads" => a.threads = num(val()?)?,
            other if other.starts_with("--") => return Err(format!("unknown flag {other}")),
            file => a.files.push(file.into()),
        }
    }
    if a.out.as_os_str().is_empty() || a.files.is_empty() || a.from.is_some() == a.nnue.is_some() {
        return Err(USAGE.into());
    }
    Ok(a)
}

#[derive(Clone, Copy)]
struct Pos {
    player: u64,
    opponent: u64,
    target: f32,
}

impl Pos {
    fn empties(&self) -> u8 {
        (!(self.player | self.opponent)).count_ones() as u8
    }
}

fn read(path: &Path) -> std::io::Result<Vec<Pos>> {
    let buf = std::fs::read(path)?;
    Ok(buf
        .as_chunks::<SIZE>()
        .0
        .iter()
        .filter_map(|c| {
            let r = Record::from_bytes(c);
            let e = 60 - i32::from(r.ply);
            let usable = (11..=30).contains(&e)
                && r.score_kind != ScoreKind::Unknown
                && r.score.is_finite()
                && r.score.abs() <= 64.0;
            usable.then_some(Pos {
                player: r.mover,
                opponent: r.opponent,
                target: r.score,
            })
        })
        .collect())
}

fn rng(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s
}

fn shuffle<T>(v: &mut [T], s: &mut u64) {
    for i in (1..v.len()).rev() {
        v.swap(i, (rng(s) % (i as u64 + 1)) as usize);
    }
}

/// The value, with the accumulator and its activations left in `acc` and `act`.
fn forward(
    w: &EndNetWeights,
    e: u8,
    mob: f32,
    feats: &[usize; MASKS],
    acc: &mut [f32; WIDTH],
    act: &mut [f32; WIDTH],
) -> f32 {
    let b = bucket(e);
    acc.copy_from_slice(&w.bias[b * WIDTH..(b + 1) * WIDTH]);
    for &r in feats {
        let at = (b * rows() + r) * WIDTH;
        for (a, x) in acc.iter_mut().zip(&w.rows[at..at + WIDTH]) {
            *a += x;
        }
    }
    let p = PLIES - e as usize;
    let mut v = w.out_bias[p] + w.mobility[p] * mob;
    for k in 0..WIDTH {
        act[k] = acc[k].clamp(0.0, 1.0);
        v += act[k] * act[k] * w.out[p * WIDTH + k];
    }
    v
}

fn mse(w: &EndNetWeights, ix: &EndIndexer, set: &[Pos]) -> f64 {
    let (mut acc, mut act) = ([0.0; WIDTH], [0.0; WIDTH]);
    let sum: f64 = set
        .iter()
        .map(|p| {
            let f = feature_rows(ix, p.player, p.opponent);
            let mob = mobility_input(p.player, p.opponent) as f32;
            let v = forward(w, p.empties(), mob, &f, &mut acc, &mut act);
            f64::from(v - p.target).powi(2)
        })
        .sum();
    sum / set.len().max(1) as f64
}

/// A weight array, with its Adam moments, the threads share.
struct Shared {
    w: *mut f32,
    m: *mut f32,
    v: *mut f32,
}
unsafe impl Sync for Shared {}

impl Shared {
    /// Adam on `n` weights from `at`.
    unsafe fn step(&self, at: usize, n: usize, grad: &[f32], scale: f32, lr: f32, clip: f32) {
        for k in 0..n {
            let g = grad[k] * scale;
            let (m, v, w) = (self.m.add(at + k), self.v.add(at + k), self.w.add(at + k));
            *m = *m * B1 + (1.0 - B1) * g;
            *v = *v * B2 + (1.0 - B2) * g * g;
            *w = (*w - lr * *m / ((*v).sqrt() + EPS)).clamp(-clip, clip);
        }
    }
}

struct Moments {
    m: Vec<f32>,
    v: Vec<f32>,
}

impl Moments {
    fn of(w: &[f32]) -> Moments {
        Moments {
            m: vec![0.0; w.len()],
            v: vec![0.0; w.len()],
        }
    }

    fn share(&mut self, w: &mut [f32]) -> Shared {
        Shared {
            w: w.as_mut_ptr(),
            m: self.m.as_mut_ptr(),
            v: self.v.as_mut_ptr(),
        }
    }
}

struct Trainer<'a> {
    ix: EndIndexer,
    args: &'a Args,
    /// Rows are held still for the first tenth when the read-outs start from nothing.
    freeze_rows: f32,
    moments: [Moments; 5],
    done: AtomicUsize,
}

impl Trainer<'_> {
    fn epoch(&mut self, w: &mut EndNetWeights, data: &[Pos], total: usize, seed: u64) {
        let [mr, mb, mo, mob, mm] = &mut self.moments;
        let shared = [
            mr.share(&mut w.rows),
            mb.share(&mut w.bias),
            mo.share(&mut w.out),
            mob.share(&mut w.out_bias),
            mm.share(&mut w.mobility),
        ];
        let next = AtomicUsize::new(0);
        let (ix, done, args, freeze) = (&self.ix, &self.done, self.args, self.freeze_rows);
        std::thread::scope(|s| {
            for t in 0..args.threads {
                let (shared, next) = (&shared, &next);
                s.spawn(move || {
                    let mut sd = (seed + t as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                    let mut work = Batch::new();
                    loop {
                        let i = next.fetch_add(args.batch, Relaxed);
                        if i >= data.len() {
                            return;
                        }
                        let progress = done.fetch_add(args.batch, Relaxed) as f32 / total as f32;
                        let warm = (progress * 200.0).min(1.0);
                        let wave = 0.5 * (1.0 + (std::f32::consts::PI * progress.min(1.0)).cos());
                        let lr = warm * args.lr * wave.max(0.001);
                        let row_lr = if progress < freeze { 0.0 } else { lr };
                        let chunk = &data[i..(i + args.batch).min(data.len())];
                        unsafe { work.run(shared, ix, chunk, &mut sd, lr, row_lr, args.batch) };
                    }
                });
            }
        });
    }
}

/// One thread's gradients.
struct Batch {
    /// Where a row's gradient starts in `grad`, or `u32::MAX`.
    slot: Vec<u32>,
    touched: Vec<u32>,
    grad: Vec<f32>,
    out: Vec<f32>,
    out_bias: Vec<f32>,
    mobility: Vec<f32>,
    bias: Vec<f32>,
}

impl Batch {
    fn new() -> Batch {
        Batch {
            slot: vec![u32::MAX; BUCKETS * rows()],
            touched: Vec::new(),
            grad: Vec::new(),
            out: vec![0.0; PLIES * WIDTH],
            out_bias: vec![0.0; PLIES],
            mobility: vec![0.0; PLIES],
            bias: vec![0.0; BUCKETS * WIDTH],
        }
    }

    /// Reads and writes the shared weights through raw pointers, as other threads do.
    #[allow(clippy::too_many_arguments)]
    unsafe fn run(
        &mut self,
        shared: &[Shared; 5],
        ix: &EndIndexer,
        chunk: &[Pos],
        sd: &mut u64,
        lr: f32,
        row_lr: f32,
        batch: usize,
    ) {
        let [sr, sb, so, sob, sm] = shared;
        self.touched.clear();
        self.grad.clear();
        for v in [
            &mut self.out,
            &mut self.out_bias,
            &mut self.mobility,
            &mut self.bias,
        ] {
            v.fill(0.0);
        }
        let n_rows = rows();
        let (mut acc, mut gacc) = ([0f32; WIDTH], [0f32; WIDTH]);
        for p in chunk {
            let sym = (rng(sd) & 7) as u8;
            let (bp, bo) = (symmetry(p.player, sym), symmetry(p.opponent, sym));
            let feats = feature_rows(ix, bp, bo);
            let e = p.empties();
            let mob = mobility_input(p.player, p.opponent) as f32;
            let (b, ply) = (bucket(e), PLIES - e as usize);
            let bias = sb.w.add(b * WIDTH);
            for k in 0..WIDTH {
                acc[k] = *bias.add(k);
            }
            for &r in &feats {
                let row = sr.w.add((b * n_rows + r) * WIDTH);
                for k in 0..WIDTH {
                    acc[k] += *row.add(k);
                }
            }
            let out = so.w.add(ply * WIDTH);
            let mut v = *sob.w.add(ply) + *sm.w.add(ply) * mob;
            for k in 0..WIDTH {
                let c = acc[k].clamp(0.0, 1.0);
                v += c * c * *out.add(k);
            }
            // The loss is scaled so the step sizes are those of a unit-variance target.
            let err = (v - p.target) / 8.0;
            for k in 0..WIDTH {
                let c = acc[k].clamp(0.0, 1.0);
                let inside = acc[k] > 0.0 && acc[k] < 1.0;
                gacc[k] = if inside {
                    err * *out.add(k) * 2.0 * c * 0.125
                } else {
                    0.0
                };
                self.out[ply * WIDTH + k] += err * c * c;
                self.bias[b * WIDTH + k] += gacc[k];
            }
            self.out_bias[ply] += err;
            self.mobility[ply] += err * mob * MOBILITY_LR;
            for &r in &feats {
                let id = b * n_rows + r;
                if self.slot[id] == u32::MAX {
                    self.slot[id] = self.touched.len() as u32;
                    self.touched.push(id as u32);
                    self.grad.resize(self.grad.len() + WIDTH, 0.0);
                }
                let at = self.slot[id] as usize * WIDTH;
                for (g, x) in self.grad[at..at + WIDTH].iter_mut().zip(&gacc) {
                    *g += x;
                }
            }
        }
        let scale = 1.0 / batch as f32;
        for (t, &id) in self.touched.iter().enumerate() {
            let g = &self.grad[t * WIDTH..(t + 1) * WIDTH];
            sr.step(id as usize * WIDTH, WIDTH, g, scale, row_lr, ROW_CLIP);
            self.slot[id as usize] = u32::MAX;
        }
        sb.step(0, BUCKETS * WIDTH, &self.bias, scale, row_lr, 1e9);
        so.step(0, PLIES * WIDTH, &self.out, scale, lr * OUT_LR, 1e9);
        sob.step(0, PLIES, &self.out_bias, scale, lr * OUT_LR, 1e9);
        let mob_lr = lr * OUT_LR * MOBILITY_LR;
        sm.step(0, PLIES, &self.mobility, scale, mob_lr, 1e9);
    }
}

fn run(args: &Args) -> Result<(), String> {
    let err = |p: &Path, e: std::io::Error| format!("{}: {e}", p.display());
    let mut sd = 0x9E37_79B9_7F4A_7C15u64;
    let next = AtomicUsize::new(0);
    let parts: Vec<Result<Vec<Pos>, String>> = std::thread::scope(|s| {
        let readers: Vec<_> = (0..args.threads)
            .map(|_| {
                s.spawn(|| {
                    let mut v = Vec::new();
                    while let Some(p) = args.files.get(next.fetch_add(1, Relaxed)) {
                        v.extend(read(p).map_err(|e| err(p, e))?);
                    }
                    Ok(v)
                })
            })
            .collect();
        readers.into_iter().map(|r| r.join().unwrap()).collect()
    });
    let mut data = Vec::new();
    for p in parts {
        data.extend(p?);
    }
    shuffle(&mut data, &mut sd);
    let val = data.split_off(data.len() - VAL.min(data.len() / 20));
    let mut extra_val = Vec::new();
    if let Some(p) = &args.extra {
        let mut x = read(p).map_err(|e| err(p, e))?;
        shuffle(&mut x, &mut sd);
        extra_val = x.split_off(x.len() - (x.len() / 20).min(100_000));
        for _ in 0..args.repeat {
            data.extend_from_slice(&x);
        }
        shuffle(&mut data, &mut sd);
    }
    println!(
        "positions {} val {} extra val {}",
        data.len(),
        val.len(),
        extra_val.len()
    );

    let mut w = match (&args.from, &args.nnue) {
        (Some(p), _) => EndNetWeights::load(p).map_err(|e| err(p, e))?,
        (None, Some(p)) => {
            let mut nn = Nnue::new(NNUE_PATTERNS);
            nn.load(p).map_err(|e| format!("{}: {e}", p.display()))?;
            let (tables, bias) = nn.phase_tables();
            EndNetWeights::from_phase_tables(tables, bias)
        }
        (None, None) => return Err(USAGE.into()),
    };
    if args.nnue.is_some() {
        for x in w.out.iter_mut() {
            *x = ((rng(&mut sd) % 20001) as f32 / 10000.0 - 1.0) * 4.0;
        }
    }
    let mut tr = Trainer {
        ix: EndIndexer::new(),
        args,
        freeze_rows: if args.nnue.is_some() { 0.1 } else { 0.0 },
        moments: [
            Moments::of(&w.rows),
            Moments::of(&w.bias),
            Moments::of(&w.out),
            Moments::of(&w.out_bias),
            Moments::of(&w.mobility),
        ],
        done: AtomicUsize::new(0),
    };
    let total = data.len() * args.epochs;
    let ix = EndIndexer::new();
    println!(
        "epoch 0: val mse {:.3} extra mse {:.3}",
        mse(&w, &ix, &val),
        mse(&w, &ix, &extra_val)
    );
    let floats = args.out.with_extension("f32");
    for ep in 1..=args.epochs {
        let t0 = std::time::Instant::now();
        tr.epoch(&mut w, &data, total, ep as u64 * 1000);
        println!(
            "epoch {ep}: val mse {:.3} extra mse {:.3} ({:.0}s)",
            mse(&w, &ix, &val),
            mse(&w, &ix, &extra_val),
            t0.elapsed().as_secs_f64()
        );
        w.save(&floats).map_err(|e| err(&floats, e))?;
        EndNet::from_weights(&w)
            .save(&args.out)
            .map_err(|e| err(&args.out, e))?;
        shuffle(&mut data, &mut sd);
    }
    Ok(())
}

fn main() -> ExitCode {
    match parse_args().and_then(|a| run(&a)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
