//! NNUE-style non-linear evaluator built on the existing pattern features.

use crate::board::Board;
use crate::color::Color;
use crate::pattern::Pattern;
use crate::pattern_index::{PatternIndexer, PatternIndices, MAX_MASKS};
use crate::position::Position;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

#[cfg(feature = "gpu")]
pub mod gpu;
mod stack_q;
use stack_q::Aligned;

/// One stage per disc count from the opening (0) to the full board (60).
pub const STAGE_COUNT: usize = 61;

pub fn stage(board: &Board) -> usize {
    60usize
        .saturating_sub(board.empty_count() as usize)
        .min(STAGE_COUNT - 1)
}

#[cfg(not(feature = "nnue-web"))]
pub const H: usize = 128;
/// Kuroobi for web's network: 25.1 MB brotli as i8 tables, inside the 30 MB a page should fetch.
#[cfg(feature = "nnue-web")]
pub const H: usize = 64;

pub const ACC_DIMS: usize = 2 * H;

const ACT_SCALE: f32 = 255.0 / 256.0;

const SO_STAGES: usize = 60;

#[inline]
fn so_stage(stage: usize) -> usize {
    stage.min(SO_STAGES - 1)
}

const SO_L1: usize = 16;
const SO_L2: usize = 64;
const SO_SCORE: f32 = 64.0;

#[cfg(not(feature = "nnue-web"))]
const PA_DIMS: usize = 128;
#[cfg(not(feature = "nnue-web"))]
const PA_BUCKETS: usize = 6;
#[cfg(feature = "nnue-web")]
const PA_DIMS: usize = 16;
#[cfg(feature = "nnue-web")]
const PA_BUCKETS: usize = 1;

const _: () = assert!(SO_STAGES.is_multiple_of(PA_BUCKETS));

/// True when the stages own every phase-adaptive bucket they touch, so training them alone moves no other stage.
pub fn owns_whole_buckets(lo: usize, hi: usize) -> bool {
    let w = SO_STAGES / PA_BUCKETS;
    lo <= hi && hi < SO_STAGES && lo.is_multiple_of(w) && (hi + 1).is_multiple_of(w)
}

const SO_SKIP: usize = H + PA_DIMS;
const SO_OUT_IN: usize = SO_L2 + SO_SKIP;

/// A stack array of one of a network's widths, which a generic length cannot size.
pub trait Scratch<T: Copy>: Copy + Send + Sync + AsRef<[T]> + AsMut<[T]> {
    fn splat(v: T) -> Self;
}

impl<T: Copy + Send + Sync, const N: usize> Scratch<T> for [T; N] {
    #[inline(always)]
    fn splat(v: T) -> Self {
        [v; N]
    }
}

mod sealed {
    pub trait Sealed {}
}

/// One network's size: its widths, and stack arrays of exactly those widths for the integer read-out.
pub trait Dims: sealed::Sealed + Sized + Send + Sync + 'static {
    /// Transformer lanes after pairing; the accumulator holds twice as many.
    const H: usize;
    const PA: usize;
    const PA_BUCKETS: usize;
    const L1: usize;
    const L2: usize;
    /// Whether evaluations go through the cache every thread shares.
    const CACHED: bool;
    /// Divides the transformer's and the output layer's starting weights.
    const FT_INIT_DIV: f32;
    const OUT_INIT_DIV: f32;

    const ACC: usize = 2 * Self::H;
    const SKIP: usize = Self::H + Self::PA;
    const L1_IN: usize = Self::SKIP + 1;
    const OUT_IN: usize = Self::L2 + Self::SKIP;
    const SO_SIZES: (usize, usize, usize, usize, usize, usize) = (
        SO_STAGES * Self::L1 * Self::L1_IN,
        SO_STAGES * Self::L1,
        SO_STAGES * Self::L2 * (Self::L1 * 2),
        SO_STAGES * Self::L2,
        SO_STAGES * Self::OUT_IN,
        SO_STAGES,
    );
    const SO_LEN: usize = Self::SO_SIZES.0
        + Self::SO_SIZES.1
        + Self::SO_SIZES.2
        + Self::SO_SIZES.3
        + Self::SO_SIZES.4
        + Self::SO_SIZES.5;

    /// `[T; ACC]`.
    type Acc<T: Copy + Send + Sync>: Scratch<T>;
    /// `[T; H]`.
    type Half<T: Copy + Send + Sync>: Scratch<T>;
    /// `[T; SKIP]`.
    type Skip<T: Copy + Send + Sync>: Scratch<T>;
    /// `[T; PA]`.
    type Pa<T: Copy + Send + Sync>: Scratch<T>;
    /// `[T; SKIP + 8]`, `L1`'s input padded as the read-out lays it out.
    type L1In<T: Copy + Send + Sync>: Scratch<T>;
    /// `[T; 2 * L1]`, `L2`'s input.
    type A1<T: Copy + Send + Sync>: Scratch<T>;
    /// `[T; OUT_IN]`.
    type Out<T: Copy + Send + Sync>: Scratch<T>;
    /// `[T; L1]`.
    type L1Out<T: Copy + Send + Sync>: Scratch<T>;
    /// `[T; L2]`.
    type L2Out<T: Copy + Send + Sync>: Scratch<T>;
    /// `[T; H / 8]`, `[T; PA / 8]`, `[T; L1 / 4]` and `[T; L2 / 4]`: the same widths in SIMD vectors.
    type H8<T: Copy + Send + Sync>: Scratch<T>;
    type Pa8<T: Copy + Send + Sync>: Scratch<T>;
    type L1Q<T: Copy + Send + Sync>: Scratch<T>;
    type L2Q<T: Copy + Send + Sync>: Scratch<T>;

    #[inline]
    fn pa_bucket(stage: usize) -> usize {
        so_stage(stage) * Self::PA_BUCKETS / SO_STAGES
    }

    /// The integer read-out's sum for `rows`, the side to move's feature rows ([`NnueOf::features_player`]).
    fn read_out(net: &NnueOf<Self>, rows: &[u32; MAX_MASKS], stage: usize, mob: usize) -> i32;
}

/// The network the engine evaluates with ([`Nnue`]).
pub struct MainDims;

impl sealed::Sealed for MainDims {}

impl Dims for MainDims {
    const H: usize = H;
    const PA: usize = PA_DIMS;
    const PA_BUCKETS: usize = PA_BUCKETS;
    const L1: usize = SO_L1;
    const L2: usize = SO_L2;
    const CACHED: bool = true;
    const FT_INIT_DIV: f32 = 1.0;
    const OUT_INIT_DIV: f32 = 1.0;

    type Acc<T: Copy + Send + Sync> = [T; ACC_DIMS];
    type Half<T: Copy + Send + Sync> = [T; H];
    type Skip<T: Copy + Send + Sync> = [T; SO_SKIP];
    type Pa<T: Copy + Send + Sync> = [T; PA_DIMS];
    type L1In<T: Copy + Send + Sync> = [T; SO_SKIP + 8];
    type A1<T: Copy + Send + Sync> = [T; SO_L1 * 2];
    type Out<T: Copy + Send + Sync> = [T; SO_OUT_IN];
    type L1Out<T: Copy + Send + Sync> = [T; SO_L1];
    type L2Out<T: Copy + Send + Sync> = [T; SO_L2];
    type H8<T: Copy + Send + Sync> = [T; H / 8];
    type Pa8<T: Copy + Send + Sync> = [T; PA_DIMS / 8];
    type L1Q<T: Copy + Send + Sync> = [T; SO_L1 / 4];
    type L2Q<T: Copy + Send + Sync> = [T; SO_L2 / 4];

    #[inline(always)]
    fn read_out(net: &Nnue, rows: &[u32; MAX_MASKS], stage: usize, mob: usize) -> i32 {
        net.sq.read_out(net, rows, stage, mob)
    }
}

/// The network the web build orders the solve with at 20 empties and below ([`OrderNnue`]): 2.0 MB as i8 tables.
#[cfg(feature = "order-nnue")]
pub struct OrderDims;

#[cfg(feature = "order-nnue")]
const ORDER_H: usize = 8;
#[cfg(feature = "order-nnue")]
const ORDER_PA: usize = 8;
#[cfg(feature = "order-nnue")]
const ORDER_L1: usize = 4;
#[cfg(feature = "order-nnue")]
const ORDER_L2: usize = 16;

#[cfg(feature = "order-nnue")]
impl sealed::Sealed for OrderDims {}

#[cfg(feature = "order-nnue")]
impl Dims for OrderDims {
    const H: usize = ORDER_H;
    const PA: usize = ORDER_PA;
    const PA_BUCKETS: usize = 1;
    const L1: usize = ORDER_L1;
    const L2: usize = ORDER_L2;
    // Computing it is faster than eight threads sharing a cache line: 2-3% faster solves without the cache.
    const CACHED: bool = false;
    // A random start over 80,919 tied rows saturates the accumulator past 1, and outputs of +-600 discs kill the activations.
    const FT_INIT_DIV: f32 = 4.0;
    const OUT_INIT_DIV: f32 = SO_SCORE;

    type Acc<T: Copy + Send + Sync> = [T; 2 * ORDER_H];
    type Half<T: Copy + Send + Sync> = [T; ORDER_H];
    type Skip<T: Copy + Send + Sync> = [T; ORDER_H + ORDER_PA];
    type Pa<T: Copy + Send + Sync> = [T; ORDER_PA];
    type L1In<T: Copy + Send + Sync> = [T; ORDER_H + ORDER_PA + 8];
    type A1<T: Copy + Send + Sync> = [T; ORDER_L1 * 2];
    type Out<T: Copy + Send + Sync> = [T; ORDER_L2 + ORDER_H + ORDER_PA];
    type L1Out<T: Copy + Send + Sync> = [T; ORDER_L1];
    type L2Out<T: Copy + Send + Sync> = [T; ORDER_L2];
    type H8<T: Copy + Send + Sync> = [T; ORDER_H / 8];
    type Pa8<T: Copy + Send + Sync> = [T; ORDER_PA / 8];
    type L1Q<T: Copy + Send + Sync> = [T; ORDER_L1 / 4];
    type L2Q<T: Copy + Send + Sync> = [T; ORDER_L2 / 4];

    #[inline(always)]
    fn read_out(net: &OrderNnue, rows: &[u32; MAX_MASKS], stage: usize, mob: usize) -> i32 {
        net.sq.read_out_portable(net, rows, stage, mob)
    }
}

/// What the endgame network ([`crate::endnet`]) trains as: the phase tables and the output layer that reads them.
/// The other layers start at zero and, with every gradient they get zero, stay there.
#[cfg(not(feature = "nnue-web"))]
pub struct EndDims;

#[cfg(not(feature = "nnue-web"))]
const END_H: usize = 16;
#[cfg(not(feature = "nnue-web"))]
const END_PA: usize = crate::endnet::WIDTH;
#[cfg(not(feature = "nnue-web"))]
const END_L1: usize = 4;
#[cfg(not(feature = "nnue-web"))]
const END_L2: usize = 16;

#[cfg(not(feature = "nnue-web"))]
impl sealed::Sealed for EndDims {}

#[cfg(not(feature = "nnue-web"))]
impl Dims for EndDims {
    const H: usize = END_H;
    const PA: usize = END_PA;
    const PA_BUCKETS: usize = PA_BUCKETS;
    const L1: usize = END_L1;
    const L2: usize = END_L2;
    const CACHED: bool = false;
    const FT_INIT_DIV: f32 = 1.0;
    const OUT_INIT_DIV: f32 = 1.0;

    type Acc<T: Copy + Send + Sync> = [T; 2 * END_H];
    type Half<T: Copy + Send + Sync> = [T; END_H];
    type Skip<T: Copy + Send + Sync> = [T; END_H + END_PA];
    type Pa<T: Copy + Send + Sync> = [T; END_PA];
    type L1In<T: Copy + Send + Sync> = [T; END_H + END_PA + 8];
    type A1<T: Copy + Send + Sync> = [T; END_L1 * 2];
    type Out<T: Copy + Send + Sync> = [T; END_L2 + END_H + END_PA];
    type L1Out<T: Copy + Send + Sync> = [T; END_L1];
    type L2Out<T: Copy + Send + Sync> = [T; END_L2];
    type H8<T: Copy + Send + Sync> = [T; END_H / 8];
    type Pa8<T: Copy + Send + Sync> = [T; END_PA / 8];
    type L1Q<T: Copy + Send + Sync> = [T; END_L1 / 4];
    type L2Q<T: Copy + Send + Sync> = [T; END_L2 / 4];

    fn read_out(net: &NnueOf<EndDims>, rows: &[u32; MAX_MASKS], stage: usize, mob: usize) -> i32 {
        net.sq.read_out_portable(net, rows, stage, mob)
    }
}

#[cfg(not(feature = "nnue-web"))]
impl NnueOf<EndDims> {
    /// Starts from the engine's phase tables and the weights its output layer reads them with.
    pub fn start_from(&mut self, nn: &Nnue) {
        self.pa.copy_from_slice(&nn.pa);
        self.pa_bias.copy_from_slice(&nn.pa_bias);
        self.so_out_b.copy_from_slice(&nn.so_out_b);
        for st in 0..SO_STAGES {
            let from = st * MainDims::OUT_IN + SO_L2 + H;
            let to = st * EndDims::OUT_IN + END_L2 + END_H;
            self.so_out_w[to..to + END_PA].copy_from_slice(&nn.so_out_w[from..from + END_PA]);
        }
    }

    pub fn to_end_net(&self) -> crate::endnet::EndNetWeights {
        use crate::endnet::{EndNetWeights, BUCKETS, PLIES, WIDTH};
        let first = SO_STAGES - PLIES;
        let bucket = EndDims::PA_BUCKETS - BUCKETS;
        let out = (first..SO_STAGES)
            .flat_map(|st| {
                let at = st * EndDims::OUT_IN + END_L2 + END_H;
                self.so_out_w[at..at + WIDTH].iter()
            })
            .map(|w| w * ACT_SCALE * SO_SCORE)
            .collect();
        EndNetWeights {
            rows: self.pa[bucket * self.n_features * WIDTH..].to_vec(),
            bias: self.pa_bias[bucket * WIDTH..].to_vec(),
            out,
            out_bias: self.so_out_b[first..]
                .iter()
                .map(|b| b * SO_SCORE)
                .collect(),
            mobility: vec![0.0; PLIES],
        }
    }
}

/// The engine's network.
pub type Nnue = NnueOf<MainDims>;
/// The network the web build orders the solve's last plies with (`endgame.bin`).
#[cfg(feature = "order-nnue")]
pub type OrderNnue = NnueOf<OrderDims>;

#[inline]
fn mob_unit(mob: usize) -> f32 {
    (mob as f32 * (7.0 / 255.0)).min(1.0)
}

fn so_moment_shapes<D: Dims>() -> Vec<Vec<f32>> {
    vec![
        vec![0.0; D::SO_SIZES.0],
        vec![0.0; D::SO_SIZES.1],
        vec![0.0; D::SO_SIZES.2],
        vec![0.0; D::SO_SIZES.3],
        vec![0.0; D::SO_SIZES.4],
        vec![0.0; D::SO_SIZES.5],
    ]
}

const GRAD_CLIP_NORM: f32 = 1.0;

pub struct AdamState {
    beta1: f32,
    beta2: f32,
    eps: f32,
    /// Only recorded in the checkpoint; the step takes its own.
    pub wd: f32,
    m_ft: Vec<f32>,
    v_ft: Vec<f32>,
    m_ft_bias: Vec<f32>,
    v_ft_bias: Vec<f32>,
    m_so: Vec<Vec<f32>>,
    v_so: Vec<Vec<f32>>,
    ft_scratch: Vec<f32>,
    ft_stamp: Vec<u32>,
    ft_last: Vec<u32>,
    pa_last: Vec<u32>,
    m_pa: Vec<f32>,
    v_pa: Vec<f32>,
    m_pa_bias: Vec<f32>,
    v_pa_bias: Vec<f32>,
    pa_scratch: Vec<f32>,
    pa_stamp: Vec<u32>,
    pa_touched: Vec<Vec<u32>>,
    t: u32,
    la_k: u32,
    la_alpha: f32,
    la_step: u32,
    la_slow: Vec<Vec<f32>>,
    /// Moments of the read-out every stage shares; empty without one.
    m_factor: Vec<f32>,
    v_factor: Vec<f32>,
    stamp_cur: u32,
    ft_touched: Vec<Vec<u32>>,
    /// The last step's clipping factor, which the next step's table rows take: the GPU steps each row as it finishes summing it, before the step's norm is known. 0 before the first step, whose norm is unknown and can be large.
    pub(crate) clip: f32,
}

/// Little-endian words a block at a time: one `write_all` per word made a 13 GB checkpoint take 16 s.
fn write_words<T: Copy, const N: usize>(
    w: &mut impl std::io::Write,
    xs: &[T],
    le: impl Fn(T) -> [u8; N],
) -> std::io::Result<()> {
    const BLOCK: usize = 1 << 16;
    let mut buf = Vec::with_capacity(BLOCK * N);
    for chunk in xs.chunks(BLOCK) {
        buf.clear();
        for &x in chunk {
            buf.extend_from_slice(&le(x));
        }
        w.write_all(&buf)?;
    }
    Ok(())
}

/// The reading twin of [`write_words`], a block at a time.
fn read_words<T, const N: usize>(
    r: &mut dyn std::io::Read,
    xs: &mut [T],
    from: impl Fn([u8; N]) -> T,
) -> std::io::Result<()> {
    const BLOCK: usize = 1 << 16;
    let mut buf = vec![0u8; BLOCK.min(xs.len()) * N];
    for chunk in xs.chunks_mut(BLOCK) {
        let b = &mut buf[..chunk.len() * N];
        r.read_exact(b)?;
        for (x, &w) in chunk.iter_mut().zip(b.as_chunks::<N>().0) {
            *x = from(w);
        }
    }
    Ok(())
}

macro_rules! adam_flat_tables {
    ($s:ident, $f:ident) => {
        $f!($s.m_ft);
        $f!($s.v_ft);
        $f!($s.m_ft_bias);
        $f!($s.v_ft_bias);
        $f!($s.m_pa);
        $f!($s.v_pa);
        $f!($s.m_pa_bias);
        $f!($s.v_pa_bias);
    };
}

macro_rules! adam_nested_tables {
    ($s:ident, $f:ident) => {
        $f!($s.m_so);
        $f!($s.v_so);
        $f!($s.la_slow);
    };
}

impl AdamState {
    pub fn write_state(&self, w: &mut impl std::io::Write) -> std::io::Result<()> {
        for v in [self.beta1, self.beta2, self.eps, self.wd, self.la_alpha] {
            w.write_all(&v.to_le_bytes())?;
        }
        for v in [self.t, self.la_k, self.la_step, self.stamp_cur] {
            w.write_all(&v.to_le_bytes())?;
        }
        let me = self;
        macro_rules! put {
            ($t:expr) => {{
                w.write_all(&($t.len() as u64).to_le_bytes())?;
                write_words(w, &$t, |x| x.to_le_bytes())?;
            }};
        }
        adam_flat_tables!(me, put);
        put!(me.ft_last);
        put!(me.pa_last);
        macro_rules! put_nested {
            ($t:expr) => {{
                w.write_all(&($t.len() as u64).to_le_bytes())?;
                for inner in $t.iter() {
                    put!(inner);
                }
            }};
        }
        adam_nested_tables!(me, put_nested);
        put!(me.m_factor);
        put!(me.v_factor);
        w.write_all(&me.clip.to_le_bytes())
    }

    /// `factor`: the state was written with the shared read-out's moments at its end.
    pub fn read_state(&mut self, r: &mut impl std::io::Read, factor: bool) -> std::io::Result<()> {
        use std::io::{Error, ErrorKind, Read};
        fn word(r: &mut dyn Read) -> std::io::Result<[u8; 4]> {
            let mut b = [0u8; 4];
            r.read_exact(&mut b)?;
            Ok(b)
        }
        fn take_len(r: &mut dyn Read) -> std::io::Result<usize> {
            let mut b = [0u8; 8];
            r.read_exact(&mut b)?;
            Ok(u64::from_le_bytes(b) as usize)
        }
        fn fill<T>(r: &mut dyn Read, dst: &mut [T], from: fn([u8; 4]) -> T) -> std::io::Result<()> {
            let n = take_len(r)?;
            if n != dst.len() {
                return Err(Error::new(
                    ErrorKind::InvalidData,
                    format!(
                        "checkpoint table is {n} cells, this model wants {}",
                        dst.len()
                    ),
                ));
            }
            read_words(r, dst, from)
        }

        for v in [
            &mut self.beta1,
            &mut self.beta2,
            &mut self.eps,
            &mut self.wd,
            &mut self.la_alpha,
        ] {
            *v = f32::from_le_bytes(word(r)?);
        }
        for v in [
            &mut self.t,
            &mut self.la_k,
            &mut self.la_step,
            &mut self.stamp_cur,
        ] {
            *v = u32::from_le_bytes(word(r)?);
        }

        let me = self;
        macro_rules! get {
            ($t:expr) => {
                fill(r, &mut $t, f32::from_le_bytes)?
            };
        }
        adam_flat_tables!(me, get);
        fill(r, &mut me.ft_last, u32::from_le_bytes)?;
        fill(r, &mut me.pa_last, u32::from_le_bytes)?;
        macro_rules! get_sized {
            ($t:expr) => {{
                let n = take_len(r)?;
                $t.resize(n, 0.0);
                read_words(r, &mut $t[..], f32::from_le_bytes)?;
            }};
        }
        macro_rules! get_nested {
            ($t:expr) => {{
                let outer = take_len(r)?;
                if $t.len() != outer {
                    $t.resize(outer, Vec::new());
                }
                for inner in $t.iter_mut() {
                    get_sized!(inner);
                }
            }};
        }
        adam_nested_tables!(me, get_nested);
        if factor {
            get_sized!(me.m_factor);
            get_sized!(me.v_factor);
        }
        // Absent from checkpoints older than it: those resume as a first step does.
        let mut b = [0u8; 4];
        me.clip = match r.read_exact(&mut b) {
            Ok(()) => f32::from_le_bytes(b),
            Err(e) if e.kind() == ErrorKind::UnexpectedEof => 0.0,
            Err(e) => return Err(e),
        };
        Ok(())
    }

    pub fn set_lookahead(&mut self, k: u32, alpha: f32) {
        self.la_k = k;
        self.la_alpha = alpha;
        self.la_step = 0;
        self.la_slow.clear();
    }

    pub fn new<D: Dims>(nn: &NnueOf<D>) -> AdamState {
        AdamState {
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            wd: 0.0,
            m_ft: vec![0.0; nn.ft.len()],
            v_ft: vec![0.0; nn.ft.len()],
            m_ft_bias: vec![0.0; D::ACC],
            v_ft_bias: vec![0.0; D::ACC],
            m_so: so_moment_shapes::<D>(),
            v_so: so_moment_shapes::<D>(),
            ft_scratch: Vec::new(),
            ft_stamp: Vec::new(),
            ft_last: vec![0; nn.ft.len() / D::ACC],
            pa_last: vec![0; nn.pa.len() / D::PA],
            m_pa: vec![0.0; nn.pa.len()],
            v_pa: vec![0.0; nn.pa.len()],
            m_pa_bias: vec![0.0; D::PA * D::PA_BUCKETS],
            v_pa_bias: vec![0.0; D::PA * D::PA_BUCKETS],
            pa_scratch: Vec::new(),
            pa_stamp: Vec::new(),
            pa_touched: Vec::new(),
            t: 0,
            la_k: 0,
            la_alpha: 0.5,
            la_step: 0,
            la_slow: Vec::new(),
            m_factor: Vec::new(),
            v_factor: Vec::new(),
            stamp_cur: 0,
            ft_touched: Vec::new(),
            clip: 0.0,
        }
    }
}

#[inline]
fn stack_inputs<D: Dims>(acc: &D::Half<f32>, pa: &D::Pa<f32>) -> D::Skip<f32> {
    let mut xin = D::Skip::<f32>::splat(0.0);
    let x = xin.as_mut();
    for (xv, &a) in x.iter_mut().zip(acc.as_ref()) {
        *xv = so_act(a);
    }
    x[D::H..].copy_from_slice(pa.as_ref());
    xin
}

/// The stacked read-out's activations, kept for the backward pass.
struct Stack<D: Dims> {
    m: f32,
    xin: D::Skip<f32>,
    l1: D::L1Out<f32>,
    a1: D::A1<f32>,
    l2: D::L2Out<f32>,
    v2: D::L2Out<f32>,
    unit: f32,
}

fn replicate_stage0(t: &mut [f32], per_stage: usize) {
    for st in 1..SO_STAGES {
        let (head, tail) = t.split_at_mut(st * per_stage);
        tail[..per_stage].copy_from_slice(&head[..per_stage]);
    }
}

#[inline]
fn so_act(a: f32) -> f32 {
    a.clamp(0.0, 1.0)
}

#[inline]
fn so_act_grad(a: f32) -> f32 {
    if a > 0.0 && a < 1.0 {
        1.0
    } else {
        0.0
    }
}

#[inline]
fn fold_pairs_f32<D: Dims>(raw: &D::Acc<f32>) -> D::Half<f32> {
    let (raw, h) = (raw.as_ref(), D::H);
    let mut out = D::Half::<f32>::splat(0.0);
    for (i, o) in out.as_mut().iter_mut().enumerate() {
        let a = raw[i].clamp(0.0, 1.0);
        let b = raw[i + h].clamp(0.0, 1.0);
        *o = a * b * ACT_SCALE;
    }
    out
}

#[inline]
fn fold_pairs_back<D: Dims>(raw: &D::Acc<f32>, dfolded: &D::Half<f32>) -> D::Acc<f32> {
    let (raw, dfolded, h) = (raw.as_ref(), dfolded.as_ref(), D::H);
    let mut out = D::Acc::<f32>::splat(0.0);
    let d = out.as_mut();
    for i in 0..h {
        let a = raw[i];
        let b = raw[i + h];
        if a > 0.0 && a < 1.0 {
            d[i] = dfolded[i] * b.clamp(0.0, 1.0) * ACT_SCALE;
        }
        if b > 0.0 && b < 1.0 {
            d[i + h] = dfolded[i] * a.clamp(0.0, 1.0) * ACT_SCALE;
        }
    }
    out
}

#[derive(Clone, Copy)]
struct RowCells {
    scratch: *mut f32,
    stamp: *mut u32,
    m: *mut f32,
    v: *mut f32,
    w: *mut f32,
    last: *mut u32,
}
unsafe impl Send for RowCells {}
unsafe impl Sync for RowCells {}

type Grad<D> = fn(&GradSinkOf<D>) -> &[f32];
type RowBlock<A> = Vec<(u32, A)>;

fn dense_grads<D: Dims>() -> [Grad<D>; 8] {
    [
        |s| s.ft_bias.as_slice(),
        |s| s.pa_bias.as_slice(),
        |s| s.so_l1_w.as_slice(),
        |s| s.so_l1_b.as_slice(),
        |s| s.so_l2_w.as_slice(),
        |s| s.so_l2_b.as_slice(),
        |s| s.so_out_w.as_slice(),
        |s| s.so_out_b.as_slice(),
    ]
}

/// (gradient, clip to int8 range, weight decay)
fn so_grads<D: Dims>() -> [(Grad<D>, bool, bool); 6] {
    [
        (|s| s.so_l1_w.as_slice(), true, true),
        (|s| s.so_l1_b.as_slice(), false, false),
        (|s| s.so_l2_w.as_slice(), true, true),
        (|s| s.so_l2_b.as_slice(), false, false),
        (|s| s.so_out_w.as_slice(), false, true),
        (|s| s.so_out_b.as_slice(), false, false),
    ]
}

#[derive(Clone, Copy)]
struct Adw {
    b1: f32,
    b2: f32,
    eps: f32,
    bc1: f32,
    bc2s: f32,
    lr: f32,
    wd: f32,
    scale: f32,
}

impl Adw {
    fn new(adam: &AdamState, lr: f32, wd: f32, scale: f32) -> Adw {
        Adw {
            b1: adam.beta1,
            b2: adam.beta2,
            eps: adam.eps,
            bc1: 1.0 - adam.beta1.powi(adam.t as i32),
            bc2s: (1.0 - adam.beta2.powi(adam.t as i32)).sqrt(),
            lr,
            wd,
            scale,
        }
    }

    fn grad<D: Dims>(&self, sinks: &[GradSinkOf<D>], get: Grad<D>, i: usize) -> f32 {
        sinks.iter().map(|s| get(s)[i]).sum::<f32>() * self.scale
    }

    fn step(&self, m: &mut f32, v: &mut f32, g: f32, w: &mut f32, decay: f32) {
        *m = self.b1 * *m + (1.0 - self.b1) * g;
        *v = self.b2 * *v + (1.0 - self.b2) * g * g;
        *w = *w * (1.0 - decay * self.lr)
            - (self.lr / self.bc1) * *m / ((*v).sqrt() / self.bc2s + self.eps);
    }

    fn dense<D: Dims>(
        &self,
        w: &mut [f32],
        m: &mut [f32],
        v: &mut [f32],
        sinks: &[GradSinkOf<D>],
        get: Grad<D>,
        decay: f32,
    ) {
        for i in 0..w.len() {
            let g = self.grad(sinks, get, i);
            self.step(&mut m[i], &mut v[i], g, &mut w[i], decay);
        }
    }
}

/// Returns the squared norm of the summed gradient.
fn reduce_rows<N: Dims, A: Scratch<f32>>(
    cells: RowCells,
    cur: u32,
    touched: &mut [Vec<u32>],
    sinks: &[GradSinkOf<N>],
    rows: fn(&GradSinkOf<N>) -> &[RowBlock<A>],
    scale: f32,
) -> f64 {
    let d = A::splat(0.0).as_ref().len();
    let mut sq = 0.0f64;
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for (p, tv) in touched.iter_mut().enumerate() {
            handles.push(scope.spawn(move || {
                #[allow(clippy::redundant_locals)]
                let cells = cells;
                tv.clear();
                let mut acc = 0.0f64;
                unsafe {
                    for s in sinks.iter() {
                        for (row, vals) in rows(s)[p].iter() {
                            let (row, vals) = (*row, vals.as_ref());
                            let r = row as usize;
                            let base = r * d;
                            if *cells.stamp.add(r) != cur {
                                *cells.stamp.add(r) = cur;
                                tv.push(row);
                                std::ptr::copy_nonoverlapping(
                                    vals.as_ptr(),
                                    cells.scratch.add(base),
                                    d,
                                );
                            } else {
                                for (h, &g) in vals.iter().enumerate() {
                                    *cells.scratch.add(base + h) += g;
                                }
                            }
                        }
                    }
                    for &row in tv.iter() {
                        let base = row as usize * d;
                        for h in 0..d {
                            let g = *cells.scratch.add(base + h) * scale;
                            acc += (g as f64) * (g as f64);
                        }
                    }
                }
                acc
            }));
        }
        for h in handles {
            sq += h.join().unwrap();
        }
    });
    sq
}

fn apply_rows(cells: RowCells, d: usize, touched: &[Vec<u32>], adw: &Adw, t_now: u32) {
    std::thread::scope(|scope| {
        for tv in touched.iter() {
            scope.spawn(move || {
                #[allow(clippy::redundant_locals)]
                let cells = cells;
                unsafe {
                    for &row in tv.iter() {
                        let base = row as usize * d;
                        let lp = cells.last.add(row as usize);
                        catch_up(
                            cells.m.add(base),
                            cells.v.add(base),
                            cells.w.add(base),
                            d,
                            *lp,
                            t_now,
                            adw,
                        );
                        *lp = t_now;
                        for h in 0..d {
                            let g = *cells.scratch.add(base + h) * adw.scale;
                            adw.step(
                                &mut *cells.m.add(base + h),
                                &mut *cells.v.add(base + h),
                                g,
                                &mut *cells.w.add(base + h),
                                adw.wd,
                            );
                        }
                    }
                }
            });
        }
    });
}
/// Replays the steps a row sat out: its moments decay and keep moving the weight with no new gradient.
#[inline]
unsafe fn catch_up(
    m: *mut f32,
    v: *mut f32,
    w: *mut f32,
    n: usize,
    last: u32,
    now: u32,
    adw: &Adw,
) {
    let Adw {
        b1,
        b2,
        eps,
        lr,
        wd,
        ..
    } = *adw;
    let miss = now.saturating_sub(last).saturating_sub(1);
    if miss == 0 {
        return;
    }
    let mut k = 0u32;
    let mut alive = true;
    while k < miss && alive {
        k += 1;
        let st = (last + k) as i32;
        let bc1 = 1.0 - b1.powi(st);
        let bc2s = (1.0 - b2.powi(st)).sqrt();
        alive = false;
        for i in 0..n {
            unsafe {
                let mi = m.add(i);
                let vi = v.add(i);
                *mi *= b1;
                *vi *= b2;
                let wi = w.add(i);
                *wi = *wi * (1.0 - wd * lr) - (lr / bc1) * *mi / ((*vi).sqrt() / bc2s + eps);
                if mi.read().abs() > 1e-12 {
                    alive = true;
                }
            }
        }
    }
    if k < miss && wd != 0.0 {
        let f = (1.0 - wd * lr).powi((miss - k) as i32);
        for i in 0..n {
            unsafe {
                *w.add(i) *= f;
            }
        }
    }
}

fn settle_rows(
    d: usize,
    m: &mut [f32],
    v: &mut [f32],
    w: &mut [f32],
    last: &mut [u32],
    t: u32,
    adw: &Adw,
) {
    for (r, l) in last.iter_mut().enumerate() {
        let base = r * d;
        unsafe {
            catch_up(
                m.as_mut_ptr().add(base),
                v.as_mut_ptr().add(base),
                w.as_mut_ptr().add(base),
                d,
                *l,
                t + 1,
                adw,
            );
        }
        *l = t;
    }
}

/// One worker's gradients; sparse rows are split into `parts` by row so each part reduces on its own thread.
pub struct GradSinkOf<D: Dims> {
    so_l1_w: Vec<f32>,
    so_l1_b: Vec<f32>,
    so_l2_w: Vec<f32>,
    so_l2_b: Vec<f32>,
    so_out_w: Vec<f32>,
    so_out_b: Vec<f32>,
    ft_bias: Vec<f32>,
    pa_bias: Vec<f32>,
    ft_rows: Vec<RowBlock<D::Acc<f32>>>,
    pa_rows: Vec<RowBlock<D::Pa<f32>>>,
}

pub type GradSink = GradSinkOf<MainDims>;

impl<D: Dims> GradSinkOf<D> {
    pub fn new(parts: usize) -> Self {
        let parts = parts.max(1);
        GradSinkOf {
            so_l1_w: vec![0.0; D::SO_SIZES.0],
            so_l1_b: vec![0.0; D::SO_SIZES.1],
            so_l2_w: vec![0.0; D::SO_SIZES.2],
            so_l2_b: vec![0.0; D::SO_SIZES.3],
            so_out_w: vec![0.0; D::SO_SIZES.4],
            so_out_b: vec![0.0; D::SO_SIZES.5],
            ft_bias: vec![0.0; D::ACC],
            pa_bias: vec![0.0; D::PA * D::PA_BUCKETS],
            ft_rows: (0..parts).map(|_| Vec::new()).collect(),
            pa_rows: (0..parts).map(|_| Vec::new()).collect(),
        }
    }

    #[inline]
    fn push_ft(&mut self, row: u32, vals: &D::Acc<f32>) {
        let p = row as usize % self.ft_rows.len();
        self.ft_rows[p].push((row, *vals));
    }

    #[inline]
    fn push_pa(&mut self, row: u32, vals: &D::Pa<f32>) {
        let p = row as usize % self.pa_rows.len();
        self.pa_rows[p].push((row, *vals));
    }

    /// Leaves only the per-stage head and the phase-adaptive layer, so the shared layers stay put.
    pub fn keep_stage_heads_only(&mut self) {
        self.ft_bias.fill(0.0);
        for b in self.ft_rows.iter_mut() {
            b.clear();
        }
    }

    pub fn clear(&mut self) {
        self.so_l1_w.fill(0.0);
        self.so_l1_b.fill(0.0);
        self.so_l2_w.fill(0.0);
        self.so_l2_b.fill(0.0);
        self.so_out_w.fill(0.0);
        self.so_out_b.fill(0.0);
        self.ft_bias.fill(0.0);
        self.pa_bias.fill(0.0);
        for b in self.ft_rows.iter_mut() {
            b.clear();
        }
        for b in self.pa_rows.iter_mut() {
            b.clear();
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MpcSigma {
    pub a: f32,
    pub b: f32,
    pub c: f32,
    pub qa: f32,
    pub qb: f32,
    pub qc: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MpcAlpha {
    pub depths: Vec<u32>,
    pub empties: Vec<u32>,
    /// `[depth][empties][own bucket][opp bucket]`, row-major.
    pub cells: Vec<f32>,
}

impl MpcAlpha {
    pub const BUCKETS: usize = 4;
    const MAGIC: &'static [u8; 8] = b"MPCALPHA";

    pub fn bucket(mobility: u32) -> usize {
        match mobility {
            0..=5 => 0,
            6..=8 => 1,
            9..=11 => 2,
            _ => 3,
        }
    }

    fn cell(&self, d: usize, e: usize, own: usize, opp: usize) -> f32 {
        let b = Self::BUCKETS;
        self.cells[((d * self.empties.len() + e) * b + own) * b + opp]
    }

    fn along(points: &[u32], x: u32) -> (usize, usize, f32) {
        if x <= points[0] {
            return (0, 0, 0.0);
        }
        for i in 1..points.len() {
            if x <= points[i] {
                let f = (x - points[i - 1]) as f32 / (points[i] - points[i - 1]) as f32;
                return (i - 1, i, f);
            }
        }
        let last = points.len() - 1;
        (last, last, 0.0)
    }

    pub fn value(&self, depth: u32, empties: u32, own_mobility: u32, opp_mobility: u32) -> f32 {
        let (own, opp) = (Self::bucket(own_mobility), Self::bucket(opp_mobility));
        let (d0, d1, fd) = Self::along(&self.depths, depth);
        let (e0, e1, fe) = Self::along(&self.empties, empties);
        let at = |d| self.cell(d, e0, own, opp) * (1.0 - fe) + self.cell(d, e1, own, opp) * fe;
        at(d0) * (1.0 - fd) + at(d1) * fd
    }

    fn write_to(&self, w: &mut impl std::io::Write) -> std::io::Result<()> {
        w.write_all(Self::MAGIC)?;
        w.write_all(&(self.depths.len() as u32).to_le_bytes())?;
        w.write_all(&(self.empties.len() as u32).to_le_bytes())?;
        for &v in self.depths.iter().chain(&self.empties) {
            w.write_all(&v.to_le_bytes())?;
        }
        for &v in &self.cells {
            w.write_all(&v.to_le_bytes())?;
        }
        Ok(())
    }

    fn read_body(r: &mut impl std::io::Read) -> std::io::Result<Option<MpcAlpha>> {
        let mut u = [0u8; 4];
        let mut next = |r: &mut dyn std::io::Read| -> std::io::Result<[u8; 4]> {
            r.read_exact(&mut u)?;
            Ok(u)
        };
        let nd = u32::from_le_bytes(next(r)?) as usize;
        let ne = u32::from_le_bytes(next(r)?) as usize;
        let mut depths = Vec::with_capacity(nd);
        for _ in 0..nd {
            depths.push(u32::from_le_bytes(next(r)?));
        }
        let mut empties = Vec::with_capacity(ne);
        for _ in 0..ne {
            empties.push(u32::from_le_bytes(next(r)?));
        }
        let n = nd * ne * Self::BUCKETS * Self::BUCKETS;
        let mut cells = Vec::with_capacity(n);
        for _ in 0..n {
            cells.push(f32::from_le_bytes(next(r)?));
        }
        if nd == 0 || ne == 0 {
            return Ok(None);
        }
        Ok(Some(MpcAlpha {
            depths,
            empties,
            cells,
        }))
    }
}

/// The game search's ProbCut, measured: mean and sigma of a deep search's value minus its probe's,
/// per empties count and search depth.
#[derive(Debug, Clone, PartialEq)]
pub struct MpcTable {
    /// Ascending.
    pub empties: Vec<u32>,
    /// Ascending.
    pub depths: Vec<u32>,
    /// `[empties][depth]`, row-major: (mean, sigma).
    pub cells: Vec<[f32; 2]>,
}

impl MpcTable {
    const MAGIC: &'static [u8; 8] = b"MPCTABLE";

    fn nearest(points: &[u32], x: u32) -> usize {
        let i = points.partition_point(|&p| p < x);
        if i == points.len() || (i > 0 && x - points[i - 1] <= points[i] - x) {
            i - 1
        } else {
            i
        }
    }

    /// (mean, sigma) at the nearest measured empties count and depth, the fewer on a tie.
    pub fn value(&self, empties: u32, depth: u32) -> (f32, f32) {
        let e = Self::nearest(&self.empties, empties);
        let d = Self::nearest(&self.depths, depth);
        let [mu, sigma] = self.cells[e * self.depths.len() + d];
        (mu, sigma)
    }

    fn write_to(&self, w: &mut impl std::io::Write) -> std::io::Result<()> {
        w.write_all(Self::MAGIC)?;
        w.write_all(&(self.empties.len() as u32).to_le_bytes())?;
        w.write_all(&(self.depths.len() as u32).to_le_bytes())?;
        for &v in self.empties.iter().chain(&self.depths) {
            w.write_all(&v.to_le_bytes())?;
        }
        for v in self.cells.iter().flatten() {
            w.write_all(&v.to_le_bytes())?;
        }
        Ok(())
    }

    fn read_body(r: &mut impl std::io::Read) -> std::io::Result<Option<MpcTable>> {
        let bad = |what| std::io::Error::new(std::io::ErrorKind::InvalidData, what);
        let mut u = [0u8; 4];
        let mut next = |r: &mut dyn std::io::Read| -> std::io::Result<[u8; 4]> {
            r.read_exact(&mut u)?;
            Ok(u)
        };
        let ne = u32::from_le_bytes(next(r)?) as usize;
        let nd = u32::from_le_bytes(next(r)?) as usize;
        if ne > 64 || nd > 64 {
            return Err(bad("ProbCut table larger than the board"));
        }
        let mut points = Vec::with_capacity(ne + nd);
        for _ in 0..ne + nd {
            points.push(u32::from_le_bytes(next(r)?));
        }
        let depths = points.split_off(ne);
        let empties = points;
        let mut cells = Vec::with_capacity(ne * nd);
        for _ in 0..ne * nd {
            let mu = f32::from_le_bytes(next(r)?);
            let sigma = f32::from_le_bytes(next(r)?);
            cells.push([mu, sigma]);
        }
        let ascending = |v: &[u32]| v.windows(2).all(|w| w[0] < w[1]);
        if !ascending(&empties) || !ascending(&depths) {
            return Err(bad("ProbCut table axes out of order"));
        }
        if !cells
            .iter()
            .all(|&[mu, s]| mu.is_finite() && s.is_finite() && s > 0.0)
        {
            return Err(bad("ProbCut table holds an unusable cell"));
        }
        Ok((ne > 0 && nd > 0).then_some(MpcTable {
            empties,
            depths,
            cells,
        }))
    }
}

/// The optional sections after the weights, in any order, up to the end of the file.
fn read_sections(
    r: &mut impl std::io::Read,
) -> std::io::Result<(Option<MpcAlpha>, Option<MpcTable>)> {
    let (mut alpha, mut model) = (None, None);
    loop {
        let mut magic = [0u8; 8];
        match r.read_exact(&mut magic) {
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok((alpha, model)),
            Err(e) => return Err(e),
            Ok(()) => {}
        }
        if &magic == MpcAlpha::MAGIC {
            alpha = MpcAlpha::read_body(r)?;
        } else if &magic == MpcTable::MAGIC {
            model = MpcTable::read_body(r)?;
        } else {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "unknown section after the weights",
            ));
        }
    }
}

impl MpcSigma {
    pub const LEN: usize = 6;

    pub fn from_array(v: [f32; MpcSigma::LEN]) -> MpcSigma {
        MpcSigma {
            a: v[0],
            b: v[1],
            c: v[2],
            qa: v[3],
            qb: v[4],
            qc: v[5],
        }
    }

    pub fn to_array(self) -> [f32; MpcSigma::LEN] {
        [self.a, self.b, self.c, self.qa, self.qb, self.qc]
    }

    #[inline]
    pub fn value(&self, empties: u32, depth: u32, pc_depth: u32) -> f32 {
        let s = self.a * empties as f32 + self.b * depth as f32 + self.c * pc_depth as f32;
        (self.qa * s * s + self.qb * s + self.qc).max(1.0)
    }
}

pub struct NnueOf<D: Dims> {
    indexer: PatternIndexer,
    n_masks: usize,
    mask_off: [u32; MAX_MASKS],
    n_features: usize,

    ft: Vec<f32>,
    ft_bias: Vec<f32>,
    pa: Vec<f32>,
    pa_bias: Vec<f32>,
    so_l1_w: Vec<f32>,
    so_l1_b: Vec<f32>,
    so_l2_w: Vec<f32>,
    so_l2_b: Vec<f32>,
    so_out_w: Vec<f32>,
    so_out_b: Vec<f32>,

    sq: stack_q::StackQ<D>,

    mpc_sigma: Option<MpcSigma>,
    mpc_alpha: Option<MpcAlpha>,
    mpc_table: Option<MpcTable>,
}

/// 2 MB, inside L2: the game search at 1 thread, 2^14..2^18 slots, 2.17 / 2.11 / 2.11 / 2.13 / 2.16 s.
pub(crate) const EVAL_CACHE_BITS: u32 = 16;

/// One cached evaluation, without locks: the key is stored mixed with the value, so a torn read fails the check.
#[derive(Default)]
#[repr(align(32))]
pub(crate) struct EvalSlot {
    kb: AtomicU64,
    kw: AtomicU64,
    val: AtomicU64,
}

impl EvalSlot {
    #[inline]
    fn get(&self, black: u64, white: u64, tag: u64) -> Option<f32> {
        let v = self.val.load(Relaxed);
        let (b, w) = (self.kb.load(Relaxed), self.kw.load(Relaxed));
        (v >> 32 == tag && b ^ v == black && w ^ v.rotate_left(29) == white)
            .then(|| f32::from_bits(v as u32))
    }

    #[inline]
    fn put(&self, black: u64, white: u64, tag: u64, v: f32) {
        let v = (tag << 32) | v.to_bits() as u64;
        self.kb.store(black ^ v, Relaxed);
        self.kw.store(white ^ v.rotate_left(29), Relaxed);
        self.val.store(v, Relaxed);
    }
}

impl<D: Dims> NnueOf<D> {
    pub fn new(patterns: &'static [Pattern]) -> Self {
        Self::with_tables(patterns, true)
    }

    /// The network in `path`, holding the f32 tables only if the file does.
    pub fn open(patterns: &'static [Pattern], path: &std::path::Path) -> std::io::Result<Self> {
        let mut nn = Self::with_tables(patterns, false);
        nn.load(path)?;
        Ok(nn)
    }

    /// Without `tables` the two feature tables stay empty, for a network that only ever holds integer ones.
    fn with_tables(patterns: &'static [Pattern], tables: bool) -> Self {
        let indexer = PatternIndexer::new(patterns);
        let n_masks = indexer.n_masks();
        let n_features = patterns.iter().map(|p| p.table_size()).sum();
        let mut mask_off = [0; MAX_MASKS];
        mask_off[..n_masks].copy_from_slice(&indexer.mask_offsets());
        let len = |n: usize| if tables { n } else { 0 };

        NnueOf {
            indexer,
            n_masks,
            mask_off,
            n_features,
            ft: vec![0.0; len(n_features * D::ACC)],
            ft_bias: vec![0.0; D::ACC],
            pa: vec![0.0; len(n_features * D::PA_BUCKETS * D::PA)],
            pa_bias: vec![0.0; D::PA * D::PA_BUCKETS],
            so_l1_w: vec![0.0; D::SO_SIZES.0],
            so_l1_b: vec![0.0; D::SO_SIZES.1],
            so_l2_w: vec![0.0; D::SO_SIZES.2],
            so_l2_b: vec![0.0; D::SO_SIZES.3],
            so_out_w: vec![0.0; D::SO_SIZES.4],
            so_out_b: vec![0.0; D::SO_SIZES.5],
            sq: stack_q::StackQ::default(),
            mpc_sigma: None,
            mpc_alpha: None,
            mpc_table: None,
        }
    }

    pub fn mpc_sigma(&self) -> Option<MpcSigma> {
        self.mpc_sigma
    }

    pub fn mpc_alpha(&self) -> Option<&MpcAlpha> {
        self.mpc_alpha.as_ref()
    }

    pub fn set_mpc_alpha(&mut self, alpha: Option<MpcAlpha>) {
        self.mpc_alpha = alpha;
    }

    pub fn set_mpc_sigma(&mut self, sigma: Option<MpcSigma>) {
        self.mpc_sigma = sigma;
    }

    pub fn mpc_table(&self) -> Option<&MpcTable> {
        self.mpc_table.as_ref()
    }

    pub fn set_mpc_table(&mut self, table: Option<MpcTable>) {
        self.mpc_table = table;
    }

    pub fn quantize(&mut self) {
        // A web model has no f32 tables to build from: its integer tables were built when it was read.
        if self.ft.is_empty() {
            return;
        }
        self.sq = stack_q::StackQ::build(self);
    }

    pub fn n_features(&self) -> usize {
        self.n_features
    }
}

impl<D: Dims> NnueOf<D> {
    pub fn init_weights(&mut self) {
        let mut s: u64 = 0x1234_5678_9abc_def0;
        let mut next =
            || ((crate::trainer::xorshift64star(&mut s) >> 40) as i64 as f32) / (1i64 << 23) as f32;
        // the removed read-out drew first; skipping its draws keeps a fresh network bit-identical
        for _ in 0..STAGE_COUNT * D::H {
            next();
        }
        self.ft_bias.fill(0.0);
        let bound = (6.0 / D::ACC as f32).sqrt() * 0.25 / D::FT_INIT_DIV;
        for w in &mut self.ft {
            *w = next() * bound;
        }
        let bound = (6.0 / (D::PA * D::PA_BUCKETS) as f32).sqrt() * 0.25;
        let rows = self.n_features;
        for r in 0..rows {
            for j in 0..D::PA {
                self.pa[r * D::PA + j] = next() * bound;
            }
        }
        let (first, rest) = self.pa.split_at_mut(rows * D::PA);
        for bucket in rest.chunks_mut(rows * D::PA) {
            bucket.copy_from_slice(first);
        }
        self.pa_bias.fill(0.0);
        let b1 = 1.0 / (D::L1_IN as f32).sqrt();
        for w in &mut self.so_l1_w[..D::L1 * D::L1_IN] {
            *w = next() * b1;
        }
        for w in &mut self.so_l1_b[..D::L1] {
            *w = next() * b1;
        }
        let b2 = 1.0 / ((D::L1 * 2) as f32).sqrt();
        for w in &mut self.so_l2_w[..D::L2 * (D::L1 * 2)] {
            *w = next() * b2;
        }
        for w in &mut self.so_l2_b[..D::L2] {
            *w = next() * b2;
        }
        let bo = 1.0 / (D::OUT_IN as f32).sqrt() / D::OUT_INIT_DIV;
        for w in &mut self.so_out_w[..D::OUT_IN] {
            *w = next() * bo;
        }
        self.so_out_b[0] = 0.0;
        replicate_stage0(&mut self.so_l1_w, D::L1 * D::L1_IN);
        replicate_stage0(&mut self.so_l1_b, D::L1);
        replicate_stage0(&mut self.so_l2_w, D::L2 * (D::L1 * 2));
        replicate_stage0(&mut self.so_l2_b, D::L2);
        replicate_stage0(&mut self.so_out_w, D::OUT_IN);
        replicate_stage0(&mut self.so_out_b, 1);
    }
}

impl<D: Dims> NnueOf<D> {
    #[inline]
    fn features_black(&self, indices: &PatternIndices) -> [u32; MAX_MASKS] {
        let mut f = [0u32; MAX_MASKS];
        let raw = indices.raw();
        for m in 0..self.n_masks {
            f[m] = self.mask_off[m] + raw[m] as u32;
        }
        f
    }

    #[inline]
    fn features_player(&self, indices: &PatternIndices, player: Color) -> [u32; MAX_MASKS] {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        return PatternIndexer::player_rows(indices, player, &self.mask_off);
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
        if player == Color::Black {
            self.features_black(indices)
        } else {
            self.indexer.swapped_rows(indices, &self.mask_off)
        }
    }

    #[inline]
    fn cache_slot(&self, board: &Board) -> (&EvalSlot, u64) {
        let tag = board.player() as u64 + 1;
        let h = (board.black.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ board.white.wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
            ^ tag)
            >> (64 - EVAL_CACHE_BITS);
        (&self.sq.cache[h as usize], tag)
    }

    /// Starts loading `board`'s cached-evaluation slot, which is otherwise a cache miss on every evaluation.
    #[inline]
    pub fn prefetch_eval(&self, board: &Board) {
        crate::prefetch::l1(self.cache_slot(board).0);
    }
}

impl Nnue {
    /// Two siblings' values, the same as two `eval_from_indices` calls.
    pub fn eval_pair_from_indices(
        &self,
        a: (&PatternIndices, &Board),
        b: (&PatternIndices, &Board),
    ) -> (f32, f32) {
        let (sa, ta) = self.cache_slot(a.1);
        let (sb, tb) = self.cache_slot(b.1);
        let ha = sa.get(a.1.black, a.1.white, ta);
        let hb = sb.get(b.1.black, b.1.white, tb);
        let stage = crate::nnue::stage(a.1);
        if ha.is_some()
            || hb.is_some()
            || a.1.player() != b.1.player()
            || stage != crate::nnue::stage(b.1)
        {
            return (
                ha.unwrap_or_else(|| self.eval_into(a.0, a.1, sa, ta)),
                hb.unwrap_or_else(|| self.eval_into(b.0, b.1, sb, tb)),
            );
        }
        let (va, vb) = self.sq.eval_pair(
            self,
            (a.0, b.0),
            a.1.player(),
            stage,
            (Self::mob_index(a.1), Self::mob_index(b.1)),
        );
        sa.put(a.1.black, a.1.white, ta, va);
        sb.put(b.1.black, b.1.white, tb, vb);
        (va, vb)
    }
}

impl<D: Dims> NnueOf<D> {
    pub fn indexer(&self) -> &PatternIndexer {
        &self.indexer
    }

    /// The search's evaluation: the integer network, which needs [`Nnue::quantize`] first.
    /// `indices` must be `board`'s: the value is cached under the board alone.
    #[inline]
    pub fn eval_from_indices(&self, indices: &PatternIndices, board: &Board) -> f32 {
        // The order network computes faster than eight threads share a cache line: 2-3% faster solves without it.
        if !D::CACHED {
            let stage = crate::nnue::stage(board);
            return self
                .sq
                .eval(self, indices, board.player(), stage, Self::mob_index(board));
        }
        let (slot, tag) = self.cache_slot(board);
        if let Some(v) = slot.get(board.black, board.white, tag) {
            return v;
        }
        self.eval_into(indices, board, slot, tag)
    }

    /// Evaluates `board`, whose slot missed, and fills the slot.
    #[inline(always)]
    fn eval_into(&self, indices: &PatternIndices, board: &Board, slot: &EvalSlot, tag: u64) -> f32 {
        let stage = crate::nnue::stage(board);
        let v = self
            .sq
            .eval(self, indices, board.player(), stage, Self::mob_index(board));
        slot.put(board.black, board.white, tag, v);
        v
    }
}

impl<D: Dims> NnueOf<D> {
    pub fn eval(&self, board: &Board) -> f32 {
        let ix = self.indexer.init(board.black, board.white);
        self.eval_indices(board, &ix)
    }

    /// The f32 network the trainer descends on.
    pub fn eval_indices(&self, board: &Board, indices: &PatternIndices) -> f32 {
        let stage = crate::nnue::stage(board);
        let feats = self.features_player(indices, board.player());
        self.forward(&feats, Self::mob_index(board), stage)
    }

    fn pa_forward(&self, feats: &[u32; MAX_MASKS], stage: usize) -> (D::Pa<f32>, D::Pa<f32>) {
        let pd = D::PA;
        let mut zv = D::Pa::<f32>::splat(0.0);
        let z = zv.as_mut();
        let bucket = D::pa_bucket(stage);
        z.copy_from_slice(&self.pa_bias[bucket * pd..bucket * pd + pd]);
        let base_row = bucket * self.n_features;
        for &f in feats.iter().take(self.n_masks) {
            let off = (base_row + f as usize) * pd;
            let row = &self.pa[off..off + pd];
            for (j, zz) in z.iter_mut().enumerate() {
                *zz += row[j];
            }
        }
        let mut a = D::Pa::<f32>::splat(0.0);
        for (j, av) in a.as_mut().iter_mut().enumerate() {
            let c = zv.as_ref()[j].clamp(0.0, 1.0);
            *av = c * c * ACT_SCALE;
        }
        (a, zv)
    }

    fn stack_forward(
        &self,
        acc: &D::Half<f32>,
        pa: &D::Pa<f32>,
        mob: usize,
        st: usize,
    ) -> Stack<D> {
        let (l1n, l1in, l2n, skip, outin) = (D::L1, D::L1_IN, D::L2, D::SKIP, D::OUT_IN);
        let m = mob_unit(mob);
        let xin = stack_inputs::<D>(acc, pa);
        let mut l1 = D::L1Out::<f32>::splat(0.0);
        for (i, v) in l1.as_mut().iter_mut().enumerate() {
            let row = &self.so_l1_w[(st * l1n + i) * l1in..];
            let mut x = self.so_l1_b[st * l1n + i];
            for (k, &xv) in xin.as_ref().iter().enumerate() {
                x += row[k] * xv;
            }
            *v = x + row[skip] * m;
        }
        let mut a1 = D::A1::<f32>::splat(0.0);
        {
            let (a1, l1) = (a1.as_mut(), l1.as_ref());
            for i in 0..l1n {
                a1[i] = (l1[i] * l1[i] * ACT_SCALE).clamp(0.0, 1.0);
                a1[l1n + i] = l1[i].clamp(0.0, 1.0);
            }
        }
        let mut l2 = D::L2Out::<f32>::splat(0.0);
        let mut v2 = D::L2Out::<f32>::splat(0.0);
        for j in 0..l2n {
            let row = &self.so_l2_w[(st * l2n + j) * (l1n * 2)..];
            let mut x = self.so_l2_b[st * l2n + j];
            for (i, a) in a1.as_ref().iter().enumerate() {
                x += row[i] * a;
            }
            l2.as_mut()[j] = x;
            let c = x.clamp(0.0, 1.0);
            v2.as_mut()[j] = c * c * ACT_SCALE;
        }
        let ow = &self.so_out_w[st * outin..];
        let mut unit = self.so_out_b[st];
        for (j, v) in v2.as_ref().iter().enumerate() {
            unit += ow[j] * v;
        }
        for (k, &xv) in xin.as_ref().iter().enumerate() {
            unit += ow[l2n + k] * xv;
        }
        Stack {
            m,
            xin,
            l1,
            a1,
            l2,
            v2,
            unit,
        }
    }
}

impl<D: Dims> NnueOf<D> {
    #[inline]
    pub fn mob_index(board: &Board) -> usize {
        board.movable_count() as usize
    }
}

impl<D: Dims> NnueOf<D> {
    fn ft_raw(&self, feats: &[u32; MAX_MASKS]) -> D::Acc<f32> {
        let acc = D::ACC;
        let mut raw = D::Acc::<f32>::splat(0.0);
        for &f in feats.iter().take(self.n_masks) {
            let row = &self.ft[f as usize * acc..][..acc];
            for (r, &v) in raw.as_mut().iter_mut().zip(row) {
                *r += v;
            }
        }
        for (r, &b) in raw.as_mut().iter_mut().zip(&self.ft_bias) {
            *r += b;
        }
        raw
    }

    fn forward(&self, feats: &[u32; MAX_MASKS], mob: usize, stage: usize) -> f32 {
        let acc = fold_pairs_f32::<D>(&self.ft_raw(feats));
        let (pa, _) = self.pa_forward(feats, stage);
        self.stack_forward(&acc, &pa, mob, so_stage(stage)).unit * SO_SCORE
    }
}

impl<D: Dims> NnueOf<D> {
    pub fn indices(&self, black: u64, white: u64) -> PatternIndices {
        self.indexer.init(black, white)
    }
}

impl<D: Dims> NnueOf<D> {
    pub fn grad_black_into(
        &self,
        indices: &PatternIndices,
        stage: usize,
        mob: usize,
        target: f32,
        sink: &mut GradSinkOf<D>,
    ) -> f32 {
        let feats = self.features_black(indices);
        let raw = self.ft_raw(&feats);
        let acc = fold_pairs_f32::<D>(&raw);
        let (pa, pa_z) = self.pa_forward(&feats, stage);
        let fwd = self.stack_forward(&acc, &pa, mob, so_stage(stage));
        let (sq, draw, dpa) = self.grad_stacked(&fwd, &raw, &pa_z, target, stage, sink);
        for &f in feats.iter().take(self.n_masks) {
            sink.push_ft(f, &draw);
        }
        let base_row = (D::pa_bucket(stage) * self.n_features) as u32;
        for &f in feats.iter().take(self.n_masks) {
            sink.push_pa(base_row + f, &dpa);
        }
        sq
    }

    fn grad_stacked(
        &self,
        fwd: &Stack<D>,
        raw: &D::Acc<f32>,
        pa_z: &D::Pa<f32>,
        target: f32,
        stage: usize,
        sink: &mut GradSinkOf<D>,
    ) -> (f32, D::Acc<f32>, D::Pa<f32>) {
        let (h_n, pd, l1n, l1in, l2n, skip, outin) =
            (D::H, D::PA, D::L1, D::L1_IN, D::L2, D::SKIP, D::OUT_IN);
        let st = so_stage(stage);
        let Stack {
            m,
            xin,
            l1,
            a1,
            l2,
            v2,
            unit,
        } = fwd;
        let (xin, l1, a1, l2, v2) = (
            xin.as_ref(),
            l1.as_ref(),
            a1.as_ref(),
            l2.as_ref(),
            v2.as_ref(),
        );
        let ow = &self.so_out_w[st * outin..];
        let err_discs = unit * SO_SCORE - target;
        let err = 2.0 * err_discs / SO_SCORE;

        sink.so_out_b[st] += err;
        let mut dxin_v = D::Skip::<f32>::splat(0.0);
        let dxin = dxin_v.as_mut();
        let so_off = st * outin;
        let mut dv2_v = D::L2Out::<f32>::splat(0.0);
        let dv2 = dv2_v.as_mut();
        for j in 0..l2n {
            sink.so_out_w[so_off + j] += err * v2[j];
            dv2[j] = err * ow[j];
        }
        for (k, &xv) in xin.iter().enumerate() {
            sink.so_out_w[so_off + l2n + k] += err * xv;
            dxin[k] += err * ow[l2n + k];
        }
        let mut da1_v = D::A1::<f32>::splat(0.0);
        let da1 = da1_v.as_mut();
        for j in 0..l2n {
            let dl2 = if l2[j] > 0.0 && l2[j] < 1.0 {
                dv2[j] * 2.0 * l2[j] * ACT_SCALE
            } else {
                0.0
            };
            if dl2 == 0.0 {
                continue;
            }
            sink.so_l2_b[st * l2n + j] += dl2;
            let woff = (st * l2n + j) * (l1n * 2);
            let row = &self.so_l2_w[woff..woff + l1n * 2];
            for i in 0..l1n * 2 {
                sink.so_l2_w[woff + i] += dl2 * a1[i];
                da1[i] += dl2 * row[i];
            }
        }
        for i in 0..l1n {
            let sq = l1[i] * l1[i] * ACT_SCALE;
            let mut dl1 = 0.0;
            if sq > 0.0 && sq < 1.0 {
                dl1 += da1[i] * 2.0 * l1[i] * ACT_SCALE;
            }
            if l1[i] > 0.0 && l1[i] < 1.0 {
                dl1 += da1[l1n + i];
            }
            if dl1 == 0.0 {
                continue;
            }
            sink.so_l1_b[st * l1n + i] += dl1;
            let woff = (st * l1n + i) * l1in;
            let row = &self.so_l1_w[woff..woff + l1in];
            for (k, &xv) in xin.iter().enumerate() {
                sink.so_l1_w[woff + k] += dl1 * xv;
                dxin[k] += dl1 * row[k];
            }
            sink.so_l1_w[woff + skip] += dl1 * m;
        }

        let mut dacc = D::Half::<f32>::splat(0.0);
        for (h, d) in dacc.as_mut().iter_mut().enumerate() {
            *d = dxin[h] * so_act_grad(xin[h]);
        }
        let mut dpa = D::Pa::<f32>::splat(0.0);
        for (j, d) in dpa.as_mut().iter_mut().enumerate() {
            let z = pa_z.as_ref()[j];
            if z > 0.0 && z < 1.0 {
                *d = dxin[h_n + j] * 2.0 * z * ACT_SCALE;
            }
        }

        let draw = fold_pairs_back::<D>(raw, &dacc);
        for (g, &d) in sink.ft_bias.iter_mut().zip(draw.as_ref()) {
            *g += d;
        }
        let off = D::pa_bucket(stage) * pd;
        for (g, &d) in sink.pa_bias[off..off + pd].iter_mut().zip(dpa.as_ref()) {
            *g += d;
        }
        (err_discs * err_discs, draw, dpa)
    }

    pub fn apply_adamw_batch(
        &mut self,
        sinks: &mut [GradSinkOf<D>],
        adam: &mut AdamState,
        lr: f32,
        wd: f32,
        scale: f32,
    ) {
        adam.t = adam.t.saturating_add(1);
        let t_now = adam.t;
        let mut adw = Adw::new(adam, lr, wd, scale);

        let parts = sinks.first().map_or(1, |s| s.ft_rows.len());
        // Only this CPU step uses the scratch tables; a GPU run never pays for them.
        if adam.ft_scratch.len() != self.ft.len() {
            adam.ft_scratch = vec![0.0; self.ft.len()];
            adam.ft_stamp = vec![0; self.ft.len() / D::ACC];
            adam.pa_scratch = vec![0.0; self.pa.len()];
            adam.pa_stamp = vec![0; self.pa.len() / D::PA];
        }
        adam.stamp_cur = adam.stamp_cur.wrapping_add(1);
        if adam.stamp_cur == 0 {
            adam.ft_stamp.fill(0);
            adam.pa_stamp.fill(0);
            adam.stamp_cur = 1;
        }
        let cur = adam.stamp_cur;
        if adam.ft_touched.len() < parts {
            adam.ft_touched.resize_with(parts, Vec::new);
            adam.pa_touched.resize_with(parts, Vec::new);
        }
        let ft_cells = RowCells {
            scratch: adam.ft_scratch.as_mut_ptr(),
            stamp: adam.ft_stamp.as_mut_ptr(),
            m: adam.m_ft.as_mut_ptr(),
            v: adam.v_ft.as_mut_ptr(),
            w: self.ft.as_mut_ptr(),
            last: adam.ft_last.as_mut_ptr(),
        };
        let pa_cells = RowCells {
            scratch: adam.pa_scratch.as_mut_ptr(),
            stamp: adam.pa_stamp.as_mut_ptr(),
            m: adam.m_pa.as_mut_ptr(),
            v: adam.v_pa.as_mut_ptr(),
            w: self.pa.as_mut_ptr(),
            last: adam.pa_last.as_mut_ptr(),
        };

        let mut sq = reduce_rows(
            ft_cells,
            cur,
            &mut adam.ft_touched[..parts],
            sinks,
            |s| s.ft_rows.as_slice(),
            scale,
        ) + reduce_rows(
            pa_cells,
            cur,
            &mut adam.pa_touched[..parts],
            sinks,
            |s| s.pa_rows.as_slice(),
            scale,
        );
        for get in dense_grads::<D>() {
            for i in 0..sinks.first().map_or(0, |s| get(s).len()) {
                let g = adw.grad(sinks, get, i);
                sq += (g as f64) * (g as f64);
            }
        }
        let norm = sq.sqrt() as f32;
        let clip = if norm > GRAD_CLIP_NORM && norm.is_finite() {
            GRAD_CLIP_NORM / norm
        } else {
            1.0
        };
        adw.scale = scale * clip;
        let rows_adw = Adw {
            scale: scale * adam.clip,
            ..adw
        };
        adam.clip = clip;

        // int8 quantization caps the stacked read-out's `L1` and `L2` weights
        const SO_MAX_W: f32 = 127.0 / 64.0;
        let mut so: [&mut Vec<f32>; 6] = [
            &mut self.so_l1_w,
            &mut self.so_l1_b,
            &mut self.so_l2_w,
            &mut self.so_l2_b,
            &mut self.so_out_w,
            &mut self.so_out_b,
        ];
        for (t, w) in so.iter_mut().enumerate() {
            let (get, clip, decay) = so_grads::<D>()[t];
            adw.dense(
                w,
                &mut adam.m_so[t],
                &mut adam.v_so[t],
                sinks,
                get,
                if decay { wd } else { 0.0 },
            );
            if clip {
                for x in w.iter_mut() {
                    *x = x.clamp(-SO_MAX_W, SO_MAX_W);
                }
            }
        }

        adw.dense(
            &mut self.ft_bias,
            &mut adam.m_ft_bias,
            &mut adam.v_ft_bias,
            sinks,
            |s| s.ft_bias.as_slice(),
            0.0,
        );

        apply_rows(
            ft_cells,
            D::ACC,
            &adam.ft_touched[..parts],
            &rows_adw,
            t_now,
        );
        apply_rows(pa_cells, D::PA, &adam.pa_touched[..parts], &rows_adw, t_now);
        adw.dense(
            &mut self.pa_bias,
            &mut adam.m_pa_bias,
            &mut adam.v_pa_bias,
            sinks,
            |s| s.pa_bias.as_slice(),
            0.0,
        );
        for s in sinks.iter_mut() {
            for b in s.ft_rows.iter_mut() {
                b.clear();
            }
            for b in s.pa_rows.iter_mut() {
                b.clear();
            }
        }
        self.lookahead_sync(adam);
    }

    /// Brings every row up to the last step, so the weights read as if no row had been skipped.
    pub fn settle_adam(&mut self, adam: &mut AdamState, lr: f32, wd: f32) {
        let adw = Adw::new(adam, lr, wd, 1.0);
        let t = adam.t;
        settle_rows(
            D::ACC,
            &mut adam.m_ft,
            &mut adam.v_ft,
            &mut self.ft,
            &mut adam.ft_last,
            t,
            &adw,
        );
        settle_rows(
            D::PA,
            &mut adam.m_pa,
            &mut adam.v_pa,
            &mut self.pa,
            &mut adam.pa_last,
            t,
            &adw,
        );
    }

    fn trainable_tables(&mut self) -> Vec<&mut [f32]> {
        vec![
            &mut self.ft,
            &mut self.ft_bias,
            &mut self.pa,
            &mut self.pa_bias,
            &mut self.so_l1_w,
            &mut self.so_l1_b,
            &mut self.so_l2_w,
            &mut self.so_l2_b,
            &mut self.so_out_w,
            &mut self.so_out_b,
        ]
    }

    fn lookahead_sync(&mut self, adam: &mut AdamState) {
        if adam.la_k == 0 {
            return;
        }
        adam.la_step = adam.la_step.wrapping_add(1);
        if !adam.la_step.is_multiple_of(adam.la_k) {
            return;
        }
        let alpha = adam.la_alpha;
        let mut tables = self.trainable_tables();
        if adam.la_slow.len() != tables.len() {
            adam.la_slow = tables.iter().map(|t| t.to_vec()).collect();
            return;
        }
        for (t, slow) in tables.iter_mut().zip(adam.la_slow.iter_mut()) {
            for (w, sw) in t.iter_mut().zip(slow.iter_mut()) {
                *sw += alpha * (*w - *sw);
                *w = *sw;
            }
        }
    }
}

impl<D: Dims> NnueOf<D> {
    #[inline]
    pub fn ix_apply(&self, ix: &mut PatternIndices, pos: Position, flipped: u64, mover: Color) {
        self.indexer.apply(ix, pos, flipped, mover);
    }

    /// Weights in the two feature tables, which is what the optimizer's moments scale with.
    pub fn table_len(&self) -> usize {
        self.ft.len() + self.pa.len()
    }
}

impl<D: Dims> NnueOf<D> {
    /// Writes the f32 network, or the integer rows when it was read without its f32 tables.
    pub fn save(&self, path: &std::path::Path) -> std::io::Result<()> {
        if path.extension().is_some_and(|e| e == "zst") {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "this writes uncompressed; write the trained file and ship it again",
            ));
        }
        let tmp = path.with_extension("tmp");
        {
            let mut w = std::io::BufWriter::new(std::fs::File::create(&tmp)?);
            if self.ft.is_empty() {
                self.write_rows(&mut w)?;
            } else {
                self.write_to(&mut w)?;
            }
            std::io::Write::flush(&mut w)?;
        }
        std::fs::rename(&tmp, path)
    }

    pub fn write_to(&self, w: &mut impl std::io::Write) -> std::io::Result<()> {
        w.write_all(b"BBRVNN11")?;
        w.write_all(&(D::ACC as u32).to_le_bytes())?;
        w.write_all(&(self.n_features as u32).to_le_bytes())?;
        w.write_all(&(STAGE_COUNT as u32).to_le_bytes())?;
        w.write_all(&(self.pa.len() as u32).to_le_bytes())?;
        w.write_all(&(D::SO_LEN as u32).to_le_bytes())?;
        w.write_all(&u32::from(self.mpc_sigma.is_some()).to_le_bytes())?;
        for &v in &self
            .mpc_sigma
            .unwrap_or(MpcSigma::from_array([0.0; 6]))
            .to_array()
        {
            w.write_all(&v.to_le_bytes())?;
        }
        for t in [
            &self.ft,
            &self.ft_bias,
            &self.so_l1_w,
            &self.so_l1_b,
            &self.so_l2_w,
            &self.so_l2_b,
            &self.so_out_w,
            &self.so_out_b,
            &self.pa,
            &self.pa_bias,
        ] {
            write_words(w, t, f32::to_le_bytes)?;
        }
        if let Some(a) = &self.mpc_alpha {
            a.write_to(w)?;
        }
        if let Some(t) = &self.mpc_table {
            t.write_to(w)?;
        }
        Ok(())
    }
}

impl<D: Dims> NnueOf<D> {
    pub fn load(&mut self, path: &std::path::Path) -> std::io::Result<()> {
        self.read_from(&mut crate::weights_file::open(path)?)
    }

    /// [`Self::load`] for tools that train or re-derive the f32 tables, which only the trainer's file holds.
    pub fn load_f32(&mut self, path: &std::path::Path) -> std::io::Result<()> {
        self.load(path)?;
        if self.ft.is_empty() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "an engine or web file holds no f32 tables; pass the file the trainer wrote",
            ));
        }
        Ok(())
    }

    pub fn read_from(&mut self, r: &mut impl std::io::Read) -> std::io::Result<()> {
        use std::io::Read;
        let mut r = &mut *r;
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic == WEB_MAGIC {
            self.ft = Vec::new();
            self.pa = Vec::new();
            return self.read_web_body(r);
        }
        if &magic == ROWS_MAGIC {
            self.ft = Vec::new();
            self.pa = Vec::new();
            return self.read_rows_body(r);
        }
        if &magic != b"BBRVNN11" {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "bad nnue magic",
            ));
        }
        let mut u = [0u8; 4];
        r.read_exact(&mut u)?;
        if u32::from_le_bytes(u) as usize != D::ACC {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "accumulator width mismatch",
            ));
        }
        r.read_exact(&mut u)?;
        if u32::from_le_bytes(u) as usize != self.n_features {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "n_features mismatch",
            ));
        }
        if self.ft.is_empty() {
            self.ft = vec![0.0; self.n_features * D::ACC];
            self.pa = vec![0.0; self.n_features * D::PA_BUCKETS * D::PA];
        }
        // the stage count, which the network no longer reads
        r.read_exact(&mut u)?;
        r.read_exact(&mut u)?;
        if u32::from_le_bytes(u) as usize != self.pa.len() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "phase-adaptive layer size mismatch",
            ));
        }
        r.read_exact(&mut u)?;
        let so_len = u32::from_le_bytes(u) as usize;
        r.read_exact(&mut u)?;
        let present = u32::from_le_bytes(u) != 0;
        let mut coef = [0.0f32; MpcSigma::LEN];
        for c in coef.iter_mut() {
            r.read_exact(&mut u)?;
            *c = f32::from_le_bytes(u);
        }
        self.mpc_sigma = present.then(|| MpcSigma::from_array(coef));
        if so_len != D::SO_LEN {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "stacked read-out size mismatch",
            ));
        }
        let read_into = |r: &mut dyn Read, dst: &mut [f32]| read_words(r, dst, f32::from_le_bytes);
        read_into(r, &mut self.ft)?;
        read_into(r, &mut self.ft_bias)?;
        read_into(r, &mut self.so_l1_w)?;
        read_into(r, &mut self.so_l1_b)?;
        read_into(r, &mut self.so_l2_w)?;
        read_into(r, &mut self.so_l2_b)?;
        read_into(r, &mut self.so_out_w)?;
        read_into(r, &mut self.so_out_b)?;
        read_into(r, &mut self.pa)?;
        read_into(r, &mut self.pa_bias)?;
        (self.mpc_alpha, self.mpc_table) = read_sections(&mut r)?;
        Ok(())
    }

    /// The network as the engines load it: both feature tables as the i16 rows the search reads, everything
    /// else as [`Nnue::write_to`] writes it. Searches the same as the f32 file, at half its size.
    pub fn write_rows(&self, w: &mut impl std::io::Write) -> std::io::Result<()> {
        w.write_all(ROWS_MAGIC)?;
        self.write_head(w)?;
        let i16s = |w: &mut dyn std::io::Write, t: &[i16]| -> std::io::Result<()> {
            for chunk in t.chunks(1 << 16) {
                let bytes: Vec<u8> = chunk.iter().flat_map(|v| v.to_le_bytes()).collect();
                w.write_all(&bytes)?;
            }
            Ok(())
        };
        if self.ft.is_empty() {
            let (ft_b, pa_b) = self.sq.rows();
            i16s(w, ft_b)?;
            i16s(w, pa_b)?;
        } else {
            for t in [&self.ft, &self.pa] {
                for chunk in t.chunks(1 << 16) {
                    let rows: Vec<i16> = chunk.iter().map(|&v| stack_q::row(v)).collect();
                    i16s(w, &rows)?;
                }
            }
        }
        self.write_tail(w)
    }

    /// The dimensions and sigma that open both integer files.
    fn write_head(&self, w: &mut impl std::io::Write) -> std::io::Result<()> {
        for n in [D::ACC, self.n_features, D::PA_BUCKETS, D::PA, D::SO_LEN] {
            w.write_all(&(n as u32).to_le_bytes())?;
        }
        w.write_all(&u32::from(self.mpc_sigma.is_some()).to_le_bytes())?;
        let sigma = self.mpc_sigma.unwrap_or(MpcSigma::from_array([0.0; 6]));
        for v in sigma.to_array() {
            w.write_all(&v.to_le_bytes())?;
        }
        Ok(())
    }

    /// Everything after the feature tables in both integer files.
    fn write_tail(&self, w: &mut impl std::io::Write) -> std::io::Result<()> {
        for &v in self
            .ft_bias
            .iter()
            .chain(&self.so_l1_w)
            .chain(&self.so_l1_b)
            .chain(&self.so_l2_w)
            .chain(&self.so_l2_b)
            .chain(&self.so_out_w)
            .chain(&self.so_out_b)
            .chain(&self.pa_bias)
        {
            w.write_all(&v.to_le_bytes())?;
        }
        if let Some(a) = &self.mpc_alpha {
            a.write_to(w)?;
        }
        if let Some(t) = &self.mpc_table {
            t.write_to(w)?;
        }
        Ok(())
    }

    /// The network as the browser loads it: both feature tables on the web grid as i8, everything else as [`Nnue::write_to`] writes it.
    pub fn write_web(&self, w: &mut impl std::io::Write) -> std::io::Result<()> {
        w.write_all(WEB_MAGIC)?;
        self.write_head(w)?;
        let (ft_steps, ft_q) = web_grid(&self.ft, D::ACC);
        let (mut pa_steps, mut pa_q) = (Vec::new(), Vec::new());
        for bucket in self.pa.chunks(self.n_features * D::PA) {
            let (s, q) = web_grid(bucket, D::PA);
            pa_steps.extend(s);
            pa_q.extend(q);
        }
        for v in ft_steps.iter().chain(&pa_steps) {
            w.write_all(&v.to_le_bytes())?;
        }
        let bytes: Vec<u8> = ft_q.iter().chain(&pa_q).map(|&k| k as u8).collect();
        w.write_all(&bytes)?;
        self.write_tail(w)
    }

    /// Starts both feature tables and their biases from a web model written for `web_patterns`, which must
    /// have this network's masks in the same order, each in its own table: a row is the mean of its masks'
    /// rows over this network's leading lanes, and a bias the web model's leading lanes.
    pub fn init_from_web(
        &mut self,
        web_patterns: &'static [Pattern],
        r: &mut impl std::io::Read,
    ) -> std::io::Result<()> {
        use std::io::Read;
        let bad =
            |what: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, what.to_string());
        let web_ix = PatternIndexer::new(web_patterns);
        if web_ix.n_masks() != self.n_masks || D::PA_BUCKETS != 1 {
            return Err(bad("the web model's masks do not match this network's"));
        }
        let web_off = web_ix.mask_offsets();
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != WEB_MAGIC {
            return Err(bad("not a web model"));
        }
        let mut u = [0u8; 4];
        let mut head = [0usize; 5];
        for h in head.iter_mut() {
            r.read_exact(&mut u)?;
            *h = u32::from_le_bytes(u) as usize;
        }
        let [acc, nf, buckets, pad, so_len] = head;
        let wh = acc / 2;
        let web_nf: usize = web_patterns.iter().map(|p| p.table_size()).sum();
        if nf != web_nf || buckets != 1 || wh < D::H || pad < D::PA {
            return Err(bad(
                "the web model is not an untied, wider network on these masks",
            ));
        }
        let f32s = |r: &mut dyn Read, n: usize| -> std::io::Result<Vec<f32>> {
            let mut b = vec![0u8; n * 4];
            r.read_exact(&mut b)?;
            Ok(b.as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect())
        };
        r.read_exact(&mut u)?;
        f32s(r, MpcSigma::LEN)?;
        let ft_steps = f32s(r, acc)?;
        let pa_steps = f32s(r, pad)?;
        let mut ft_q = vec![0u8; nf * acc];
        r.read_exact(&mut ft_q)?;
        let mut pa_q = vec![0u8; nf * pad];
        r.read_exact(&mut pa_q)?;
        let ft_bias = f32s(r, acc)?;
        f32s(r, so_len)?;
        let pa_bias = f32s(r, pad)?;

        let web_ft = |row: usize, lane: usize| ft_q[row * acc + lane] as i8 as f32 * ft_steps[lane];
        let web_pa = |row: usize, lane: usize| pa_q[row * pad + lane] as i8 as f32 * pa_steps[lane];
        let (h, pd) = (D::H, D::PA);
        let rows_per_mask = web_patterns
            .iter()
            .flat_map(|p| p.masks.iter().map(move |_| p.table_size()));
        let mut count = vec![0u32; self.n_features];
        self.ft.fill(0.0);
        self.pa.fill(0.0);
        for (m, n_rows) in rows_per_mask.enumerate() {
            let (own, web) = (self.mask_off[m] as usize, web_off[m] as usize);
            for idx in 0..n_rows {
                let (row, w) = (own + idx, web + idx);
                count[row] += 1;
                for j in 0..h {
                    self.ft[row * 2 * h + j] += web_ft(w, j);
                    self.ft[row * 2 * h + h + j] += web_ft(w, wh + j);
                }
                for j in 0..pd {
                    self.pa[row * pd + j] += web_pa(w, j);
                }
            }
        }
        for (row, &n) in count.iter().enumerate() {
            let n = n as f32;
            for v in &mut self.ft[row * 2 * h..(row + 1) * 2 * h] {
                *v /= n;
            }
            for v in &mut self.pa[row * pd..(row + 1) * pd] {
                *v /= n;
            }
        }
        self.ft_bias[..h].copy_from_slice(&ft_bias[..h]);
        self.ft_bias[h..].copy_from_slice(&ft_bias[wh..wh + h]);
        self.pa_bias.copy_from_slice(&pa_bias[..pd]);
        Ok(())
    }

    /// Reads what [`Nnue::write_web`] wrote without ever holding the f32 tables, ready to search.
    pub fn read_web(
        patterns: &'static [Pattern],
        r: &mut impl std::io::Read,
    ) -> std::io::Result<Self> {
        let mut nn = Self::with_tables(patterns, false);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != WEB_MAGIC {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "not a web model",
            ));
        }
        nn.read_web_body(r)?;
        Ok(nn)
    }

    /// The dimensions and sigma that open both integer files, checked against this network.
    fn read_head(&mut self, r: &mut impl std::io::Read) -> std::io::Result<()> {
        let mut u = [0u8; 4];
        for (n, what) in [
            (D::ACC, "accumulator width mismatch"),
            (self.n_features, "n_features mismatch"),
            (D::PA_BUCKETS, "phase bucket count mismatch"),
            (D::PA, "phase width mismatch"),
            (D::SO_LEN, "stacked read-out size mismatch"),
        ] {
            r.read_exact(&mut u)?;
            if u32::from_le_bytes(u) as usize != n {
                return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, what));
            }
        }
        r.read_exact(&mut u)?;
        let present = u32::from_le_bytes(u) != 0;
        let coef = read_f32s(r, MpcSigma::LEN)?;
        self.mpc_sigma = present.then(|| MpcSigma::from_array(coef.try_into().unwrap()));
        Ok(())
    }

    /// Everything after the feature tables in both integer files; then builds the integer network from the rows.
    fn read_tail(
        &mut self,
        r: &mut impl std::io::Read,
        ft_b: Aligned<i16>,
        pa_b: Aligned<i16>,
    ) -> std::io::Result<()> {
        for t in [
            &mut self.ft_bias,
            &mut self.so_l1_w,
            &mut self.so_l1_b,
            &mut self.so_l2_w,
            &mut self.so_l2_b,
            &mut self.so_out_w,
            &mut self.so_out_b,
            &mut self.pa_bias,
        ] {
            let n = t.len();
            *t = read_f32s(r, n)?;
        }
        (self.mpc_alpha, self.mpc_table) = read_sections(r)?;
        self.sq = stack_q::StackQ::build_from_rows(self, ft_b, pa_b);
        Ok(())
    }

    /// The integer-row file after its magic; leaves the f32 tables as they are.
    fn read_rows_body(&mut self, r: &mut impl std::io::Read) -> std::io::Result<()> {
        self.read_head(r)?;
        let i16s = |r: &mut dyn std::io::Read, n: usize| -> std::io::Result<Aligned<i16>> {
            let mut out = Aligned::<i16>::new(n);
            // Any two bytes are an i16.
            let bytes =
                unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), 2 * n) };
            r.read_exact(bytes)?;
            if cfg!(target_endian = "big") {
                out.iter_mut().for_each(|v| *v = v.swap_bytes());
            }
            Ok(out)
        };
        let ft_b = i16s(r, self.n_features * D::ACC)?;
        let pa_b = i16s(r, D::PA_BUCKETS * self.n_features * D::PA)?;
        self.read_tail(r, ft_b, pa_b)
    }

    /// The web model after its magic; leaves the f32 tables as they are and builds the integer ones.
    fn read_web_body(&mut self, r: &mut impl std::io::Read) -> std::io::Result<()> {
        use std::io::Read;
        self.read_head(r)?;
        let ft_steps = read_f32s(r, D::ACC)?;
        let pa_steps = read_f32s(r, D::PA_BUCKETS * D::PA)?;
        // One row at a time, so the i8 tables never sit in memory beside the integer ones.
        let rows = |r: &mut dyn Read, steps: &[f32], out: &mut [i16]| -> std::io::Result<()> {
            let mut buf = vec![0u8; steps.len()];
            for row in out.chunks_mut(steps.len()) {
                r.read_exact(&mut buf)?;
                for ((v, &k), &s) in row.iter_mut().zip(&buf).zip(steps) {
                    *v = stack_q::row(k as i8 as f32 * s);
                }
            }
            Ok(())
        };
        let mut ft_b = Aligned::new(self.n_features * D::ACC);
        rows(r, &ft_steps, &mut ft_b)?;
        let mut pa_b = Aligned::new(D::PA_BUCKETS * self.n_features * D::PA);
        for (steps, bucket) in pa_steps
            .chunks(D::PA)
            .zip(pa_b.chunks_mut(self.n_features * D::PA))
        {
            rows(r, steps, bucket)?;
        }
        self.read_tail(r, ft_b, pa_b)
    }
}

fn read_f32s(r: &mut impl std::io::Read, n: usize) -> std::io::Result<Vec<f32>> {
    let mut b = vec![0u8; n * 4];
    r.read_exact(&mut b)?;
    Ok(b.as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect())
}

/// Tags an engine file, whose two feature tables are the i16 rows the search reads instead of f32.
const ROWS_MAGIC: &[u8; 8] = b"BBRVNNI1";
/// Tags a web model, whose two feature tables are i8 on [`web_grid`] instead of f32.
const WEB_MAGIC: &[u8; 8] = b"BBRVWEB1";
/// Steps either side of zero on the web grid: every i8 but `i8::MIN`.
const WEB_LEVELS: f32 = 127.0;

/// `t` on the web grid, lane by lane across rows of `width`: one step is the lane's largest magnitude over [`WEB_LEVELS`].
/// An entry stands for its i8 times its lane's step.
fn web_grid(t: &[f32], width: usize) -> (Vec<f32>, Vec<i8>) {
    let mut steps = vec![1.0f32; width];
    for (lane, step) in steps.iter_mut().enumerate() {
        let m = t
            .iter()
            .skip(lane)
            .step_by(width)
            .fold(0f32, |m, v| m.max(v.abs()));
        if m > 0.0 {
            *step = m / WEB_LEVELS;
        }
    }
    let q = t
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            (v / steps[i % width])
                .round()
                .clamp(-WEB_LEVELS, WEB_LEVELS) as i8
        })
        .collect();
    (steps, q)
}

#[cfg(test)]
pub(crate) fn test_patterns() -> &'static [crate::pattern::Pattern] {
    use crate::pattern::{sq::*, Pattern};
    &[
        Pattern {
            name: "Edge2X",
            size: 10,
            masks: &[
                &[A1, B1, C1, D1, E1, F1, G1, H1, B2, G2],
                &[A8, B8, C8, D8, E8, F8, G8, H8, B7, G7],
                &[A1, A2, A3, A4, A5, A6, A7, A8, B2, B7],
                &[H1, H2, H3, H4, H5, H6, H7, H8, G2, G7],
            ],
        },
        Pattern {
            name: "Corner3x3",
            size: 9,
            masks: &[
                &[A1, B1, C1, A2, B2, C2, A3, B3, C3],
                &[A8, B8, C8, A7, B7, C7, A6, B6, C6],
                &[H1, G1, F1, H2, G2, F2, H3, G3, F3],
                &[H8, G8, F8, H7, G7, F7, H6, G6, F6],
            ],
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Boards from a fixed walk of legal moves, with every few plies kept.
    fn walk_boards() -> Vec<Board> {
        let mut s: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut out = Vec::new();
        for _ in 0..12 {
            let mut b = Board::new();
            while !b.is_game_over() {
                let moves: Vec<_> = b.movable_iter().collect();
                if moves.is_empty() {
                    b.pass();
                    continue;
                }
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                b.make_move(moves[(s % moves.len() as u64) as usize])
                    .unwrap();
                if b.empty_count().is_multiple_of(5) && b.movable_count() > 0 {
                    out.push(b);
                }
            }
        }
        out
    }

    /// The f32 tables moved onto the web grid, which is what a web model stands for.
    fn snap_to_web_grid(nn: &mut Nnue) {
        let snap = |t: &mut [f32], width: usize| {
            let (steps, q) = web_grid(t, width);
            for (i, v) in t.iter_mut().enumerate() {
                *v = q[i] as f32 * steps[i % width];
            }
        };
        snap(&mut nn.ft, ACC_DIMS);
        let per_bucket = nn.n_features * PA_DIMS;
        for bucket in nn.pa.chunks_mut(per_bucket) {
            snap(bucket, PA_DIMS);
        }
    }

    #[test]
    fn a_web_model_searches_exactly_like_its_tables_rounded_to_the_grid() {
        let mut nn = Nnue::new(test_patterns());
        nn.init_weights();
        nn.set_mpc_sigma(Some(MpcSigma::from_array([
            -0.05, 0.3, -0.6, 0.011, 0.5, 3.25,
        ])));
        nn.set_mpc_alpha(Some(alpha_for_test()));
        nn.set_mpc_table(Some(table_for_test()));
        let mut bytes = Vec::new();
        nn.write_web(&mut bytes).unwrap();

        let web = Nnue::read_web(test_patterns(), &mut bytes.as_slice()).unwrap();
        assert!(
            web.ft.is_empty() && web.pa.is_empty(),
            "no f32 tables are held"
        );
        let mut native = Nnue::new(test_patterns());
        native.read_from(&mut bytes.as_slice()).unwrap();
        snap_to_web_grid(&mut nn);
        nn.quantize();

        assert_eq!(web.mpc_sigma(), nn.mpc_sigma());
        assert_eq!(web.mpc_alpha(), nn.mpc_alpha());
        assert_eq!(web.mpc_table(), nn.mpc_table());
        let boards = walk_boards();
        assert!(boards.len() > 100);
        for b in &boards {
            let ix = nn.indexer.init(b.black, b.white);
            let want = nn.eval_from_indices(&ix, b).to_bits();
            assert_eq!(web.eval_from_indices(&ix, b).to_bits(), want, "{b:?}");
            assert_eq!(native.eval_from_indices(&ix, b).to_bits(), want, "{b:?}");
        }
    }

    #[test]
    fn an_engine_file_searches_exactly_like_the_f32_network_and_writes_itself_back_unchanged() {
        let mut nn = Nnue::new(test_patterns());
        nn.init_weights();
        nn.set_mpc_sigma(Some(MpcSigma::from_array([
            -0.05, 0.3, -0.6, 0.011, 0.5, 3.25,
        ])));
        nn.set_mpc_alpha(Some(alpha_for_test()));
        nn.set_mpc_table(Some(table_for_test()));
        nn.quantize();
        let mut bytes = Vec::new();
        nn.write_rows(&mut bytes).unwrap();

        let mut rows = Nnue::new(test_patterns());
        rows.read_from(&mut bytes.as_slice()).unwrap();
        assert!(rows.ft.is_empty() && rows.pa.is_empty());
        assert_eq!(rows.mpc_sigma(), nn.mpc_sigma());
        assert_eq!(rows.mpc_alpha(), nn.mpc_alpha());
        assert_eq!(rows.mpc_table(), nn.mpc_table());
        for b in &walk_boards() {
            let ix = nn.indexer.init(b.black, b.white);
            let want = nn.eval_from_indices(&ix, b).to_bits();
            assert_eq!(rows.eval_from_indices(&ix, b).to_bits(), want, "{b:?}");
        }
        let mut again = Vec::new();
        rows.write_rows(&mut again).unwrap();
        assert!(again == bytes);
    }

    #[test]
    fn the_web_grid_keeps_each_lane_s_largest_weight_exact() {
        let t = [0.25, -2.0, 0.0, 1.0, 0.125, 0.0];
        let (steps, q) = web_grid(&t, 3);
        assert_eq!(
            steps,
            vec![1.0 / 127.0, 2.0 / 127.0, 1.0],
            "an all-zero lane keeps a step of one"
        );
        assert_eq!(q, vec![32, -127, 0, 127, 8, 0]);
    }

    #[test]
    fn head_only_ranges_must_cover_whole_pattern_add_buckets() {
        assert!(owns_whole_buckets(50, 59));
        assert!(owns_whole_buckets(40, 59));
        assert!(!owns_whole_buckets(48, 59));
        assert!(!owns_whole_buckets(50, 55));
        assert!(!owns_whole_buckets(50, 60));
    }

    #[test]
    fn a_compressed_name_is_never_written_uncompressed() {
        let path = std::env::temp_dir().join(format!("kuroobi-zst-{}.zst", std::process::id()));
        let mut nn = Nnue::new(test_patterns());
        nn.init_weights();
        assert!(nn.save(&path).is_err());
        assert!(!path.exists());
    }

    #[test]
    fn a_file_carries_the_sigma_it_was_measured_with_or_says_it_has_none() {
        let dir = std::env::temp_dir().join(format!("kuroobi-sigma-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("m.bin");

        let mut nn = Nnue::new(test_patterns());
        nn.init_weights();
        assert_eq!(nn.mpc_sigma(), None, "a fresh model has no measurement");
        nn.save(&path).unwrap();
        let mut back = Nnue::new(test_patterns());
        back.load(&path).unwrap();
        assert_eq!(back.mpc_sigma(), None);

        let s = MpcSigma::from_array([-0.05, 0.3, -0.6, 0.011, 0.5, 3.25]);
        nn.set_mpc_sigma(Some(s));
        nn.save(&path).unwrap();
        let mut back = Nnue::new(test_patterns());
        back.load(&path).unwrap();
        assert_eq!(back.mpc_sigma(), Some(s));
        assert_eq!(back.mpc_sigma().unwrap().value(30, 8, 4), s.value(30, 8, 4));

        std::fs::remove_file(&path).ok();
        std::fs::remove_dir(&dir).ok();
    }

    fn alpha_for_test() -> MpcAlpha {
        let (depths, empties) = (vec![10, 18], vec![20, 40]);
        let n = depths.len() * empties.len() * MpcAlpha::BUCKETS * MpcAlpha::BUCKETS;
        MpcAlpha {
            depths,
            empties,
            cells: (0..n).map(|i| 0.5 + i as f32 / 64.0).collect(),
        }
    }

    #[test]
    fn a_file_carries_its_alpha_and_one_written_without_it_still_loads() {
        let dir = std::env::temp_dir().join(format!("kuroobi-alpha-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("m.bin");

        let mut nn = Nnue::new(test_patterns());
        nn.init_weights();
        nn.save(&path).unwrap();
        let mut back = Nnue::new(test_patterns());
        back.load(&path).unwrap();
        assert_eq!(back.mpc_alpha(), None);

        nn.set_mpc_alpha(Some(alpha_for_test()));
        nn.save(&path).unwrap();
        let mut back = Nnue::new(test_patterns());
        back.load(&path).unwrap();
        assert_eq!(back.mpc_alpha(), Some(&alpha_for_test()));
        assert_eq!(back.ft, nn.ft, "the weights before the table are untouched");

        std::fs::remove_file(&path).ok();
        std::fs::remove_dir(&dir).ok();
    }

    fn table_for_test() -> MpcTable {
        MpcTable {
            empties: vec![20, 30],
            depths: vec![4, 8],
            cells: vec![[0.5, 1.0], [0.25, 2.0], [-1.0, 3.0], [-0.5, 4.0]],
        }
    }

    #[test]
    fn a_file_carries_its_table_beside_its_alpha_and_one_without_them_still_loads() {
        let dir = std::env::temp_dir().join(format!("kuroobi-table-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("m.bin");

        let mut nn = Nnue::new(test_patterns());
        nn.init_weights();
        nn.save(&path).unwrap();
        let mut back = Nnue::new(test_patterns());
        back.load(&path).unwrap();
        assert_eq!(back.mpc_table(), None);

        nn.set_mpc_table(Some(table_for_test()));
        nn.save(&path).unwrap();
        let mut back = Nnue::new(test_patterns());
        back.load(&path).unwrap();
        assert_eq!(back.mpc_table(), Some(&table_for_test()));
        assert_eq!(back.mpc_alpha(), None);

        nn.set_mpc_alpha(Some(alpha_for_test()));
        nn.save(&path).unwrap();
        let mut back = Nnue::new(test_patterns());
        back.load(&path).unwrap();
        assert_eq!(back.mpc_table(), Some(&table_for_test()));
        assert_eq!(back.mpc_alpha(), Some(&alpha_for_test()));

        std::fs::remove_file(&path).ok();
        std::fs::remove_dir(&dir).ok();
    }

    #[test]
    fn the_table_reads_the_nearest_measured_cell() {
        let t = table_for_test();
        assert_eq!(t.value(25, 6), (0.5, 1.0), "ties go to the fewer");
        assert_eq!(t.value(0, 2), (0.5, 1.0));
        assert_eq!(
            t.value(20, 20),
            (0.25, 2.0),
            "past the deepest, the deepest"
        );
        assert_eq!(t.value(26, 7), (-0.5, 4.0));
        assert_eq!(t.value(60, 4), (-1.0, 3.0));
    }

    #[test]
    fn a_table_out_of_order_or_with_an_unusable_cell_is_refused() {
        let read = |t: &MpcTable| {
            let mut bytes = Vec::new();
            t.write_to(&mut bytes).unwrap();
            MpcTable::read_body(&mut &bytes[8..])
        };
        assert!(read(&table_for_test()).is_ok());
        let mut t = table_for_test();
        t.empties = vec![30, 20];
        assert!(read(&t).is_err());
        let mut t = table_for_test();
        t.cells[1][1] = 0.0;
        assert!(read(&t).is_err());
        let mut huge = Vec::new();
        huge.extend_from_slice(&u32::MAX.to_le_bytes());
        huge.extend_from_slice(&1u32.to_le_bytes());
        assert!(MpcTable::read_body(&mut huge.as_slice()).is_err());
    }

    #[test]
    fn alpha_is_the_cell_at_a_measured_point_and_the_mean_halfway() {
        let a = alpha_for_test();
        let (own, opp) = (10, 4); // buckets 2 and 0
        let cell = |d: usize, e: usize| a.cell(d, e, 2, 0);
        assert_eq!(a.value(10, 20, own, opp), cell(0, 0));
        assert_eq!(a.value(18, 40, own, opp), cell(1, 1));
        let mid = (cell(0, 0) + cell(0, 1) + cell(1, 0) + cell(1, 1)) / 4.0;
        assert!((a.value(14, 30, own, opp) - mid).abs() < 1e-6);
        assert_eq!(
            a.value(30, 60, own, opp),
            cell(1, 1),
            "beyond the last points it holds"
        );
    }

    #[test]
    fn a_saved_network_reads_back() {
        let mut a = Nnue::new(test_patterns());
        a.init_weights();
        let mut bytes = Vec::new();
        a.write_to(&mut bytes).unwrap();
        let mut b = Nnue::new(test_patterns());
        b.read_from(&mut bytes.as_slice()).unwrap();
        assert_eq!(a.ft, b.ft);
        assert_eq!(a.pa, b.pa);
        assert_eq!(a.so_l1_w, b.so_l1_w);
        assert_eq!(a.so_out_b, b.so_out_b);
    }

    #[test]
    fn adam_moments_survive_a_round_trip_and_a_mismatch_does_not() {
        let mut nn = Nnue::new(test_patterns());
        nn.init_weights();
        let mut a = AdamState::new(&nn);
        a.wd = 0.0125;
        a.t = 4321;
        a.stamp_cur = 77;
        for (i, x) in a.m_ft.iter_mut().enumerate().take(64) {
            *x = i as f32 * 0.5;
        }
        for (i, x) in a.v_ft_bias.iter_mut().enumerate().take(16) {
            *x = 1.0 / (i as f32 + 2.0);
        }
        a.ft_last[3] = 99;
        a.m_factor = vec![0.25, -1.0];
        a.v_factor = vec![0.5, 2.0];
        let mut buf: Vec<u8> = Vec::new();
        a.write_state(&mut buf).unwrap();

        let mut b = AdamState::new(&nn);
        b.read_state(&mut &buf[..], true).unwrap();
        assert_eq!(b.t, 4321);
        assert_eq!(b.stamp_cur, 77);
        assert_eq!(b.wd, 0.0125);
        assert_eq!(b.ft_last[3], 99);
        assert_eq!(&b.m_ft[..64], &a.m_ft[..64]);
        assert_eq!(&b.v_ft_bias[..16], &a.v_ft_bias[..16]);
        assert_eq!(b.m_factor, a.m_factor);
        assert_eq!(b.v_factor, a.v_factor);

        let before_factor = &buf[..buf.len() - 2 * (8 + 2 * 4)];
        let mut old = AdamState::new(&nn);
        old.read_state(&mut &before_factor[..], false).unwrap();
        assert_eq!(old.ft_last[3], 99);
        assert!(old.m_factor.is_empty());

        let mut other = Nnue::new(&test_patterns()[1..]);
        other.init_weights();
        let mut c = AdamState::new(&other);
        assert!(
            c.read_state(&mut &buf[..], true).is_err(),
            "moments from another model shape must be refused"
        );
    }

    #[test]
    fn the_margin_has_a_floor() {
        let s = MpcSigma::from_array([-1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
        assert_eq!(s.value(60, 8, 4), 1.0);
    }

    #[test]
    fn training_forward_matches_eval() {
        let mut nn = Nnue::new(test_patterns());
        nn.init_weights();
        let mut s: u64 = 0xDEAD_BEEF_1234_5678;
        let mut rnd = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 - 8.388_608e6) / 8.388_608e6
        };
        for v in nn.ft.iter_mut() {
            *v = rnd() * 0.02;
        }

        let board = Board::new();
        let ix = nn.indices(board.black, board.white);
        let stage = crate::nnue::stage(&board);
        let mob = 3usize;

        let evaluated = nn.forward(&nn.features_black(&ix), mob, stage);

        let mut sink = GradSink::new(1);
        let sq0 = nn.grad_black_into(&ix, stage, mob, 0.0, &mut sink);
        let sq2 = nn.grad_black_into(&ix, stage, mob, 2.0, &mut sink);
        let trained = (sq0 - sq2 + 4.0) / 4.0;

        assert!(
            (trained - evaluated).abs() < 1e-3 * evaluated.abs().max(1.0),
            "training forward {trained} vs evaluated {evaluated}: the trainer \
             is descending on a different function than the search reads"
        );
    }

    #[test]
    fn stacked_gradient_matches_finite_differences() {
        let mut nn = Nnue::new(test_patterns());
        nn.init_weights();
        let mut s: u64 = 0x0BAD_C0DE_1234_5678;
        let mut rnd = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 - 8.388_608e6) / 8.388_608e6
        };
        for v in nn.ft.iter_mut() {
            *v = rnd() * 0.3;
        }
        for v in nn.ft_bias.iter_mut() {
            *v = rnd() * 0.3;
        }
        for v in nn.pa.iter_mut() {
            *v = rnd() * 0.3;
        }
        for v in nn.pa_bias.iter_mut() {
            *v = rnd() * 0.3;
        }
        for v in nn.so_l1_w.iter_mut() {
            *v = rnd() * 0.5;
        }
        for v in nn.so_l1_b.iter_mut() {
            *v = rnd() * 0.5;
        }
        for v in nn.so_l2_w.iter_mut() {
            *v = rnd() * 0.5;
        }
        for v in nn.so_l2_b.iter_mut() {
            *v = rnd() * 0.5;
        }
        for v in nn.so_out_w.iter_mut() {
            *v = rnd() * 0.5;
        }
        for v in nn.so_out_b.iter_mut() {
            *v = rnd() * 0.5;
        }

        let mut board = Board::new();
        for _ in 0..17 {
            let m = board.movable();
            if m == 0 {
                board.pass();
                continue;
            }
            let pos = Position::from_index(m.trailing_zeros()).unwrap();
            board.make_move(pos).unwrap();
        }
        let ix = nn.indices(board.black, board.white);
        let stage = crate::nnue::stage(&board);
        let mob = Nnue::mob_index(&board);
        let target = 7.0f32;

        let mut sink = GradSink::new(1);
        nn.grad_black_into(&ix, stage, mob, target, &mut sink);

        let feats = nn.features_black(&ix);
        let loss = |nn: &Nnue| -> f32 {
            let out = nn.forward(&feats, mob, stage);
            let e = (out - target) / SO_SCORE;
            e * e
        };

        let row = feats[0] as usize;
        let pa_row = MainDims::pa_bucket(stage) * nn.n_features + row;
        let mut cases: Vec<(&str, usize, f32)> = Vec::new();
        for i in [0usize, 1, 7] {
            cases.push((
                "so_l1_w",
                i,
                sink.so_l1_w[so_stage(stage) * SO_L1 * MainDims::L1_IN + i],
            ));
            cases.push((
                "so_l2_w",
                i,
                sink.so_l2_w[so_stage(stage) * SO_L2 * SO_L1 * 2 + i],
            ));
            cases.push((
                "so_out_w",
                i,
                sink.so_out_w[so_stage(stage) * SO_OUT_IN + i],
            ));
        }
        cases.push(("so_out_b", so_stage(stage), sink.so_out_b[so_stage(stage)]));
        cases.push((
            "so_l1_b",
            so_stage(stage) * SO_L1,
            sink.so_l1_b[so_stage(stage) * SO_L1],
        ));
        cases.push((
            "so_l2_b",
            so_stage(stage) * SO_L2,
            sink.so_l2_b[so_stage(stage) * SO_L2],
        ));
        for i in [0usize, 3] {
            cases.push(("ft_bias", i, sink.ft_bias[i]));
        }
        // One part, so every row lands in bucket zero.
        let ft_grad: Vec<(usize, f32)> = sink.ft_rows[0]
            .iter()
            .find(|(r, _)| *r as usize == row)
            .map(|(_, v)| vec![(0usize, v[0]), (3usize, v[3])])
            .unwrap_or_default();
        assert!(!ft_grad.is_empty(), "no gradient was pushed for row {row}");
        let pa_grad: Vec<(usize, f32)> = sink.pa_rows[0]
            .iter()
            .find(|(r, _)| *r as usize == pa_row)
            .map(|(_, v)| vec![(0usize, v[0]), (5usize, v[5])])
            .unwrap_or_default();

        let mut worst = 0.0f32;
        let mut worst_name = String::new();
        let mut check = |nn: &mut Nnue, name: &str, sel: u8, i: usize, want: f32| {
            let h = 1e-3f32;
            let cell = |nn: &mut Nnue, sel: u8, i: usize| -> *mut f32 {
                match sel {
                    0 => &mut nn.so_l1_w[i],
                    1 => &mut nn.so_l2_w[i],
                    2 => &mut nn.so_out_w[i],
                    3 => &mut nn.so_out_b[i],
                    4 => &mut nn.so_l1_b[i],
                    5 => &mut nn.so_l2_b[i],
                    6 => &mut nn.ft_bias[i],
                    7 => &mut nn.ft[i],
                    _ => &mut nn.pa[i],
                }
            };
            let orig = unsafe { *cell(nn, sel, i) };
            unsafe { *cell(nn, sel, i) = orig + h };
            let up = loss(nn);
            unsafe { *cell(nn, sel, i) = orig - h };
            let down = loss(nn);
            unsafe { *cell(nn, sel, i) = orig };
            let numeric = (up - down) / (2.0 * h);
            let d = if (numeric - want).abs() < 1e-4 {
                0.0
            } else {
                (numeric - want).abs() / numeric.abs().max(want.abs()).max(1e-4)
            };
            if d > worst {
                worst = d;
                worst_name = format!("{name}[{i}] numeric {numeric:.6} sink {want:.6}");
            }
        };

        for (name, i, g) in cases {
            let sel = match name {
                "so_l1_w" => 0,
                "so_l2_w" => 1,
                "so_out_w" => 2,
                "so_out_b" => 3,
                "so_l1_b" => 4,
                "so_l2_b" => 5,
                _ => 6,
            };
            let idx = match name {
                "so_l1_w" => so_stage(stage) * SO_L1 * MainDims::L1_IN + i,
                "so_l2_w" => so_stage(stage) * SO_L2 * SO_L1 * 2 + i,
                "so_out_w" => so_stage(stage) * SO_OUT_IN + i,
                _ => i,
            };
            check(&mut nn, name, sel, idx, g);
        }
        for (j, g) in ft_grad {
            check(&mut nn, "ft", 7, row * ACC_DIMS + j, g);
        }
        for (j, g) in pa_grad {
            check(&mut nn, "pa", 8, pa_row * PA_DIMS + j, g);
        }

        assert!(
            worst < 0.02,
            "backward disagrees with finite differences by {worst:.4} relative: {worst_name}"
        );
    }
}
