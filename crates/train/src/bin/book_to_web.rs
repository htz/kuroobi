//! Writes an Egaroucid book (`.egbk3`) as the web's packed book the browser loads:
//! `book_to_web IN.egbk3 OUT.bin FULL_PLY MIN_LINES`. Every position up to move FULL_PLY is kept, and past it those
//! that at least MIN_LINES lines run through, as far as they are reached from the opening through kept positions; a
//! child left out keeps its value and lines in its parent.

use std::collections::{HashMap, HashSet};
use std::io::Read;
use std::process::ExitCode;

use kuroobi::book::{
    after, board_from_key, Book, WEB_MAGIC, WEB_NO_MOVE, WEB_SEEN, WEB_VALUE_ONLY,
};
use kuroobi::{Board, Position};

#[derive(Clone, Copy)]
struct Rec {
    /// The position as the file has it: its best move outside the book is in this form.
    player: u64,
    opponent: u64,
    value: i8,
    lines: u32,
    leaf_value: i8,
    leaf_move: i8,
}

/// The book's positions by [`Book::key`], each as the file has it: 25 bytes after a 14-byte header, the side to
/// move's discs and the other side's (bit n is square n), its value, its level, the lines through it, then its best
/// move outside the book (value, square, level).
fn read(path: &str) -> std::io::Result<HashMap<(u64, u64), Rec>> {
    let bad = |what: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, what.to_string());
    let mut f = std::io::BufReader::with_capacity(1 << 24, std::fs::File::open(path)?);
    let mut head = [0u8; 14];
    f.read_exact(&mut head)?;
    if &head[..9] != b"DICUORAGE" || head[9] != 3 {
        return Err(bad("not an egbk3 book"));
    }
    let n = u32::from_le_bytes([head[10], head[11], head[12], head[13]]) as usize;
    let mut out = HashMap::with_capacity(n);
    let mut d = [0u8; 25];
    while f.read_exact(&mut d).is_ok() {
        let p = u64::from_le_bytes(d[0..8].try_into().unwrap());
        let o = u64::from_le_bytes(d[8..16].try_into().unwrap());
        let rec = Rec {
            player: p,
            opponent: o,
            value: d[16] as i8,
            lines: u32::from_le_bytes(d[18..22].try_into().unwrap()),
            leaf_value: d[22] as i8,
            leaf_move: d[23] as i8,
        };
        out.insert(Book::key(&board_from_key((p, o))).0, rec);
    }
    Ok(out)
}

fn lines(out: &mut Vec<u8>, mut v: u32) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            return;
        }
        out.push(b | 0x80);
    }
}

/// The best move outside the book as a move on `b`, which may be the file's position turned or mirrored.
fn leaf_here(b: &Board, r: &Rec) -> Option<Position> {
    let filed = Position::from_index(u32::try_from(r.leaf_move).ok()?)?;
    let canonical = Book::map_move(filed, Book::key(&board_from_key((r.player, r.opponent))).1);
    let sym = Book::key(b).1;
    b.movable_iter()
        .find(|&m| Book::map_move(m, sym) == canonical)
}

struct Writer<'a> {
    recs: &'a HashMap<(u64, u64), Rec>,
    full_ply: usize,
    min_lines: u32,
    seen: HashSet<(u64, u64)>,
    out: Vec<u8>,
}

impl Writer<'_> {
    fn kept(&self, b: &Board) -> Option<Rec> {
        let r = *self.recs.get(&Book::key(b).0)?;
        let ply = 60 - b.empty_count() as usize;
        (ply <= self.full_ply || r.lines >= self.min_lines).then_some(r)
    }

    fn node(&mut self, b: Board, r: Rec) {
        self.seen.insert(Book::key(&b).0);
        self.out.push(r.value as u8);
        lines(&mut self.out, r.lines);
        match leaf_here(&b, &r) {
            Some(m) => self.out.extend([m.index(), r.leaf_value as u8]),
            None => self.out.push(WEB_NO_MOVE),
        }
        let moves: Vec<Position> = b
            .movable_iter()
            .filter(|&m| self.recs.contains_key(&Book::key(&after(&b, m)).0))
            .collect();
        self.out.push(moves.len() as u8);
        for m in moves {
            let c = after(&b, m);
            let key = Book::key(&c).0;
            match self.kept(&c) {
                Some(_) if self.seen.contains(&key) => self.out.push(m.index() | WEB_SEEN),
                Some(cr) => {
                    self.out.push(m.index());
                    self.node(c, cr);
                }
                None => {
                    let cr = self.recs[&key];
                    self.out
                        .extend([m.index() | WEB_VALUE_ONLY, cr.value as u8]);
                    lines(&mut self.out, cr.lines);
                }
            }
        }
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [input, output, full_ply, min_lines] = args.as_slice() else {
        eprintln!("usage: book_to_web IN.egbk3 OUT.bin FULL_PLY MIN_LINES");
        return ExitCode::FAILURE;
    };
    let (Ok(full_ply), Ok(min_lines)) = (full_ply.parse(), min_lines.parse()) else {
        eprintln!("FULL_PLY and MIN_LINES are numbers");
        return ExitCode::FAILURE;
    };
    let t0 = std::time::Instant::now();
    eprintln!("reading {input}");
    let recs = match read(input) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("{input}: {e}");
            return ExitCode::FAILURE;
        }
    };
    let mut w = Writer {
        recs: &recs,
        full_ply,
        min_lines,
        seen: HashSet::new(),
        out: WEB_MAGIC.to_vec(),
    };
    let start = Board::new();
    let Some(root) = w.kept(&start) else {
        eprintln!("{input}: no opening position");
        return ExitCode::FAILURE;
    };
    eprintln!("walking {} positions", recs.len());
    w.node(start, root);
    eprintln!("writing {output}");
    if let Err(e) = std::fs::write(output, &w.out) {
        eprintln!("{output}: {e}");
        return ExitCode::FAILURE;
    }
    eprintln!(
        "{} of {} positions, {} bytes in {:.1}s",
        w.seen.len(),
        recs.len(),
        w.out.len(),
        t0.elapsed().as_secs_f64()
    );
    ExitCode::SUCCESS
}
