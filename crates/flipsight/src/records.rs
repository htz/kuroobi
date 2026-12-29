//! A bot's finished matches as the screens read them. `results.jsonl` grows by several KB a
//! match (each move's evals and clocks, the site's own record), so it is read once, only as far as
//! it has grown since, and the screens are sent a few fields a match; a match's moves and evals
//! are read from its own line when it is picked.

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, Mutex};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::manager::records_dir;

/// A finished match without its moves: what a list, a count or a rating chart needs.
#[derive(Default, Deserialize)]
#[serde(default)]
struct Line {
    t: Value,
    started_ms: Value,
    #[serde(rename = "match")]
    id: Value,
    kind: Value,
    opponent: Value,
    opponent_name: Value,
    opponent_rating: Value,
    opponent_photo: Value,
    status: Value,
    result: Value,
    mine: Value,
    theirs: Value,
    diff: Value,
    finish_reason: Value,
    my_rating: Value,
    my_rating_before: Value,
    legs: Vec<LegLine>,
    record: RecordLine,
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct LegLine {
    black: Value,
    discs: Value,
    result_discs: Value,
    moves: Option<String>,
}

/// What [`crate::settled_by_record`] reads of the site's record.
#[derive(Default, Deserialize)]
#[serde(default)]
struct RecordLine {
    kind: Value,
    result: Value,
    discs: Value,
    finish_reason: Value,
    opponent: OpponentLine,
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct OpponentLine {
    name: Value,
}

fn slim(l: Line) -> Value {
    let legs: Vec<Value> = l
        .legs
        .into_iter()
        .map(|g| {
            let discs = if g.result_discs.is_null() { g.discs } else { g.result_discs };
            json!({ "black": g.black, "discs": discs, "kept": g.moves.is_some_and(|m| !m.is_empty()) })
        })
        .collect();
    let mut v = crate::settled_by_record(json!({
        "t": l.t, "started_ms": l.started_ms, "match": l.id, "kind": l.kind, "opponent": l.opponent,
        "opponent_name": l.opponent_name, "opponent_rating": l.opponent_rating,
        "opponent_photo": l.opponent_photo, "status": l.status, "result": l.result,
        "mine": l.mine, "theirs": l.theirs, "diff": l.diff, "finish_reason": l.finish_reason,
        "my_rating": l.my_rating, "my_rating_before": l.my_rating_before, "legs": legs,
        "record": {
            "kind": l.record.kind, "result": l.record.result, "discs": l.record.discs,
            "finish_reason": l.record.finish_reason, "opponent": { "name": l.record.opponent.name },
        },
    }));
    if let Some(m) = v.as_object_mut() {
        m.remove("record");
        m.retain(|_, x| !x.is_null());
    }
    v
}

#[derive(Default)]
struct Index {
    /// Bytes of the file read so far, up to the end of its last whole line.
    read: u64,
    rows: Vec<Value>,
    /// Where each row's line starts and how long it is.
    at: Vec<(u64, usize)>,
}

impl Index {
    fn catch_up(&mut self, path: &Path) {
        let Ok(mut f) = std::fs::File::open(path) else {
            *self = Index::default();
            return;
        };
        let len = f.metadata().map_or(0, |m| m.len());
        if len < self.read {
            *self = Index::default();
        }
        if len == self.read || f.seek(SeekFrom::Start(self.read)).is_err() {
            return;
        }
        let mut r = BufReader::with_capacity(1 << 20, f);
        let mut buf = Vec::new();
        loop {
            buf.clear();
            match r.read_until(b'\n', &mut buf) {
                Ok(0) | Err(_) => break,
                // A line still being written; read it whole next time.
                Ok(_) if buf.last() != Some(&b'\n') => break,
                Ok(n) => {
                    let start = self.read;
                    self.read += n as u64;
                    if let Ok(l) = serde_json::from_slice::<Line>(&buf) {
                        self.rows.push(slim(l));
                        self.at.push((start, n));
                    }
                }
            }
        }
    }
}

static INDEX: LazyLock<Mutex<HashMap<i64, Arc<Mutex<Index>>>>> = LazyLock::new(Default::default);

fn path_of(id: i64) -> PathBuf {
    records_dir(id).join("results.jsonl")
}

fn with_index<T>(id: i64, f: impl FnOnce(&Index) -> T) -> T {
    let one = INDEX.lock().unwrap().entry(id).or_default().clone();
    let mut ix = one.lock().unwrap();
    ix.catch_up(&path_of(id));
    f(&ix)
}

/// Reads a bot's results ahead of the screens asking for them.
pub fn warm(id: i64) {
    with_index(id, |_| ());
}

/// What the results screen asks for: matches since `since` (ms), against `opp` (a key from
/// [`View::opps`]) if given, one page of them newest first, and at most `points` on the chart.
#[derive(Deserialize)]
pub struct Query {
    pub since: i64,
    pub opp: Option<String>,
    pub page: usize,
    pub per_page: usize,
    pub points: usize,
}

#[derive(Serialize)]
pub struct Opp {
    pub key: String,
    pub name: Option<String>,
    pub human: bool,
    pub id: i64,
    pub count: usize,
}

/// A point on the rating chart: `i` counts the rated matches in view, oldest first; `r` is its
/// match, for the point's label.
#[derive(Serialize)]
pub struct Point {
    pub i: usize,
    pub rating: f64,
    pub r: Value,
}

/// The results screen's matches in numbers, with only what it draws: one page and a chart's worth of points.
#[derive(Serialize, Default)]
pub struct View {
    /// Every finished match kept, whatever the filters.
    pub kept: usize,
    /// Those the filters let through.
    pub count: usize,
    pub win: usize,
    pub loss: usize,
    pub draw: usize,
    pub avg: Option<f64>,
    pub best: Option<f64>,
    pub first: Option<f64>,
    pub last: Option<f64>,
    pub rated: usize,
    pub points: Vec<Point>,
    /// The page, newest first; each row carries `rated_i`, its place among the rated matches.
    pub rows: Vec<Value>,
    pub opps: Vec<Opp>,
}

fn rating_of(r: &Value) -> Option<f64> {
    let v = &r["my_rating"];
    v.as_f64().or_else(|| v.as_str()?.parse().ok())
}

fn outcome(r: &Value) -> &'static str {
    match r["result"].as_str() {
        Some("win") => "win",
        Some("loss") => "loss",
        Some("draw") => "draw",
        _ => match r["diff"].as_f64().unwrap_or(0.0) {
            d if d > 0.0 => "win",
            d if d < 0.0 => "loss",
            _ => "draw",
        },
    }
}

fn opp_key(r: &Value) -> String {
    match r["opponent_name"].as_str() {
        Some(n) if !n.is_empty() => n.to_string(),
        _ if r["kind"] == "human" || r["match"].as_i64().is_some_and(|m| m < 0) => "~human".into(),
        _ => format!("#{}", r["opponent"].as_i64().unwrap_or(0)),
    }
}

/// Which of `n` points a chart `limit` wide keeps: each stretch's lowest and highest, in order,
/// so a thinned line keeps its peaks.
fn thin(values: &[f64], limit: usize) -> Vec<usize> {
    let n = values.len();
    if n <= limit.max(2) {
        return (0..n).collect();
    }
    let buckets = (limit / 2).max(1);
    let mut out = Vec::with_capacity(limit + 2);
    for b in 0..buckets {
        let (lo, hi) = (
            b * n / buckets,
            ((b + 1) * n / buckets).max(b * n / buckets + 1),
        );
        let (mut a, mut z) = (lo, lo);
        for i in lo..hi {
            if values[i] < values[a] {
                a = i;
            }
            if values[i] > values[z] {
                z = i;
            }
        }
        out.push(a.min(z));
        if a != z {
            out.push(a.max(z));
        }
    }
    if out.last() != Some(&(n - 1)) {
        out.push(n - 1);
    }
    out
}

pub fn view(id: i64, q: &Query) -> View {
    with_index(id, |ix| {
        let in_period: Vec<&Value> = ix
            .rows
            .iter()
            .filter(|r| r["t"].as_i64().unwrap_or(0) >= q.since && r["result"] != "aborted")
            .collect();
        let mut by_opp: HashMap<String, Opp> = HashMap::new();
        for r in &in_period {
            let key = opp_key(r);
            by_opp
                .entry(key.clone())
                .or_insert_with(|| Opp {
                    key,
                    name: r["opponent_name"]
                        .as_str()
                        .filter(|n| !n.is_empty())
                        .map(str::to_string),
                    human: r["kind"] == "human" || r["match"].as_i64().is_some_and(|m| m < 0),
                    id: r["opponent"].as_i64().unwrap_or(0),
                    count: 0,
                })
                .count += 1;
        }
        let rows: Vec<&Value> = in_period
            .into_iter()
            .filter(|r| q.opp.as_deref().is_none_or(|o| opp_key(r) == o))
            .collect();
        let mut v = View {
            kept: ix.rows.len(),
            count: rows.len(),
            ..Default::default()
        };
        let mut diffs = 0.0;
        for r in &rows {
            diffs += r["diff"].as_f64().unwrap_or(0.0);
            match outcome(r) {
                "win" => v.win += 1,
                "loss" => v.loss += 1,
                _ => v.draw += 1,
            }
        }
        v.avg = (!rows.is_empty()).then_some(diffs / rows.len() as f64);
        let mut rated_at = vec![None; rows.len()];
        let mut rates = Vec::new();
        let mut rated_rows = Vec::new();
        for (k, r) in rows.iter().enumerate() {
            if let Some(x) = rating_of(r) {
                rated_at[k] = Some(rates.len());
                rates.push(x);
                rated_rows.push(*r);
            }
        }
        v.rated = rates.len();
        v.first = rates.first().copied();
        v.last = rates.last().copied();
        v.best = rates.iter().copied().reduce(f64::max);
        v.points = thin(&rates, q.points)
            .into_iter()
            .map(|i| Point {
                i,
                rating: rates[i],
                r: rated_rows[i].clone(),
            })
            .collect();
        let per = q.per_page.max(1);
        v.rows = (0..rows.len())
            .rev()
            .skip(q.page * per)
            .take(per)
            .map(|k| {
                let mut r = rows[k].clone();
                r["rated_i"] = json!(rated_at[k]);
                r
            })
            .collect();
        let mut opps: Vec<Opp> = by_opp.into_values().collect();
        opps.sort_by(|a, b| b.count.cmp(&a.count).then_with(|| a.key.cmp(&b.key)));
        v.opps = opps;
        v
    })
}

/// How many finished matches have been read, without waiting for a read under way.
pub fn known_count(id: i64) -> Option<usize> {
    let one = INDEX.lock().unwrap().get(&id)?.clone();
    let ix = one.try_lock().ok()?;
    Some(ix.rows.len())
}

/// The last `last` finished matches (all of them without it), oldest first, whole.
pub fn full(id: i64, last: Option<usize>) -> Vec<Value> {
    let at: Vec<(u64, usize)> = with_index(id, |ix| {
        let n = ix.at.len();
        ix.at[n.saturating_sub(last.unwrap_or(n))..].to_vec()
    });
    let Ok(f) = std::fs::File::open(path_of(id)) else {
        return Vec::new();
    };
    let Some(&(from, _)) = at.first() else {
        return Vec::new();
    };
    let mut r = BufReader::new(f);
    if r.seek(SeekFrom::Start(from)).is_err() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(at.len());
    let mut pos = from;
    for (start, len) in at {
        if start != pos && r.seek(SeekFrom::Start(start)).is_err() {
            break;
        }
        let mut buf = vec![0; len];
        if r.read_exact(&mut buf).is_err() {
            break;
        }
        pos = start + len as u64;
        if let Ok(v) = serde_json::from_slice::<Value>(&buf) {
            out.push(crate::settled_by_record(crate::manager::with_boards(v)));
        }
    }
    out
}

/// One finished match, whole.
pub fn one(id: i64, m: i64) -> Option<Value> {
    let (start, len) = with_index(id, |ix| {
        let i = ix
            .rows
            .iter()
            .rposition(|r| r["match"].as_i64() == Some(m))?;
        Some(ix.at[i])
    })?;
    let mut f = std::fs::File::open(path_of(id)).ok()?;
    f.seek(SeekFrom::Start(start)).ok()?;
    let mut buf = vec![0; len];
    f.read_exact(&mut buf).ok()?;
    let v = serde_json::from_slice::<Value>(&buf).ok()?;
    Some(crate::settled_by_record(crate::manager::with_boards(v)))
}

/// A bot's record in numbers, counted here so the screen is not sent every result to count.
#[derive(Clone, Default, Serialize)]
pub struct Tally {
    pub win: usize,
    pub loss: usize,
    pub draw: usize,
    /// The rating's change over the last 12 rated matches.
    pub recent: Option<f64>,
}

pub fn tally(id: i64) -> Tally {
    with_index(id, |ix| {
        let mut t = Tally::default();
        for r in ix.rows.iter().filter(|r| r["result"] != "aborted") {
            let diff = r["diff"].as_f64().unwrap_or(0.0);
            match r["result"].as_str() {
                Some("win") => t.win += 1,
                Some("loss") => t.loss += 1,
                Some("draw") => t.draw += 1,
                _ if diff > 0.0 => t.win += 1,
                _ if diff < 0.0 => t.loss += 1,
                _ => t.draw += 1,
            }
        }
        let rated: Vec<f64> = ix
            .rows
            .iter()
            .filter_map(|r| {
                let v = &r["my_rating"];
                v.as_f64().or_else(|| v.as_str()?.parse().ok())
            })
            .collect();
        if rated.len() > 12 {
            t.recent = Some(rated[rated.len() - 1] - rated[rated.len() - 13]);
        }
        t
    })
}

/// The whole lines in the last `bytes` of a file, last first.
pub(crate) fn tail_lines(path: &Path, bytes: u64) -> Vec<String> {
    let Ok(mut f) = std::fs::File::open(path) else {
        return Vec::new();
    };
    let len = f.metadata().map_or(0, |m| m.len());
    let from = len.saturating_sub(bytes);
    if f.seek(SeekFrom::Start(from)).is_err() {
        return Vec::new();
    }
    let mut buf = Vec::new();
    if f.read_to_end(&mut buf).is_err() {
        return Vec::new();
    }
    let text = String::from_utf8_lossy(&buf);
    let mut lines: Vec<&str> = text.lines().collect();
    if from > 0 && !lines.is_empty() {
        lines.remove(0);
    }
    lines.into_iter().rev().map(str::to_string).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_index_reads_only_what_was_added_and_keeps_where_each_line_is() {
        let dir = std::env::temp_dir().join(format!("kuroobi-records-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("results.jsonl");
        let line = |m: i64, result: &str| {
            json!({"t": m, "match": m, "result": result, "diff": 2, "my_rating": 1500.0 + m as f64,
                   "legs": [{"black": true, "discs": [33, 31], "moves": "f5d6", "evals": [[1, 2.0]]}],
                   "record": {"kind": "bot"}})
            .to_string()
                + "\n"
        };
        std::fs::write(&path, line(1, "win") + &line(2, "loss") + "{\"t\":3").unwrap();
        let mut ix = Index::default();
        ix.catch_up(&path);
        assert_eq!(ix.rows.len(), 2);
        assert_eq!(ix.rows[1]["legs"][0]["kept"], true);
        assert!(ix.rows[1]["legs"][0].get("evals").is_none());
        let first = line(1, "win").len() + line(2, "loss").len();
        assert_eq!(ix.read, first as u64);
        std::fs::write(&path, line(1, "win") + &line(2, "loss") + &line(3, "draw")).unwrap();
        ix.catch_up(&path);
        assert_eq!(ix.rows.len(), 3);
        assert_eq!(ix.rows[2]["result"], "draw");
        assert_eq!(ix.at[2], (first as u64, line(3, "draw").len()));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn thinning_keeps_each_stretchs_peaks_and_the_last_point() {
        let v: Vec<f64> = (0..100)
            .map(|i| if i == 37 { 9.0 } else { (i % 5) as f64 })
            .collect();
        let kept = thin(&v, 20);
        assert!(kept.len() <= 22);
        assert!(kept.contains(&37));
        assert_eq!(kept.last(), Some(&99));
        assert!(kept.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(thin(&v[..10], 20), (0..10).collect::<Vec<_>>());
    }

    #[test]
    fn tail_lines_drops_the_cut_line_and_reads_from_the_end() {
        let dir = std::env::temp_dir().join(format!("kuroobi-tail-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("games.jsonl");
        std::fs::write(&path, "aaaa\nbb\ncc\n").unwrap();
        assert_eq!(tail_lines(&path, 7), vec!["cc", "bb"]);
        assert_eq!(tail_lines(&path, 100), vec!["cc", "bb", "aaaa"]);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
