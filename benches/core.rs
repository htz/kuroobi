//! Core-operation benchmarks: bitboard primitives, perft and the endgame solver.

use criterion::{black_box, criterion_group, criterion_main, Criterion, Throughput};

use kuroobi::{bitboard, Board, EndSolverMode, Position, Solver};

#[path = "../tests/common/mod.rs"]
mod common;
use common::{perft, position_with_empties};

fn bench_primitives(c: &mut Criterion) {
    let mid = position_with_empties(30, 3);

    c.bench_function("mobility", |b| {
        b.iter(|| {
            bitboard::mobility(
                black_box(mid.player_bb()),
                black_box(mid.opponent_bb()),
                black_box(mid.empty()),
            )
        })
    });

    let first_move = Position::from_index(mid.movable().trailing_zeros()).unwrap();
    c.bench_function("flippable", |b| {
        b.iter(|| {
            bitboard::flippable(
                black_box(mid.player_bb()),
                black_box(mid.opponent_bb()),
                black_box(first_move.to_bit()),
            )
        })
    });

    c.bench_function("make_move", |b| {
        b.iter(|| {
            let mut board = black_box(mid);
            board.make_move_bits(black_box(first_move))
        })
    });

    c.bench_function("rotate_90", |b| {
        b.iter(|| bitboard::rotate_90(black_box(mid.black)))
    });
}

fn bench_perft(c: &mut Criterion) {
    let board = Board::new();
    c.bench_function("perft_5", |b| b.iter(|| perft(black_box(&board), 5)));
}

fn bench_solver(c: &mut Criterion) {
    let board = position_with_empties(14, 42);
    c.bench_function("solve_perfect_14_empties", |b| {
        let mut solver = Solver::new(18);
        b.iter(|| {
            solver.clear_tables();
            solver.solve(EndSolverMode::Perfect, black_box(&board))
        })
    });
}

fn bench_solver_nps(c: &mut Criterion) {
    let mut group = c.benchmark_group("solver_nps");
    group.sample_size(10);
    for empties in [14u8, 16, 18] {
        let board = position_with_empties(empties, 42);
        let mut solver = Solver::new(18);
        let nodes = solver.solve(EndSolverMode::Perfect, &board).nodes;
        group.throughput(Throughput::Elements(nodes));
        group.bench_function(format!("empties_{empties}"), |b| {
            b.iter(|| {
                solver.clear_tables();
                solver.solve(EndSolverMode::Perfect, black_box(&board))
            })
        });
    }
    group.finish();
}

criterion_group!(
    benches,
    bench_primitives,
    bench_perft,
    bench_solver,
    bench_solver_nps
);
criterion_main!(benches);
