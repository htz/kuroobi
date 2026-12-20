import { fsApi, onFsSnapshot } from './api';
import type { Cell } from './components/board';
import { minSec } from './ggs';
import { t } from './i18n';
import { useSnapshot } from './snapshot';
import type { FsBotRow, FsResult, FsTables, FsSnapshot } from './types';
import { sumBoards, type TrendPoint } from './ggsui';

const useLive = () => useSnapshot('FlipSight', onFsSnapshot, fsApi.snapshot);
export const useFs = __DEVELOPER__ ? useLive : (): FsSnapshot | null => null;

/** The board component's order (file * 8 + rank) from the site's (a1 = 0, b1 = 1, ...). */
export const boardIndex = (i: number): number => (i % 8) * 8 + Math.floor(i / 8);

export function boardCells(cells: number[]): Cell[] {
  const out: Cell[] = new Array(64).fill(0);
  cells.forEach((c, i) => { out[boardIndex(i)] = (c === 1 || c === 2 ? c : 0) as Cell; });
  return out;
}

/** Matches at once a bot takes: its own cap here, else the site's setting (2 when not known). */
export const matchesOf = (b: FsBotRow): number => Math.max(1, b.cap ?? b.max_games ?? 2);

/** Threads a bot can take at once: its threads are per game (as FlipSight counts them), and a
 * match plays its two games at once. */
export const threadsOf = (b: FsBotRow): number => b.threads * 2 * matchesOf(b);

/** One game's table bytes at `bits`: midgame (the clock search's on a clock, the midgame
 * search's at a level) and endgame (the solver's). */
export const midBytes = (tb: FsTables, bits: number): number => 2 ** bits * tb.entry[0];
export const endBytes = (tb: FsTables, bits: number): number => 2 ** bits * tb.entry[1];

/** A bot's midgame and endgame bits: its own, else the app's. */
const hashOf = (tb: FsTables, b: FsBotRow): [number, number] => [b.hash[0] ?? tb.app[0], b.hash[1] ?? tb.app[1]];

/** One game's tables of a bot, in bytes; a match plays its two games at once, each with its own. */
export const tablesOf = (tb: FsTables, b: FsBotRow): number => {
  const [mid, end] = hashOf(tb, b);
  return midBytes(tb, mid) + endBytes(tb, end);
};

export const sizeText = (bytes: number): string =>
  bytes >= 2 ** 30 ? `${+(bytes / 2 ** 30).toFixed(1)} ${t('unit.gb')}` : `${Math.round(bytes / 2 ** 20)} ${t('unit.mb')}`;

export const liveConn = (c: FsBotRow['conn']) => c === 'online' || c === 'connecting' || c === 'draining' || c === 'retrying';

export const clockText = (ms: number): string => minSec(Math.max(0, Math.ceil(ms / 1000)));

export const legDiff = (l: FsResult['legs'][number]): number | null => {
  const d = l.result_discs ?? l.discs;
  if (!d || d.length < 2) return null;
  return l.black ? d[0] - d[1] : d[1] - d[0];
};

type Leg = { evals?: [number, number, (number | null)?][]; opp_secs?: [number, number][]; opp_evals?: [number, number][]; moves?: string | null };

/** One game's line as GGS draws its own games: both sides' values, seen from our side, and thinking times by move number. */
function legTrend(l: Leg): TrendPoint[] {
  const at = new Map<number, TrendPoint>();
  const point = (x: number) => at.get(x) ?? at.set(x, { x, mine: null, opp: null, mySecs: null, oppSecs: null }).get(x)!;
  for (const [x, v, secs] of l.evals ?? []) Object.assign(point(x), { mine: v, mySecs: secs ?? null });
  for (const [x, secs] of l.opp_secs ?? []) point(x).oppSecs = secs;
  for (const [x, v] of l.opp_evals ?? []) point(x).opp = -v;
  return [...at.values()].sort((a, b) => a.x - b.x);
}

/** A match's two games summed as a GGS synchro pair (same position, colours swapped). */
export const trendOf = (legs: Leg[]): TrendPoint[] => sumBoards(legs.map(legTrend));

export const movesOf = (l: Leg): string[] => (l.moves ?? '').match(/[a-h][1-8]/g) ?? [];

export const pliesOf = (legs: Leg[]): number => Math.max(60, ...legs.map((l) => movesOf(l).length));
