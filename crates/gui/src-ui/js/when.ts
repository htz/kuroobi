// The ways a moment is written on screen. Times are epoch seconds; one shape per purpose, so
// the same moment reads the same on every screen.
import { t } from './i18n';

const p2 = (n: number) => String(n).padStart(2, '0');
const at = (secs: number) => new Date(secs * 1000);
const dayStart = (d: Date) => new Date(d.getFullYear(), d.getMonth(), d.getDate()).getTime();

/** "21:15" */
export const clock = (secs: number): string => { const d = at(secs); return `${p2(d.getHours())}:${p2(d.getMinutes())}`; };

/** "10/26" */
export const day = (secs: number): string => { const d = at(secs); return `${d.getMonth() + 1}/${p2(d.getDate())}`; };

/** A list's date column: the time for today, the day before that. */
export const whenShort = (secs: number): string =>
  !secs ? '' : dayStart(at(secs)) === dayStart(new Date()) ? clock(secs) : day(secs);

/** "10/26 21:15", for a detail line. */
export const whenFull = (secs: number): string => (!secs ? '' : `${day(secs)} ${clock(secs)}`);

/** A conversation list: the time for today, "Yesterday", then the day. */
export const whenChat = (secs: number): string => {
  const ago = Math.round((dayStart(new Date()) - dayStart(at(secs))) / 86400000);
  return ago <= 0 ? clock(secs) : ago === 1 ? t('chat.yesterday') : day(secs);
};

const MONTHS = ['jan', 'feb', 'mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec'];

/**
 * A moment GGS writes as text ("27 Oct 2026 00:42:41", or "2026-10-27 00:42:41"), in epoch
 * seconds; 0 when it cannot be read. The time is taken as written, in this machine's zone.
 */
export const secsOfText = (text: string): number => {
  const hms = /(\d{1,2}):(\d{2})(?::(\d{2}))?/.exec(text);
  const [h, mi, s] = hms ? [Number(hms[1]), Number(hms[2]), Number(hms[3] ?? 0)] : [0, 0, 0];
  const iso = /(\d{4})[-/](\d{1,2})[-/](\d{1,2})/.exec(text);
  if (iso) return new Date(Number(iso[1]), Number(iso[2]) - 1, Number(iso[3]), h, mi, s).getTime() / 1000;
  const ggs = /(\d{1,2}) ([A-Za-z]{3}) (\d{4})/.exec(text);
  const mon = ggs ? MONTHS.indexOf(ggs[2].toLowerCase()) : -1;
  return mon >= 0 ? new Date(Number(ggs![3]), mon, Number(ggs![1]), h, mi, s).getTime() / 1000 : 0;
};

// Hours east of UTC for the zones GGS servers write after a record's date.
const ZONES: Record<string, number> = {
  UTC: 0, GMT: 0, WET: 0, WEST: 1, CET: 1, CEST: 2, EET: 2, EEST: 3, JST: 9,
  EST: -5, EDT: -4, CST: -6, CDT: -5, MST: -7, MDT: -6, PST: -8, PDT: -7,
};

/**
 * A moment written as a date and time ("2026.07.30_17:36:36.MDT" in a GGS record, "2026-07-30 17:36:36 GMT"
 * as this app writes one, "2026-07-30T17:36:36Z" or with an offset) in epoch seconds; 0 when it cannot be
 * read. Without a zone, or with one it does not know, the time is taken as this machine's.
 */
export const secsOfDt = (dt: string): number => {
  const m = /(\d{4})[.\-/](\d{1,2})[.\-/](\d{1,2})[_ T](\d{1,2}):(\d{2})(?::(\d{2}))?(?:\.\d+)?(?:\s*(Z|[+-]\d{2}:?\d{2})|[. ]([A-Za-z]+))?/.exec(dt);
  if (!m) return 0;
  const [y, mo, d, h, mi, s] = m.slice(1, 7).map((v) => Number(v ?? 0));
  const off = m[7] ? (m[7] === 'Z' ? 0 : (m[7][0] === '-' ? -1 : 1) * (Number(m[7].slice(1, 3)) + Number(m[7].slice(-2)) / 60))
    : m[8] ? ZONES[m[8].toUpperCase()] : undefined;
  return off == null
    ? new Date(y, mo - 1, d, h, mi, s).getTime() / 1000
    : Date.UTC(y, mo - 1, d, h, mi, s) / 1000 - off * 3600;
};
