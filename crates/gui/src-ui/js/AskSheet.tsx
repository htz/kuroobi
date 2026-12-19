import React, { useEffect, useMemo, useState, useSyncExternalStore } from 'react';
import { ggsApi, type UnfitView } from './api';
import type { GgsSnapshot, StandbyCfg, UserRow } from './types';
import { clockSpec, DEFAULT_EXT, gtypeChoices, gtypeLabel, onlineRows, parseClockSpec, presence, ratingOf } from './ggs';
import { AskClockPick } from './ClockPick';
import { t, tErr } from './i18n';
import { Modal, Overlay, SearchList } from './components/layout';
import { Button, Segmented, Select, TextField, Toggle } from './components/primitives';

/** What the sheet opens with. Every field is optional: the rest comes from the last request. */
interface AskInit {
  opponent?: string;
  gtype?: string;
  time?: string;
  rated?: boolean;
  repeat?: boolean;
}

// The sheet is opened from many screens (lobby, players, results, chat, the status bar), so it
// lives outside them: a tiny store that App renders from.
let current: AskInit | null = null;
const subs = new Set<() => void>();
const emit = () => subs.forEach((f) => f());
export const askSheet = {
  open(init: AskInit = {}) { current = init; emit(); },
  close() { current = null; emit(); },
};
export function useAskSheet(): AskInit | null {
  return useSyncExternalStore(
    (f) => { subs.add(f); return () => subs.delete(f); },
    () => current,
  );
}

// The last request, so the sheet opens as it was left.
const LAST_KEY = 'kuroobi.ask.last';
type Last = { gtype: string; time: string; rated: boolean };
const readLast = (): Last => {
  try {
    const v = JSON.parse(localStorage.getItem(LAST_KEY) ?? '');
    if (v && typeof v.gtype === 'string') return v as Last;
  } catch { /* nothing saved yet */ }
  return { gtype: 's8r14', time: '00:05:00', rated: true };
};
const writeLast = (v: Last) => {
  try { localStorage.setItem(LAST_KEY, JSON.stringify(v)); } catch { /* storage off */ }
};

/** A registered account has a name and an email on the server; rated games need one. */
export function registered(snap: GgsSnapshot): boolean {
  const f = snap.fingers[snap.login];
  if (!f) return true;
  return f.fields.some(([k, v]) => k.toLowerCase().startsWith('email') && v.trim() !== '' && v.trim() !== '-');
}

export function AskSheet({ snap, init }: { snap: GgsSnapshot; init: AskInit }) {
  const sb = snap.standby;
  const running = sb.enabled;
  const last = useMemo(() => readLast(), []);
  const [opp, setOpp] = useState(init.opponent ?? (init.repeat && running ? sb.opponent : ''));
  const [gtype, setGtype] = useState(init.gtype ?? (init.repeat && running ? sb.gtype : last.gtype));
  // A clock with an increment cannot be set here, so such a one starts from the default.
  const initClock = parseClockSpec(init.time ?? (init.repeat && running ? sb.time : last.time)) ?? { main: 300, ext: DEFAULT_EXT };
  const [clock, setClock] = useState(initClock);
  const time = clockSpec(clock.main, clock.ext);
  const reg = registered(snap);
  const [rated, setRated] = useState(reg && (init.rated ?? last.rated));
  const [repeat, setRepeat] = useState(!!init.repeat);
  const [maxGames, setMaxGames] = useState(String(running ? sb.max_games : sb.max_games || 20));
  const [interval, setInterval] = useState(String(sb.interval_secs || 20));
  const [autoAccept, setAutoAccept] = useState(sb.auto_accept);
  const [query, setQuery] = useState('');
  const [err, setErr] = useState('');
  const close = () => askSheet.close();

  const random = gtype.includes('r');
  const people = onlineRows(snap)
    .filter((u) => u.name !== snap.login)
    .filter((u) => !query || u.name.toLowerCase().includes(query.toLowerCase()))
    // While searching, the name typed in full comes first, then names that start with it.
    .sort((a, b) => matchRank(a.name, query) - matchRank(b.name, query)
      || Number(ratingOf(b, random) || 0) - Number(ratingOf(a, random) || 0));
  const stored = opp ? snap.stored.find((x) => x.opp === opp) : undefined;
  const oppRow = opp ? onlineRows(snap).find((u) => u.name === opp) : undefined;
  const stateOf = (u: UserRow) => {
    const p = presence(snap, u.name);
    return p === 'playing' ? { label: t('ask.state_playing'), color: 'var(--ok)' }
      : u.open === '-' ? { label: t('ask.state_closed'), color: 'var(--sub)' }
      : { label: t('ask.state_open'), color: 'var(--accent)' };
  };

  const asOpt = (u: UserRow): Opt => {
    const s = stateOf(u);
    return { name: u.name, rate: ratingOf(u, random), state: s.label, stateColor: s.color };
  };

  // The opponent's decline formula, checked here so a request it would refuse is never sent.
  useEffect(() => { if (opp) ggsApi.finger(opp).catch(() => {}); }, [opp]);
  const decline = opp ? snap.fingers[opp]?.fields.find(([k]) => k === 'decline')?.[1] ?? '' : '';
  const key = [opp, gtype, time, rated, decline].join('|');
  const [unfit, setUnfit] = useState<{ key: string; view: UnfitView | null }>({ key: '', view: null });
  const [unfitOpen, setUnfitOpen] = useState(false);
  useEffect(() => {
    if (!opp) return;
    let alive = true;
    ggsApi.unfit(gtype, time, opp, rated)
      .then((view) => { if (alive) setUnfit({ key, view }); })
      .catch(() => {});
    return () => { alive = false; };
  }, [key, opp, gtype, time, rated]);
  const unfitView = opp && unfit.key === key ? unfit.view : null;
  // Folded, only the lines that hold show; a group that does not hold hides with its lines.
  const unfitRows: UnfitView['rows'] = [];
  let unfitHidden = 0;
  let below = -1;
  for (const r of unfitView?.rows ?? []) {
    if (below >= 0 && r.depth > below) { if (unfitOpen) unfitRows.push(r); continue; }
    below = -1;
    if (!r.hit) {
      unfitHidden++;
      if (r.group !== null) below = r.depth;
      if (!unfitOpen) continue;
    }
    unfitRows.push(r);
  }

  const go = async () => {
    setErr('');
    writeLast({ gtype, time, rated });
    try {
      if (repeat) {
        const cfg: StandbyCfg = {
          ...sb, enabled: true, opponent: opp, gtype, time, rated,
          max_games: Math.max(0, Math.floor(Number(maxGames) || 0)),
          interval_secs: Math.max(0, Math.floor(Number(interval) || 0)),
          auto_accept: autoAccept,
        };
        await ggsApi.setStandby(cfg);
      } else {
        await ggsApi.ask(gtype, time, opp, rated);
      }
      close();
    } catch (e) { setErr(tErr(e)); }
  };
  const stop = async () => {
    try { await ggsApi.setStandby({ ...sb, enabled: false }); close(); } catch (e) { setErr(tErr(e)); }
  };

  const label = (s: string) => (
    <span style={{ lineHeight: 'var(--h-ctrl)', fontSize: 'var(--fs-5)', color: 'var(--sub)' }}>{s}</span>
  );
  return (
    <Overlay onClose={close}>
      <Modal title={t('ask.title')} width="var(--w-modal-wide)" onClose={close} scroll
             actions={<>
               <span style={{ flex: 1, minWidth: 0, fontSize: 'var(--fs-6)', lineHeight: 1.35, color: 'var(--bad)' }}>{err}</span>
               {running && repeat && (
                 <Button size="field" variant="danger" onClick={() => void stop()}>{t('ask.stop')}</Button>
               )}
               <Button size="field" variant="ghost" onClick={close}>{t('dialog.cancel')}</Button>
               <Button size="field" variant="primary" disabled={(repeat && !opp) || unfitView !== null} onClick={() => void go()}>
                 {repeat ? (running ? t('ask.apply_repeat') : t('ask.start_repeat')) : t('ask.go')}
               </Button>
             </>}>
        <div style={{ display: 'grid', gridTemplateColumns: 'var(--w-label-sm) minmax(0, 1fr)', columnGap: 'var(--sp-3)',
                      rowGap: 'var(--sp-3)', alignItems: 'start' }}>
          {label(t('ask.opponent'))}
          <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--sp-2)', minWidth: 0 }}>
            <OppPicker value={opp} onPick={setOpp} query={query} onQuery={setQuery}
                       picked={oppRow ? asOpt(oppRow) : { name: opp || (repeat ? t('ask.pick_opponent') : t('ask.anyone')), rate: '', state: '' }}
                       note={!people.length && query ? t('ggs.users.nobody') : undefined}
                       items={[
                         ...(repeat ? [] : [{ key: '', name: t('ask.anyone'), rate: '', state: '' }]),
                         ...people.map((u) => ({ key: u.name, ...asOpt(u) })),
                       ]} />
            {repeat && !opp && (
              <span style={{ fontSize: 'var(--fs-6)', color: 'var(--gold)' }}>{t('ask.need_opponent')}</span>
            )}
            {stored && (
              <div style={{ display: 'flex', flexDirection: 'column', lineHeight: 1.35, padding: 'var(--sp-2) var(--sp-3)',
                            borderRadius: 'var(--r-1)', background: 'var(--card)', boxShadow: 'inset 2px 0 0 var(--gold)' }}>
                <span style={{ fontSize: 'var(--fs-5)', fontWeight: 600 }}>{t('ask.stored', { name: opp })}</span>
                <span style={{ fontSize: 'var(--fs-6)', color: 'var(--sub)' }}>
                  {gtypeLabel(stored.gtype)} · {t('ask.stored_where')}
                </span>
              </div>
            )}
            {unfitView && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--sp-1)', lineHeight: 1.35, padding: 'var(--sp-2) var(--sp-3)',
                            borderRadius: 'var(--r-1)', background: 'var(--card)', boxShadow: 'inset 2px 0 0 var(--bad)' }}>
                <span style={{ fontSize: 'var(--fs-5)', fontWeight: 600 }}>{t('ask.unfit', { name: opp })}</span>
                <span style={{ fontSize: 'var(--fs-6)', color: 'var(--sub)' }}>{t(`ask.unfit_lead_${unfitView.top}`)}</span>
                {/* Indent stops at four levels, long words wrap, and a long list scrolls inside the card. */}
                <div className="k-scroll" style={{ maxHeight: 240, display: 'flex', flexDirection: 'column', gap: 'var(--sp-1)' }}>
                  {unfitRows.map((r, i) => (
                    <span key={i} style={{ flex: 'none', display: 'flex', alignItems: 'baseline', gap: 'var(--sp-2)', paddingLeft: Math.min(r.depth, 4) * 16,
                                           fontSize: 'var(--fs-6)', color: r.hit ? 'var(--text)' : 'var(--sub)', fontWeight: r.group !== null ? 600 : 400 }}>
                      <span aria-hidden="true" style={{ width: 10, flex: 'none', textAlign: 'center', color: r.hit ? 'var(--bad)' : 'var(--sub)' }}>
                        {r.hit ? '✕' : '·'}
                      </span>
                      <span style={{ minWidth: 0, overflowWrap: 'anywhere' }}>{r.group === null ? r.text : t(r.group ? 'ask.unfit_any' : 'ask.unfit_all')}</span>
                    </span>
                  ))}
                </div>
                {unfitHidden > 0 && (
                  <button type="button" className="k-press" onClick={() => setUnfitOpen(!unfitOpen)}
                          style={{ alignSelf: 'flex-start', display: 'flex', alignItems: 'center', gap: 'var(--sp-1)', height: 'var(--h-chip)',
                                   padding: 0, border: 0, background: 'transparent', font: 'inherit', fontSize: 'var(--fs-6)', color: 'var(--accent)' }}>
                    {unfitOpen ? `▾ ${t('ask.unfit_fold')}` : `▸ ${t('ask.unfit_more', { n: unfitHidden })}`}
                  </button>
                )}
              </div>
            )}
          </div>

          {label(t('ggs.field.format'))}
          <Select value={gtype} onChange={setGtype} options={gtypeChoices()} />

          {label(t('ggs.field.time_control'))}
          {/* The main time and extension go as a pair, as tournaments set them. No increment: KUROOBI's time plan does not use one. */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--sp-2)' }}>
            <AskClockPick value={clock} onChange={setClock} style={{ fontSize: 'var(--fs-5)', color: 'var(--sub)' }} />
          </div>

          {label(t('ggs.rated'))}
          <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--sp-1)' }}>
            <span style={{ display: 'flex', alignItems: 'center', height: 'var(--h-ctrl)', opacity: reg ? 1 : 0.4 }}>
              <Toggle checked={rated} onChange={(v) => reg && setRated(v)} />
            </span>
            {!reg && <span style={{ fontSize: 'var(--fs-6)', color: 'var(--sub)' }}>{t('ask.unregistered')}</span>}
          </div>

          {label(t('ask.times'))}
          <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--sp-2)' }}>
            <div style={{ display: 'flex' }}>
              <Segmented value={repeat ? 'n' : '1'} onChange={(v) => setRepeat(v === 'n')}
                         options={[{ value: '1', label: t('ask.once') }, { value: 'n', label: t('ask.repeat') }]} />
            </div>
            {repeat && <>
              <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--sp-2)', fontSize: 'var(--fs-5)',
                            color: 'var(--sub)', whiteSpace: 'nowrap' }}>
                <TextField value={maxGames} onChange={setMaxGames} numeric align="right" width={56} />
                <span>{t('ask.games_until')}</span>
                <TextField value={interval} onChange={setInterval} numeric align="right" width={48} />
                <span>{t('ask.interval')}</span>
              </div>
              <span style={{ fontSize: 'var(--fs-6)', color: 'var(--sub)' }}>{t('ask.zero_unlimited')}</span>
              <span style={{ display: 'flex', alignItems: 'center', height: 'var(--h-ctrl)' }}>
                <Toggle checked={autoAccept} onChange={setAutoAccept} label={t('ask.auto_accept')} />
              </span>
            </>}
          </div>
        </div>
      </Modal>
    </Overlay>
  );
}

function matchRank(name: string, query: string): number {
  if (!query) return 0;
  const n = name.toLowerCase(), q = query.toLowerCase();
  return n === q ? 0 : n.startsWith(q) ? 1 : 2;
}

type Opt = { name: string; rate: string; state: string; stateColor?: string };

/** The opponent field: shut, it shows who is picked with their rating and state; open, everyone who is there to ask. */
function OppPicker({ picked, value, query, onQuery, items, onPick, note }: {
  picked: Opt; value: string;
  query: string; onQuery: (v: string) => void;
  items: ({ key: string } & Opt)[];
  onPick: (key: string) => void;
  note?: string;
}) {
  // Enter picks the best-matching player while searching; otherwise who is picked now.
  const start = Math.max(0, items.findIndex((o) => (query ? o.key !== '' : o.key === value)));
  const small: React.CSSProperties = { fontSize: 'var(--fs-6)', color: 'var(--sub)' };
  return (
    <SearchList query={query} onQuery={onQuery} placeholder={t('ask.search')} start={start} onPick={onPick} note={note}
                rows={items.map((o) => ({ key: o.key, on: o.key === value, cells: <>
                  <span style={{ flex: 1, minWidth: 0, overflow: 'hidden', textOverflow: 'ellipsis' }}>{o.name}</span>
                  <span style={{ ...small, width: 64, textAlign: 'right' }}>{o.rate}</span>
                  <span style={{ ...small, width: 56, textAlign: 'right', color: o.stateColor ?? 'var(--sub)' }}>{o.state}</span>
                </> }))}
                faceStyle={{
                  width: '100%', height: 'var(--h-field)', padding: '0 var(--sp-3)', borderRadius: 'var(--r-3)',
                  background: 'var(--bg)',
                  display: 'flex', alignItems: 'center', gap: 'var(--sp-2)', fontSize: 'var(--fs-5)',
                  color: 'var(--text)', whiteSpace: 'nowrap',
                }}
                face={<>
                  <span style={{ flex: 1, minWidth: 0, overflow: 'hidden', textOverflow: 'ellipsis', fontWeight: 600 }}>{picked.name}</span>
                  {picked.rate && <span style={small}>{picked.rate}</span>}
                  {picked.state && <span style={{ ...small, color: picked.stateColor ?? 'var(--sub)' }}>{picked.state}</span>}
                  <span style={{ color: 'var(--sub)', flex: 'none' }}>▾</span>
                </>} />
  );
}
