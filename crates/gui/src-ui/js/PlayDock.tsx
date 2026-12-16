import { keys } from './platform';
import { useState } from 'react';
import { Button, Segmented, Select, Toggle } from './components/primitives';
import { bookTolOptions } from './bookTol';
import { Dock, KeyValue, Note, Section } from './components/layout';
import { KifuTable } from './components/data';
import { Strength, presetOf } from './components/strength';
import { clockChoices, fmtSecs, MIN_CLOCK } from './ggs';
import { ClockPick } from './ClockPick';
import type { Prefs } from './prefs';
import type { Move } from './components/data';
import type { Game } from './state';
import { t } from './i18n';

/**
 * The right panel of play and study, one page: the strength on top (study: the analysis settings),
 * the record below. Learning lives in the engine settings.
 */
export function PlayDock({
  g, prefs, setClockSecs, setBookTol, open, onLoad, onExport, onEdit, editOff, study, moves,
}: {
  g: Game;
  prefs: Prefs;
  setClockSecs: (secs: number) => void;
  setBookTol: (discs: number) => void;
  open: boolean;
  onLoad: () => void;
  onExport: () => void;
  onEdit: () => void;
  editOff: boolean;
  study: boolean;
  moves: Move[];
}) {
  return (
    <Dock tabs={[{ id: 'main', label: '' }]} active="main" open={open} scroll={false}>
      <div style={{ flex: 'none', paddingTop: 'var(--sp-3)', borderBottom: '1px solid var(--border)' }}>
        <Section title={study ? t('dock.strength.analysis_title') : t('dock.strength.title')}>
          {study ? <LevelOnly g={g} /> : <LevelOrClock g={g} prefs={prefs} setClockSecs={setClockSecs} />}
          {/* The same row as every switch: words on the left, the switch on the right. */}
          <Toggle checked={g.useBook} disabled={!g.hasBook} onChange={g.setUseBook} label={t('dock.book.label')} />
          {!g.hasBook && <Note>{t('dock.book.missing')}</Note>}
          {g.hasBook && (
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 'var(--sp-3)',
                          fontSize: 'var(--fs-5)' }}>
              <span>{t('dock.book.tolerance')}</span>
              <Select width="var(--w-select-sm)" value={String(prefs.bookTolLocal)} options={bookTolOptions(prefs.bookTolLocal)}
                      onChange={(v) => setBookTol(+v)} title={t('dock.book.tolerance')} />
            </div>
          )}
        </Section>
      </div>
      <div style={{ flex: 1, minHeight: 0, display: 'flex', flexDirection: 'column' }}>
        <KifuTable moves={moves} current={g.view?.cursor}
                   onSelect={(n) => void g.jumpTo(n)} />
      </div>
      <div style={{
        flex: 'none', display: 'flex', gap: 'var(--sp-2)',
        padding: 'var(--sp-2) var(--sp-3)', borderTop: '1px solid var(--border-weak)',
      }}>
        <Button title={keys('⌘O')} onClick={onLoad}>{t('dock.record.load')}</Button>
        <Button title={keys('⌘E')} disabled={editOff} onClick={onEdit}>{t('dock.record.edit')}</Button>
        <Button title={keys('⌘S')} onClick={onExport}>{t('dock.record.export')}</Button>
      </div>
    </Dock>
  );
}

function LevelOnly({ g }: { g: Game }) {
  return (
    <Strength value={g.levels} onChange={(v) => {
      const i = presetOf(v);
      if (i !== 'custom') { g.setLevel(i); return; }
      g.setCustom(v);
      g.setLevel('custom');
    }} />
  );
}

/**
 * KUROOBI plays to a level or to a clock (then it spends its own time, and the person gets the same).
 * Once the game starts the choice and the clock stay as they are until a new game; a clock
 * game shows both times left in the clock's place.
 */
function LevelOrClock({ g, prefs, setClockSecs }: {
  g: Game; prefs: Prefs; setClockSecs: (secs: number) => void;
}) {
  const byClock = prefs.clockSecs > 0;
  const [lastClock, setLastClock] = useState(byClock ? prefs.clockSecs : 600);
  // Started from "Start" on, and while the record has a move (also when looking back at its start).
  const started = g.playing || (g.view?.moves.length ?? 0) > 0;
  const who = (color: 'black' | 'white') =>
    g.side === 'both' || g.side === color ? t('dock.strength.kuroobi') : t('dock.strength.you');
  const left = (color: 'black' | 'white') =>
    t('dock.strength.left', { color: t(color === 'black' ? 'app.color.black' : 'app.color.white'), who: who(color) });
  return (
    <>
      <Segmented fill disabled={started} value={byClock ? 'clock' : 'level'}
                 onChange={(v) => setClockSecs(v === 'clock' ? lastClock : 0)}
                 options={[{ value: 'level', label: t('dock.strength.by_level') },
                           { value: 'clock', label: t('dock.strength.by_clock') }]} />
      {!byClock && <LevelOnly g={g} />}
      {byClock && !started && (
        <ClockPick secs={prefs.clockSecs} min={MIN_CLOCK} choices={clockChoices()}
                   onChange={(v) => { setLastClock(v); setClockSecs(v); }} />
      )}
      {byClock && started && (['black', 'white'] as const).map((c) => (
        <KeyValue key={c} big label={left(c)} value={fmtSecs(g.clock?.[c] ?? prefs.clockSecs)} />
      ))}
    </>
  );
}
