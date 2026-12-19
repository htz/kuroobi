import { useState, type CSSProperties } from 'react';
import { ClockField, Select } from './components/primitives';
import { askClockChoices, clockSpec, MIN_CLOCK, parseClockSpec } from './ggs';
import { t } from './i18n';

/** A clock picked from a few choices, or to the second through "Custom…". */
export function ClockPick({ secs, onChange, choices, min }: {
  secs: number;
  onChange: (secs: number) => void;
  choices: [number, string][];
  min?: number;
}) {
  const [custom, setCustom] = useState(!choices.some(([v]) => v === secs));
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--sp-2)' }}>
      <Select value={custom ? 'custom' : String(secs)}
              onChange={(v) => {
                setCustom(v === 'custom');
                if (v !== 'custom') onChange(Number(v));
              }}
              options={[...choices.map(([v, l]): [string, string] => [String(v), l]),
                        ['custom', t('ggs.clock_choice.custom')]]} />
      {custom && (
        <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--sp-2)', fontSize: 'var(--fs-5)',
                      color: 'var(--sub)', whiteSpace: 'nowrap' }}>
          <ClockField value={secs} onChange={onChange} min={min} label={t('ggs.clock_choice.unit')} />
          <span>{t('ggs.clock_choice.unit')}</span>
        </div>
      )}
    </div>
  );
}

/** The clock a match is asked for: the main time and the extension picked as a pair, or each set through "Custom…". */
export function AskClockPick({ value, onChange, style }: {
  value: { main: number; ext: number };
  onChange: (v: { main: number; ext: number }) => void;
  /** The look of the custom fields' labels, when they do not take the field's own. */
  style?: CSSProperties;
}) {
  const clocks = askClockChoices();
  const time = clockSpec(value.main, value.ext);
  const [custom, setCustom] = useState(!clocks.some(([v]) => v === time));
  const part = (label: string, field: React.ReactNode) => (
    <span style={{ display: 'inline-flex', alignItems: 'center', gap: 'var(--sp-2)' }}>{label}{field}</span>
  );
  return (
    <>
      <Select value={custom ? 'custom' : time}
              onChange={(v) => {
                setCustom(v === 'custom');
                const c = v === 'custom' ? null : parseClockSpec(v);
                if (c) onChange({ main: c.main, ext: c.ext });
              }}
              options={[...clocks, ['custom', t('ggs.clock_choice.custom')]]} />
      {custom && (
        <span style={{ display: 'flex', alignItems: 'center', flexWrap: 'wrap', gap: 'var(--sp-2) var(--sp-4)', whiteSpace: 'nowrap', ...style }}>
          {part(t('ggs.field.time_control'),
            <ClockField value={value.main} onChange={(main) => onChange({ ...value, main })} min={MIN_CLOCK} label={t('ggs.field.time_control')} />)}
          {part(t('ggs.field.extension'),
            <ClockField value={value.ext} onChange={(ext) => onChange({ ...value, ext })} label={t('ggs.field.extension')} />)}
        </span>
      )}
    </>
  );
}
