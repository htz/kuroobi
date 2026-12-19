import { useState } from 'react';
import { LEVELS, SOLVE_MAX, clampLevels, levelLabel, presetOf, type Levels } from '../state';
import { t } from '../i18n';
import { Select } from './primitives';

const label = (l: typeof LEVELS[number], i: number) => {
  return t('ui.strength.preset', { name: levelLabel(i), depth: l.depth, solve: l.solve });
};

export function Strength({ value, onChange }: { value: Levels; onChange: (v: Levels) => void }) {
  const [picked, setPicked] = useState(false);
  const preset = presetOf(value);
  const custom = picked || preset === 'custom';

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--sp-3)' }}>
      <Select value={custom ? 'custom' : String(preset)}
              options={[...LEVELS.map((l, i) => [String(i), label(l, i)] as [string, string]),
                        ['custom', t('ui.strength.custom')]]}
              onChange={(s) => {
                if (s === 'custom') { setPicked(true); return; }   // keep the values
                setPicked(false);
                const l = LEVELS[+s];
                onChange({ depth: l.depth, solve: l.solve });
              }} />
      {custom && (
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 'var(--sp-2)' }}>
          <Pick label={t('ui.strength.depth')} value={value.depth} min={1} max={SOLVE_MAX}
                onChange={(n) => onChange(clampLevels({ ...value, depth: n }))} />
          <Pick label={t('ui.strength.solve')} value={value.solve} min={value.depth} max={SOLVE_MAX}
                onChange={(n) => onChange(clampLevels({ ...value, solve: n }))} />
        </div>
      )}
    </div>
  );
}

function Pick({ label, value, min, max, onChange }: {
  label: string; value: number; min: number; max: number;
  onChange: (n: number) => void;
}) {
  const options: [string, string][] = [];
  for (let n = min; n <= max; n++) options.push([String(n), String(n)]);
  return (
    <label style={{ display: 'flex', flexDirection: 'column', gap: 'var(--sp-1)' }}>
      <span style={{ fontSize: 'var(--fs-7)', color: 'var(--sub)' }}>{label}</span>
      <Select size="ctrl" value={String(Math.max(min, Math.min(max, value)))}
              options={options} onChange={(v) => onChange(+v)} />
    </label>
  );
}
