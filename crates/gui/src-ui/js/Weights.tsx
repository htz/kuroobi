import { useEffect, useState } from 'react';
import { api, onApp, type BookStatus, type WeightsRelease, type WeightsStatus } from './api';
import { t, tErr, useLang } from './i18n';
import { markApplied } from './applied';
import { SettingGroup, SettingRow, useFiles, type FileInfo } from './Dialogs';
import { BookRow } from './BookFile';
import { Button, Progress, TextField } from './components/primitives';

export function useWeights(): WeightsStatus | null {
  const [status, setStatus] = useState<WeightsStatus | null>(null);
  useEffect(() => {
    let alive = true;
    const load = () => { void api.weightsStatus().then((v) => { if (alive) setStatus(v); }).catch(() => {}); };
    load();
    const offs = ['weights-changed', 'resources-changed'].map((name) => onApp(name, load));
    return () => { alive = false; offs.forEach((off) => void off.then((f) => f())); };
  }, []);
  return status;
}

/** Whether to point at Settings > Engine. */
export const weightsDot = (w: WeightsStatus | null) => !!w?.offer && !!w.used && !w.lack;

const mb = (bytes: number) => (bytes / 2 ** 20).toFixed(1);
const size = (bytes: number) => `${mb(bytes)} ${t('unit.mb')}`;
const progress = (held: number, total: number) => t('settings.weights.progress', { held: mb(held), total: size(total) });
const name = (r: WeightsRelease) => t('settings.weights.release', { version: r.version });

const numbers = { fontVariantNumeric: 'tabular-nums' } as const;

async function chooseFolder() {
  const path = await api.pickResource('dir');
  if (!path) return;
  await api.weightsFolder(path);
  markApplied();
}

/** The folders a pair of files is in: one, unless a config file points at each. */
const folders = (files: (FileInfo | undefined)[]) =>
  [...new Set(files.map((f) => f?.p.replace(/[\\/][^\\/]*$/, '') ?? ''))].join(' · ');

/** The weights in use, and their update or download. */
function WeightsRow({ weights: w, files }: { weights: WeightsStatus | null; files: Map<string, FileInfo> }) {
  if (!w) return null;
  const { used, offer, held, lack } = w;
  const own = [files.get('eval'), files.get('endgame')];
  const facts = held != null
    ? [offer && name(offer), offer && progress(held, offer.bytes)]
    : lack
      ? [offer && name(offer), offer && size(offer.bytes)]
      : used
        ? [size(used.bytes), used.created, w.newest && t('settings.weights.newest')]
        : [t('settings.file.loaded'), size(own.reduce((sum, f) => sum + (f?.size ?? 0), 0))];
  return (
    <SettingRow label={t('settings.weights.title')} error={w.error && tErr(w.error)}
                alert={lack ? t(lack === 'refused' ? 'settings.weights.refused' : 'settings.weights.missing') : undefined}
                help={<span style={numbers}>{facts.filter(Boolean).join(' · ')}</span>}>
      <span style={{ display: 'flex', gap: 'var(--sp-2)', width: '100%', maxWidth: 'var(--w-control)' }}>
        <span style={{ flex: 1, minWidth: 0, display: 'flex' }}>
          <TextField mono={!used} placeholder={t('settings.file.unset')} invalid={lack === 'refused'}
                     value={lack === 'missing' ? '' : used ? name(used) : folders(own)} />
        </span>
        {held != null
          ? <Button onClick={() => void api.weightsCancel()}>{t('settings.weights.cancel')}</Button>
          : <>
              <Button onClick={() => void chooseFolder()}>{t('settings.file.choose')}</Button>
              {!used && w.downloaded
                ? <Button onClick={() => void api.weightsFolder(null).then(markApplied)}>{t('settings.weights.reset')}</Button>
                : used && !offer
                ? <Button disabled={w.checking} onClick={() => void api.weightsCheck()}>
                    {w.checking ? t('settings.weights.checking') : t('settings.weights.check')}
                  </Button>
                : <Button variant={used || lack ? 'primary' : 'secondary'} disabled={w.checking}
                          onClick={() => void api.weightsDownload()}>
                    {w.checking ? t('settings.weights.checking')
                      : w.error ? t('settings.weights.again')
                        : used && offer ? t('settings.weights.update', { version: offer.version })
                          : t('settings.weights.download')}
                  </Button>}
            </>}
      </span>
      {held != null && offer && (
        <div style={{ width: '100%', maxWidth: 'var(--w-control)' }}><Progress value={held / offer.bytes} /></div>
      )}
    </SettingRow>
  );
}

/** Settings > Engine: the files the engine reads. */
export function FilesSettings({ weights, book }: { weights: WeightsStatus | null; book: BookStatus | null }) {
  useLang();
  const files = useFiles();
  return (
    <SettingGroup title={t('settings.files.title')}>
      <WeightsRow weights={weights} files={files} />
      <BookRow book={book} info={files.get('book')} />
    </SettingGroup>
  );
}
