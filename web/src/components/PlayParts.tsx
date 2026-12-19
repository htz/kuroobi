// What the play, study and benchmark screens share around their boards.
import React from 'react';
import type { useEngine } from '../engine/useEngine';
import { href, t, type Lang } from '../i18n';
import { Button, Progress, Segmented, Toast } from './ui';

/** The title, the screens' tabs (`study`: where its tab leads, when that is not its plain page) and the screen's tools. */
export function PlayBar({ lang, on, study, children }: {
  lang: Lang; on: 'play' | 'study' | 'bench'; study?: string; children?: React.ReactNode;
}) {
  const L = (key: string) => t(lang, 'play.' + key);
  return (
    <div className="pa-bar">
      <h1 className="pa-title">Kuroobi for web</h1>
      <Segmented label={L('modes')} items={[
        { label: L('title'), href: href(lang, '/play/'), on: on === 'play' },
        { label: L('studyTitle'), href: study ?? href(lang, '/play/study/'), on: on === 'study' },
        { label: L('benchTitle'), href: href(lang, '/play/bench/'), on: on === 'bench' },
      ]} />
      {children}
    </div>
  );
}

export function LoadFailed({ lang }: { lang: Lang }) {
  return (
    <div role="alert" className="pa-failed">
      <span className="pa-strong">{t(lang, 'play.loadFailed')}</span>
      <Button onClick={() => location.reload()} style={{ marginLeft: 'auto' }}>{t(lang, 'play.reload')}</Button>
    </div>
  );
}

/** The engine on its way, or that it failed; nothing once it is ready. */
export function EngineLoading({ lang, ready, failed, progress }: { lang: Lang } & Pick<ReturnType<typeof useEngine>, 'ready' | 'failed' | 'progress'>) {
  if (failed) return <LoadFailed lang={lang} />;
  if (ready) return null;
  return (
    <div role="status" className="pa-loading">
      <span className="pa-strong">{t(lang, 'play.loading')}</span>
      <span className="pa-loading-bar"><Progress value={progress?.total ? progress.loaded / progress.total : 0} label={t(lang, 'play.loadingAria')} /></span>
      <span className="pa-mono">
        {progress ? `${(progress.loaded / 1e6).toFixed(1)}${progress.total ? ` / ${(progress.total / 1e6).toFixed(1)}` : ''} MB` : ''}
      </span>
    </div>
  );
}

/** A short word over the page: the toast to draw, and what raises it. */
export function useToast(): [React.ReactNode, (text: string) => void] {
  const [note, setNote] = React.useState<string | null>(null);
  const flash = (text: string) => {
    setNote(text);
    setTimeout(() => setNote(null), 2000);
  };
  return [note && <Toast>{note}</Toast>, flash];
}
