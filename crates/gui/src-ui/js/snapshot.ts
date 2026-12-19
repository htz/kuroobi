import { useEffect, useState } from 'react';
import { jsLog } from './api';

/** A backend snapshot kept up to date; null until the first one. `listen` and `read` must not change between renders. */
export function useSnapshot<T>(name: string, listen: (fn: (s: T) => void) => Promise<() => void>, read: () => Promise<T>): T | null {
  const [snap, setSnap] = useState<T | null>(null);
  useEffect(() => {
    let alive = true;
    let unlisten: (() => void) | undefined;
    void (async () => {
      try {
        unlisten = await listen((s) => { if (alive) setSnap(s); });
        const s = await read();
        if (alive) setSnap((prev) => prev ?? s);
      } catch (e) {
        jsLog(`failed to subscribe to ${name}: ${e}`);
      }
    })();
    return () => { alive = false; unlisten?.(); };
  }, [name, listen, read]);
  return snap;
}
