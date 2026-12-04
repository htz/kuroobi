/** An eval as shown on screen: whole discs, halves away from zero (as the engine rounds), no sign on zero. */
export const wholeEval = (v: number, minus = '-'): string => {
  const r = Math.sign(v) * Math.round(Math.abs(v));
  return r > 0 ? `+${r}` : r < 0 ? `${minus}${-r}` : '0';
};

/** An eval another engine sent, as it sent it: up to two decimals, trailing zeros dropped. */
export const sentEval = (v: number, minus = '-'): string => {
  const r = Math.round(v * 100) / 100;
  const a = String(Math.abs(r));
  return r > 0 ? `+${a}` : r < 0 ? `${minus}${a}` : '0';
};
