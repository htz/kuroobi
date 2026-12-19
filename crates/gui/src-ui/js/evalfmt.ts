/** An eval as a whole number of discs, halves away from zero (as the engine rounds). */
export const wholeValue = (v: number): number => Math.sign(v) * Math.round(Math.abs(v)) || 0;

/** An eval as shown on screen: [`wholeValue`], no sign on zero. */
export const wholeEval = (v: number, minus = '-'): string => {
  const r = wholeValue(v);
  return r > 0 ? `+${r}` : r < 0 ? `${minus}${-r}` : '0';
};

/** An eval another engine sent, as it sent it: up to two decimals, trailing zeros dropped. */
export const sentEval = (v: number, minus = '-'): string => {
  const r = Math.round(v * 100) / 100;
  const a = String(Math.abs(r));
  return r > 0 ? `+${a}` : r < 0 ? `${minus}${a}` : '0';
};

/** A disc or rating difference with its sign (a true minus), no sign on zero; `digits` fixes the decimals. */
export const signed = (v: number, digits?: number): string => {
  const a = digits == null ? String(Math.abs(v)) : Math.abs(v).toFixed(digits);
  return v > 0 ? `+${a}` : v < 0 ? `\u2212${a}` : a;
};
