/** An eval as shown on screen: whole discs, halves away from zero (as the engine rounds), no sign on zero. */
export const wholeEval = (v: number, minus = '-'): string => {
  const r = Math.sign(v) * Math.round(Math.abs(v));
  return r > 0 ? `+${r}` : r < 0 ? `${minus}${-r}` : '0';
};
