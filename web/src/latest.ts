// "Latest wins": each async action claims a token; when it finishes it may only touch the page if
// no newer action has claimed one since (or the claims were cancelled).
export function createLatest(): { claim(): number; isCurrent(token: number): boolean; cancel(): void } {
  let current = 0;
  return {
    claim: () => ++current,
    isCurrent: (token) => token === current,
    cancel: () => {
      current++;
    },
  };
}
