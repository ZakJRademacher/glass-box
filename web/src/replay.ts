// Training replay: which snapshot to show next.

// Play from where the slider is, or from the start when it is already at the end.
export function replayStart(index: number, count: number): number {
  return index >= count - 1 ? 0 : index;
}

// The snapshot after this one, or null once the last has been shown.
export function replayNext(index: number, count: number): number | null {
  return index + 1 < count ? index + 1 : null;
}
