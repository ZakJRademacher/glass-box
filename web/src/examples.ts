// "Show an example": real fixtures from the training export, painted onto the pad.

export type Fixture = { pixels: number[]; label: number };

// Indices that alternate digit, non-digit (label -1), digit, ...; leftovers from the longer list go last.
export function exampleOrder(labels: number[]): number[] {
  const digits: number[] = [];
  const junk: number[] = [];
  labels.forEach((label, i) => (label >= 0 ? digits : junk).push(i));
  const out: number[] = [];
  for (let k = 0; k < Math.max(digits.length, junk.length); k++) {
    if (k < digits.length) out.push(digits[k]);
    if (k < junk.length) out.push(junk[k]);
  }
  return out;
}

export function exampleCaption(label: number): string {
  return label >= 0 ? `Example: a handwritten ${label}` : "Example: not a digit";
}

// Fetches fixtures.json once, on first use, and hands out examples in alternating order.
export function createExamples(url: string): { next(): Promise<Fixture> } {
  let list: Promise<Fixture[]> | null = null;
  let order: number[] = [];
  let at = 0;
  return {
    async next() {
      if (!list) {
        list = fetch(url).then(async (res) => {
          if (!res.ok) throw new Error(`Could not load ${url} (${res.status})`);
          return (await res.json()) as Fixture[];
        });
        list.catch(() => (list = null)); // try again next click
      }
      const fixtures = await list;
      if (order.length === 0) order = exampleOrder(fixtures.map((f) => f.label));
      const pick = fixtures[order[at % order.length]];
      at++;
      return pick;
    },
  };
}
