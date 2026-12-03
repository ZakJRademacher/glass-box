import { expect, test } from "vitest";
import { createLatest } from "../src/latest";

test("only the most recent claim is current; any newer claim makes older ones stale", () => {
  const latest = createLatest();
  const a = latest.claim();
  expect(latest.isCurrent(a)).toBe(true);
  const b = latest.claim();
  expect(latest.isCurrent(a)).toBe(false);
  expect(latest.isCurrent(b)).toBe(true);
  latest.cancel(); // e.g. Clear: nothing in flight may land any more
  expect(latest.isCurrent(b)).toBe(false);
});
