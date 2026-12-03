import { expect, test } from "vitest";
import { exampleCaption, exampleOrder } from "../src/examples";

test("exampleOrder alternates digit and non-digit, then appends whatever is left", () => {
  expect(exampleOrder([1, 7, -1, 3, -1])).toEqual([0, 2, 1, 4, 3]);
  expect(exampleOrder([-1, -1, 5])).toEqual([2, 0, 1]);
  expect(exampleOrder([])).toEqual([]);
});

test("exampleCaption says what the example was", () => {
  expect(exampleCaption(7)).toBe("Example: a handwritten 7");
  expect(exampleCaption(0)).toBe("Example: a handwritten 0");
  expect(exampleCaption(-1)).toBe("Example: not a digit");
});
