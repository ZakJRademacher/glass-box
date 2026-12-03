import { expect, test } from "vitest";
import { MEAN } from "../src/constants";

test("MEAN matches the Python constant", () => {
  expect(MEAN === 0.1307).toBe(true);
});
