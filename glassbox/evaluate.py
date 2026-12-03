"""Measure both networks on data they never trained on, and publish the numbers."""

import argparse
import json
import re
from pathlib import Path

import torch
from torch import Tensor

from glassbox.constants import SEED
from glassbox.data import (
    cached,
    load_digits,
    load_drawn_digits,
    load_drawn_fashion,
    load_fashion,
    load_letters,
    normalise,
)
from glassbox.model import GlassBoxNet
from glassbox.prepare import as_drawing_batch
from glassbox.scribbles import GENERATOR_VERSION, make_scribbles
from glassbox.threshold import catch_rate, confidence, pick_threshold

START = "<!-- results:start -->"
END = "<!-- results:end -->"

ROWS = [
    ("Clothing caught, prepared like a drawing", "fashion_drawn"),
    ("Clothing caught, original benchmark images", "fashion"),
    ("New scribbles caught", "scribbles"),
    ("Held-out letters caught", "letters"),
]


@torch.no_grad()
def _confidence(model: GlassBoxNet, pixels: Tensor):
    return confidence(model.activations(normalise(pixels))["probs"])


@torch.no_grad()
def evaluate(model: GlassBoxNet, threshold: float, sets: dict[str, Tensor], digits) -> dict:
    """On `digits` (pixels, labels): accuracy before the cut-off and the share that pass it.
    For each junk set: the share caught by the cut-off."""
    x, y = digits
    probs = model.activations(normalise(x))["probs"]
    accuracy = float((probs.argmax(1) == y).float().mean())
    answered = float((torch.as_tensor(confidence(probs)) >= threshold).float().mean())
    caught = {name: catch_rate(_confidence(model, px), threshold) for name, px in sets.items()}
    return {
        "digit_accuracy": accuracy,
        "digits_answered": answered,
        "caught": caught,
        "threshold": threshold,
    }


@torch.no_grad()
def through_pad(model: GlassBoxNet, threshold: float, raw_digits, mode: str = "nearest") -> dict:
    """Robustness check: raw 28x28 digits upscaled x10 with `mode`, then prepared like a drawing.

    Shares are over all digits; one that comes out blank counts as wrong and not answered.
    """
    x, y = raw_digits
    prepared, keep = as_drawing_batch(x, mode)
    n = len(x)
    if len(prepared) == 0:
        return {"top1": 0.0, "accepted": 0.0, "correct_and_accepted": 0.0, "blank": n, "mode": mode}
    probs = model.activations(normalise(prepared))["probs"]
    right = probs.argmax(1) == y[keep]
    ok = torch.as_tensor(confidence(probs)) >= threshold
    return {
        "top1": float(right.sum()) / n,
        "accepted": float(ok.sum()) / n,
        "correct_and_accepted": float((right & ok).sum()) / n,
        "blank": int((~keep).sum()),
        "mode": mode,
    }


def _pct(v: float) -> str:
    return f"{v * 100:.1f}%"


def results_table(results: dict) -> str:
    base, oe = results["baseline"], results["outlier_exposure"]
    lines = [
        "| | Plain network | With outlier exposure |",
        "|---|---|---|",
        f"| Digits read correctly | {_pct(base['digit_accuracy'])} | {_pct(oe['digit_accuracy'])} |",
        f"| Digits it answers | {_pct(base['digits_answered'])} | {_pct(oe['digits_answered'])} |",
    ]
    for label, key in ROWS:
        lines.append(f"| {label} | {_pct(base['caught'][key])} | {_pct(oe['caught'][key])} |")
    return "\n".join(lines)


def replace_between_markers(text: str, table: str) -> str:
    pattern = re.compile(re.escape(START) + r".*?" + re.escape(END), re.DOTALL)
    if not pattern.search(text):
        raise ValueError("results markers not found")
    return pattern.sub(lambda _: f"{START}\n{table}\n{END}", text, count=1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("results.json"))
    parser.add_argument("--readme", type=Path, default=Path("README.md"))
    args = parser.parse_args()

    # The same prepared digits and letters that training used (one shared loader).
    _, val, test, dropped = load_drawn_digits(args.data)
    _, _, raw_test = load_digits(args.data)
    sets = {
        "fashion_drawn": load_drawn_fashion(args.data),
        "fashion": load_fashion(args.data),
        "scribbles": cached(
            args.data / "cache" / f"scribbles_heldout_v{GENERATOR_VERSION}.pt",
            lambda: make_scribbles(2000, SEED + 1, "test"),
        ),
        "letters": load_letters(args.data, "test"),
    }
    results = {}
    for key, file in [("baseline", "baseline.pt"), ("outlier_exposure", "outlier_exposure.pt")]:
        model = GlassBoxNet()
        model.load_state_dict(torch.load(args.data / "models" / file))
        model.eval()
        t = pick_threshold(_confidence(model, val.tensors[0]))  # validation digits only
        results[key] = evaluate(model, t, sets, test.tensors)
        results[key]["through_pad_nearest"] = through_pad(model, t, raw_test.tensors, "nearest")
    results["sizes"] = {"digits_test": len(test), **{k: len(v) for k, v in sets.items()}}
    results["digits_dropped"] = dropped
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    table = results_table(results)
    print(table)
    if args.readme.exists():
        args.readme.write_text(replace_between_markers(args.readme.read_text(encoding="utf-8"), table), encoding="utf-8")


if __name__ == "__main__":
    main()
