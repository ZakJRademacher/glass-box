"""Measure both networks on data they never trained on, and publish the numbers."""

import argparse
import json
import re
from pathlib import Path

import torch
from torch import Tensor

from glassbox.constants import SEED
from glassbox.data import load_digits, load_fashion, load_letters, normalise
from glassbox.model import GlassBoxNet
from glassbox.scribbles import GENERATOR_VERSION, make_scribbles
from glassbox.threshold import catch_rate, confidence, pick_threshold

START = "<!-- results:start -->"
END = "<!-- results:end -->"

ROWS = [
    ("Clothing images caught (Fashion-MNIST)", "fashion"),
    ("New scribbles caught", "scribbles"),
    ("Held-out letters caught", "letters"),
]


@torch.no_grad()
def _confidence(model: GlassBoxNet, pixels: Tensor):
    return confidence(model.activations(normalise(pixels))["probs"])


@torch.no_grad()
def evaluate(model: GlassBoxNet, threshold: float, sets: dict[str, Tensor], digits) -> dict:
    """Digit accuracy on `digits` (pixels, labels), and the share of each set caught."""
    x, y = digits
    probs = model.activations(normalise(x))["probs"]
    accuracy = float((probs.argmax(1) == y).float().mean())
    caught = {name: catch_rate(_confidence(model, px), threshold) for name, px in sets.items()}
    return {"digit_accuracy": accuracy, "caught": caught, "threshold": threshold}


def _pct(v: float) -> str:
    return f"{v * 100:.1f}%"


def results_table(results: dict) -> str:
    base, oe = results["baseline"], results["outlier_exposure"]
    lines = [
        "| | Plain network | With outlier exposure |",
        "|---|---|---|",
        f"| Digits read correctly | {_pct(base['digit_accuracy'])} | {_pct(oe['digit_accuracy'])} |",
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

    _, val, test = load_digits(args.data)
    cache = args.data / "cache" / f"scribbles_heldout_v{GENERATOR_VERSION}.pt"
    sets = {
        "fashion": load_fashion(args.data),
        "scribbles": torch.load(cache) if cache.exists() else make_scribbles(2000, SEED + 1, "test"),
        "letters": load_letters(args.data, "test"),
    }
    results = {}
    for key, file in [("baseline", "baseline.pt"), ("outlier_exposure", "outlier_exposure.pt")]:
        model = GlassBoxNet()
        model.load_state_dict(torch.load(args.data / "models" / file))
        model.eval()
        t = pick_threshold(_confidence(model, val.tensors[0]))  # validation digits only
        results[key] = evaluate(model, t, sets, test.tensors)
    results["sizes"] = {k: len(v) for k, v in sets.items()}
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    table = results_table(results)
    print(table)
    if args.readme.exists():
        args.readme.write_text(replace_between_markers(args.readme.read_text(encoding="utf-8"), table), encoding="utf-8")


if __name__ == "__main__":
    main()
