import torch

from glassbox.evaluate import evaluate, replace_between_markers, results_table, through_pad
from glassbox.model import GlassBoxNet

RESULTS = {
    "baseline": {
        "digit_accuracy": 0.9712,
        "digits_answered": 0.97,
        "caught": {"fashion_drawn": 0.3, "fashion": 0.1234, "scribbles": 0.05, "letters": 0.2},
    },
    "outlier_exposure": {
        "digit_accuracy": 0.9689,
        "digits_answered": 0.9651,
        "caught": {"fashion_drawn": 0.8, "fashion": 0.9, "scribbles": 0.987654, "letters": 0.95},
    },
}

EXPECTED = (
    "| | Plain network | With outlier exposure |\n"
    "|---|---|---|\n"
    "| Digits read correctly | 97.1% | 96.9% |\n"
    "| Digits it answers | 97.0% | 96.5% |\n"
    "| Clothing caught, prepared like a drawing | 30.0% | 80.0% |\n"
    "| Clothing caught, original benchmark images | 12.3% | 90.0% |\n"
    "| New scribbles caught | 5.0% | 98.8% |\n"
    "| Held-out letters caught | 20.0% | 95.0% |"
)


def test_results_table():
    assert results_table(RESULTS) == EXPECTED


def test_replace_between_markers():
    text = "before\n<!-- results:start -->\nold\n<!-- results:end -->\nafter\n"
    once = replace_between_markers(text, "NEW")
    assert once == "before\n<!-- results:start -->\nNEW\n<!-- results:end -->\nafter\n"
    assert replace_between_markers(once, "NEW") == once


def _model():
    torch.manual_seed(0)
    return GlassBoxNet().eval()


def test_evaluate_reports_digits_answered():
    model = _model()
    x = torch.rand(40, 784)
    y = torch.randint(0, 10, (40,))
    probs = model.activations((x - 0.1307) / 0.3081)["probs"]
    conf = probs.max(1).values.detach()
    t = float(conf.median())
    r = evaluate(model, t, {"junk": torch.rand(10, 784)}, (x, y))
    assert abs(r["digits_answered"] - float((conf >= t).float().mean())) < 1e-9
    assert abs(r["digit_accuracy"] - float((probs.argmax(1) == y).float().mean())) < 1e-9
    assert set(r["caught"]) == {"junk"}
    assert r["threshold"] == t


def test_through_pad_counts_blanks_as_unanswered():
    model = _model()
    x = torch.zeros(4, 784)
    x[0].reshape(28, 28)[4:24, 12:16] = 1.0
    x[1].reshape(28, 28)[6:22, 8:20] = 0.8
    y = torch.tensor([1, 2, 3, 4])
    r = through_pad(model, 0.0, (x, y), mode="nearest")
    assert r["blank"] == 2
    assert r["accepted"] == 0.5  # threshold 0 accepts every non-blank drawing
    assert 0 <= r["top1"] <= 0.5
    assert r["correct_and_accepted"] == r["top1"]
