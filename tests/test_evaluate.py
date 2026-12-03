from glassbox.evaluate import replace_between_markers, results_table

RESULTS = {
    "baseline": {
        "digit_accuracy": 0.9712,
        "caught": {"fashion": 0.1234, "scribbles": 0.05, "letters": 0.2},
    },
    "outlier_exposure": {
        "digit_accuracy": 0.9689,
        "caught": {"fashion": 0.9, "scribbles": 0.987654, "letters": 0.95},
    },
}

EXPECTED = (
    "| | Plain network | With outlier exposure |\n"
    "|---|---|---|\n"
    "| Digits read correctly | 97.1% | 96.9% |\n"
    "| Clothing images caught (Fashion-MNIST) | 12.3% | 90.0% |\n"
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
