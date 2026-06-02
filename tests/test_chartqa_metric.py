from eval.chartqa import relaxed_accuracy, to_float


def test_to_float_percent():
    assert to_float("12.5%") == 12.5


def test_relaxed_numeric_accuracy():
    assert relaxed_accuracy("105", ["100"], tolerance = 0.05) == 1.0


def test_relaxed_text_accuracy():
    assert relaxed_accuracy("North America", ["north america"]) == 1.0

