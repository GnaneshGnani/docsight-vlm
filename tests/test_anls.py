from eval.anls import anls, levenshtein


def test_levenshtein():
    assert levenshtein("kitten", "sitting") == 3


def test_anls_exact():
    assert anls("Invoice Date", ["invoice date"]) == 1.0


def test_anls_threshold():
    assert anls("abc", ["xyz"], threshold = 0.5) == 0.0

