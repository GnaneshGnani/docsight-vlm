import re


def normalize_text(text):
    text = str(text).lower().strip()
    text = re.sub(r"[^a-z0-9.%-]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def exact_match(prediction, answers):
    pred = normalize_text(prediction)
    return float(any(pred == normalize_text(answer) for answer in answers))

