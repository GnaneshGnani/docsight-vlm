from eval.exact_match import normalize_text


def to_float(text):
    cleaned = str(text).strip().replace(",", "").replace("%", "")
    try:
        return float(cleaned)
    except ValueError:
        return None


def relaxed_accuracy(prediction, answers, tolerance = 0.05):
    pred_num = to_float(prediction)
    for answer in answers:
        gold_num = to_float(answer)
        if pred_num is not None and gold_num is not None:
            denom = max(abs(gold_num), 1e-6)
            if abs(pred_num - gold_num) / denom <= tolerance:
                return 1.0
        elif normalize_text(prediction) == normalize_text(answer):
            return 1.0
    return 0.0

