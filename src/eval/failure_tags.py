from eval.exact_match import normalize_text


def tag_failure(prediction, answers, task):
    normalized = normalize_text(prediction)
    if not normalized:
        return "empty"
    if any(normalized == normalize_text(answer) for answer in answers):
        return "correct"
    if task == "chart_qa" and any(char.isdigit() for char in normalized):
        return "numeric_mismatch"
    if len(normalized.split()) > 20:
        return "verbose"
    return "wrong_answer"

