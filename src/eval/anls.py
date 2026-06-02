from eval.exact_match import normalize_text


def levenshtein(left, right):
    if left == right:
        return 0
    if not left:
        return len(right)
    if not right:
        return len(left)
    previous = list(range(len(right) + 1))
    for row_index, left_char in enumerate(left, start = 1):
        current = [row_index]
        for column_index, right_char in enumerate(right, start = 1):
            insert_cost = current[column_index - 1] + 1
            delete_cost = previous[column_index] + 1
            replace_cost = previous[column_index - 1] + int(left_char != right_char)
            current.append(min(insert_cost, delete_cost, replace_cost))
        previous = current
    return previous[-1]


def anls(prediction, answers, threshold = 0.5):
    pred = normalize_text(prediction)
    scores = []
    for answer in answers:
        gold = normalize_text(answer)
        if not gold:
            continue
        distance = levenshtein(pred, gold)
        normalized = distance / max(len(pred), len(gold), 1)
        score = 1.0 - normalized
        scores.append(score if score >= threshold else 0.0)
    return max(scores) if scores else 0.0

