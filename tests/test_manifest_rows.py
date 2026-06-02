from data.normalize import normalize_answer, normalize_manifest_payload


def test_normalize_answer_list():
    assert normalize_answer([" A\nB ", "", None]) == ["A B"]


def test_normalize_manifest_payload_docvqa():
    payload = {
        "id": "1",
        "image_path": "image.jpg",
        "raw": {
            "question": "What date?",
            "answers": ["June 12"],
        },
    }
    row = normalize_manifest_payload(payload, "docvqa", "train")
    assert row["task"] == "document_qa"
    assert row["answers"] == ["June 12"]
    assert row["question"] == "What date?"


def test_normalize_manifest_payload_missing_answer():
    payload = {
        "id": "1",
        "image_path": "image.jpg",
        "raw": {
            "question": "What date?",
        },
    }
    assert normalize_manifest_payload(payload, "docvqa", "train") is None
