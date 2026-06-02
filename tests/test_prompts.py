from data.prompts import build_messages, build_prompt


def test_chart_prompt_mentions_chart():
    prompt = build_prompt("How many?", "chart_qa")
    assert "chart image" in prompt
    assert "Question: How many?" in prompt


def test_messages_have_image_and_text():
    messages = build_messages("x.jpg", "What is shown?", "document_qa")
    assert messages[0]["role"] == "user"
    assert messages[0]["content"][0]["type"] == "image"
    assert messages[0]["content"][1]["type"] == "text"

