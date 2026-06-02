from pathlib import Path

from PIL import Image
import torch

from data.collator import VQACollator


class FakeTokenizer:
    eos_token = "<eos>"
    pad_token_id = 0


class FakeProcessor:
    def __init__(self):
        self.tokenizer = FakeTokenizer()

    def apply_chat_template(self, messages, tokenize = False, add_generation_prompt = True):
        text = messages[0]["content"][1]["text"]
        return "USER: %s\nASSISTANT:" % text

    def __call__(self, text, images, padding = True, truncation = True, max_length = 2048, return_tensors = "pt"):
        lengths = [min(len(item.split()), max_length) for item in text]
        width = max(lengths)
        input_ids = torch.zeros((len(text), width), dtype = torch.long)
        attention_mask = torch.zeros((len(text), width), dtype = torch.long)
        for row_index, length in enumerate(lengths):
            input_ids[row_index, :length] = torch.arange(1, length + 1)
            attention_mask[row_index, :length] = 1
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "pixel_values": torch.ones((len(text), 3, 4, 4)),
        }


def test_collator_returns_labels(tmp_path):
    image_path = tmp_path / "image.jpg"
    Image.new("RGB", (8, 8), color = "white").save(image_path)
    row = {
        "image_path": str(image_path),
        "question": "What is this?",
        "answers": ["invoice"],
        "task": "document_qa",
    }
    batch = VQACollator(FakeProcessor(), max_length = 64)([row])
    assert "input_ids" in batch
    assert "labels" in batch
    assert batch["labels"].shape == batch["input_ids"].shape
    assert (batch["labels"] == -100).any()

