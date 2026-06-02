import time

import torch
from PIL import Image
from peft import PeftModel
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

from data.prompts import build_messages


MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"


def torch_dtype(name):
    if name == "float16":
        return torch.float16
    if name == "float32":
        return torch.float32
    return torch.bfloat16


def quantization_config(load_in_4bit = True):
    if not load_in_4bit:
        return None
    return BitsAndBytesConfig(
        load_in_4bit = True,
        bnb_4bit_quant_type = "nf4",
        bnb_4bit_compute_dtype = torch.bfloat16,
        bnb_4bit_use_double_quant = True,
    )


def load_processor(model_id = MODEL_ID, min_pixels = None, max_pixels = None):
    kwargs = {}
    if min_pixels is not None:
        kwargs["min_pixels"] = min_pixels
    if max_pixels is not None:
        kwargs["max_pixels"] = max_pixels
    return AutoProcessor.from_pretrained(model_id, trust_remote_code = True, **kwargs)


def load_model(model_id = MODEL_ID, load_in_4bit = True, dtype = "bfloat16", attn_implementation = "sdpa"):
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id,
        quantization_config = quantization_config(load_in_4bit = load_in_4bit),
        device_map = "auto",
        torch_dtype = torch_dtype(dtype),
        attn_implementation = attn_implementation,
        trust_remote_code = True,
    )
    model.config.use_cache = False
    model.eval()
    return model


def load_model_and_processor(config):
    processor = load_processor(
        config.get("model_id", MODEL_ID),
        min_pixels = config.get("min_pixels"),
        max_pixels = config.get("max_pixels"),
    )
    model = load_model(
        model_id = config.get("model_id", MODEL_ID),
        load_in_4bit = config.get("load_in_4bit", True),
        dtype = config.get("torch_dtype", "bfloat16"),
        attn_implementation = config.get("attn_implementation", "sdpa"),
    )
    return model, processor


def load_adapter_model(config, adapter_path):
    model, processor = load_model_and_processor(config)
    model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return model, processor


def model_device(model):
    if hasattr(model, "device"):
        return model.device
    return next(model.parameters()).device


def generate_answer(model, processor, row, max_new_tokens = 64):
    with Image.open(row["image_path"]) as source_image:
        image = source_image.convert("RGB")
    messages = build_messages(row["image_path"], row["question"], row["task"])
    text = processor.apply_chat_template(
        messages,
        tokenize = False,
        add_generation_prompt = True,
    )
    inputs = processor(
        text = [text],
        images = [image],
        return_tensors = "pt",
    ).to(model_device(model))
    start = time.perf_counter()
    with torch.no_grad():
        generated = model.generate(
            **inputs,
            max_new_tokens = max_new_tokens,
            do_sample = False,
        )
    latency = time.perf_counter() - start
    new_tokens = generated[:, inputs["input_ids"].shape[1]:]
    answer = processor.batch_decode(new_tokens, skip_special_tokens = True)[0].strip()
    return answer, latency
