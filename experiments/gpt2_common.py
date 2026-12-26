"""Shared GPT-2 small loading and JSON helpers for experiment scripts."""
import json
from pathlib import Path
import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

MODEL_ID = "openai-community/gpt2"
CLEAN_PROMPT = "The hedgehog curled up into a"


def load_gpt2(device: str | None = None):
    """Load GPT-2 small in eval mode with gradients disabled. Returns (tokenizer, model, ball_id)."""
    torch.set_grad_enabled(False)
    tok = GPT2TokenizerFast.from_pretrained(MODEL_ID)
    model = GPT2LMHeadModel.from_pretrained(MODEL_ID, attn_implementation="eager").eval()
    if device:
        model = model.to(device)
    ball_id = tok.encode(" ball")[0]
    return tok, model, ball_id


def encode(tok, text: str, device: str | None = None):
    ids = tok(text, return_tensors="pt").input_ids
    return ids.to(device) if device else ids


def p_ball(logits, ball_id: int) -> float:
    return logits[0, -1].softmax(-1)[ball_id].item()


def read_json(path: str | Path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def write_json(path: str | Path, payload, indent: int | None = None) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=indent)
