"""Inference prompt helpers (no model download)."""

from src.data.prompt_format import split_sft
from src.inference.predictor import build_user_prompt


def test_build_user_prompt_contains_input():
    prompt = build_user_prompt("Fix grammar.", "The metodology are wrong")
    assert "The metodology are wrong" in prompt
    assert "<start_of_turn>assistant" in prompt


def test_build_user_prompt_qwen3_with_system():
    prompt = build_user_prompt(
        "Fix grammar.",
        "The metodology are wrong",
        chat_format="qwen3",
        system="You are Meridian Nano.",
    )
    assert "<|im_start|>assistant" in prompt
    assert "You are Meridian Nano." in prompt


def test_split_sft_messages_record_qwen3():
    record = {
        "messages": [
            {"role": "user", "content": "Help me fix this sentence."},
            {"role": "assistant", "content": "Sure, paste it here."},
            {"role": "user", "content": "The metodology are wrong."},
            {"role": "assistant", "content": "The methodology is wrong."},
        ],
        "category": "chat",
        "task": "chat",
    }
    prompt, target = split_sft(record, chat_format="qwen3", system="You are Meridian Nano.")
    assert "<|im_start|>system" in prompt
    assert "Sure, paste it here." in prompt
    assert "The metodology are wrong." in prompt
    assert prompt.endswith("<|im_start|>assistant\n")
    assert target == "The methodology is wrong."


def test_split_sft_classic_record_qwen3():
    record = {"input": "bad sentance", "output": "bad sentence", "category": "proofread"}
    prompt, target = split_sft(record, chat_format="qwen3", system="You are Meridian Nano.")
    assert "<|im_start|>assistant\n" in prompt
    assert "bad sentance" in prompt
    assert target == "bad sentence"
