"""Tests for the model-aware chat formatting layer."""

from src.data.prompt_format import (
    build_messages_prompt,
    build_user_prompt,
    extract_assistant_response,
    format_prompt,
    has_thinking_blocks,
    select_chat_format,
    split_sft,
)


def test_select_chat_format():
    assert select_chat_format("Qwen/Qwen3-0.6B-Instruct") == "qwen3"
    assert select_chat_format("HuggingFaceTB/SmolLM2-135M-Instruct") == "gemma"
    assert select_chat_format(None) == "gemma"


def test_gemma_format_backward_compat():
    text = format_prompt("Fix grammar", "bad sentance", "bad sentence")
    assert "<start_of_turn>user" in text
    assert "<start_of_turn>assistant" in text
    assert "bad sentance" in text
    assert "bad sentence" in text


def test_qwen3_user_prompt():
    prompt = build_user_prompt(
        "Fix this.",
        "The metodology are wrong",
        chat_format="qwen3",
        system="You are Meridian Nano.",
    )
    assert "<|im_start|>system" in prompt
    assert "You are Meridian Nano." in prompt
    assert "<|im_start|>user" in prompt
    assert "The metodology are wrong" in prompt
    assert prompt.endswith("<|im_start|>assistant\n")


def test_qwen3_extract_strips_thinking():
    generated = (
        "<|im_start|>assistant\n<|startofthinking|>\nLet me fix the typo.\n"
        "<|endofthinking|>\n<|startofresponse|>\nThe methodology is wrong."
        "<|endofresponse|><|im_end|>"
    )
    assert extract_assistant_response(generated, "qwen3") == "The methodology is wrong."


def test_qwen3_extract_cuts_at_im_end():
    generated = "<|im_start|>assistant\nFixed text<|im_end|><|im_start|>user\ntrailing"
    assert extract_assistant_response(generated, "qwen3") == "Fixed text"


def test_has_thinking_blocks():
    assert has_thinking_blocks("hi<|startofthinking|>x")
    assert not has_thinking_blocks("plain answer")


def test_chat_format_extract_still_works():
    text = (
        "<start_of_turn>user\nFix this<end_of_turn>\n"
        "<start_of_turn>assistant\nFixed text<end_of_turn>"
    )
    assert extract_assistant_response(text) == "Fixed text"


def test_build_messages_prompt_multiturn():
    messages = [
        {"role": "user", "content": "Fix this sentence."},
        {"role": "assistant", "content": "Sure!"},
        {"role": "user", "content": "And this one."},
    ]
    prompt = build_messages_prompt(messages, chat_format="qwen3", add_generation_prompt=True)
    assert prompt.count("<|im_start|>assistant") == 2
    assert prompt.count("<|im_start|>user") == 2
    assert prompt.endswith("<|im_start|>assistant\n")


def test_split_sft_instruction_record():
    record = {"instruction": "Fix", "input": "a", "output": "b", "category": "proofread"}
    prompt, target = split_sft(record, chat_format="qwen3")
    assert "Proofread and correct the following academic text" in prompt
    assert target == "b"
    assert prompt.endswith("<|im_start|>assistant\n")


def test_split_sft_messages_record():
    record = {
        "messages": [
            {"role": "user", "content": "Help me with this."},
            {"role": "assistant", "content": "Of course! Here is the fix."},
        ]
    }
    prompt, target = split_sft(record, chat_format="qwen3")
    assert prompt.count("<|im_start|>user") == 1
    assert "Help me with this." in prompt
    assert target == "Of course! Here is the fix."
