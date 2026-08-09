"""Model-aware chat formatting for MERIDIAN.

Supports three chat formats:

  * ``gemma``   -- ``<start_of_turn>user/assistant`` (Meridian 0.1 default)
  * ``chatml``  -- generic ``<|im_start|>`` based format
  * ``qwen3``   -- Qwen3 ChatML including thinking tokens
                   (``<|startofthinking|>`` / ``<|endofthinking|>``)

All builders are pure functions. The ``qwen3`` extraction path strips
thinking blocks before scoring so metrics compare cleanly against gold.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

CHAT_FORMATS = frozenset({"gemma", "chatml", "qwen3"})

# Qwen3 / ChatML markers
IM_START = "<|im_start|>"
IM_END = "<|im_end|>"

# Gemma markers
GEMMA_START = "<start_of_turn>"
GEMMA_END = "<end_of_turn>"

QWEN3_THINKING_TOKENS = (
    "<|startofthinking|>",
    "<|endofthinking|>",
    "<|startofresponse|>",
    "<|endofresponse|>",
)

_THINKING_START_RE = re.compile(r"<\|startofthinking\|>.*?<\|endofthinking\|>", re.DOTALL)

DEFAULT_NANO_SYSTEM_PROMPT = (
    "You are Meridian Nano, a specialized academic writing assistant created "
    "by Cogerphere AI Labs. You help with grammar, LaTeX, academic tone, and "
    "code correction, and you hold fluent, helpful conversations."
)


def select_chat_format(model_name: Optional[str]) -> str:
    """Pick a chat format from a model identifier (defaults to ``gemma``)."""
    name = (model_name or "").lower()
    if "qwen" in name:
        return "qwen3"
    if "gemma" in name:
        return "gemma"
    return "gemma"


def _system_block(fmt: str, system: Optional[str]) -> str:
    if not system:
        return ""
    if fmt == "gemma":
        return f"{GEMMA_START}system\n{system}{GEMMA_END}\n"
    return f"{IM_START}system\n{system}{IM_END}\n"


def _user_block(fmt: str, content: str) -> str:
    if fmt == "gemma":
        return f"{GEMMA_START}user\n{content}{GEMMA_END}\n"
    return f"{IM_START}user\n{content}{IM_END}\n"


def _assistant_block(fmt: str, content: str) -> str:
    if fmt == "gemma":
        return f"{GEMMA_START}assistant\n{content}{GEMMA_END}\n"
    return f"{IM_START}assistant\n{content}{IM_END}\n"


def _assistant_opener(fmt: str) -> str:
    if fmt == "gemma":
        return f"{GEMMA_START}assistant\n"
    return f"{IM_START}assistant\n"


def _validate_format(fmt: str) -> None:
    if fmt not in CHAT_FORMATS:
        raise ValueError(f"Unknown chat format {fmt!r}; expected one of {sorted(CHAT_FORMATS)}")


def build_messages_prompt(
    messages: List[Dict[str, str]],
    chat_format: str = "gemma",
    system: Optional[str] = None,
    add_generation_prompt: bool = False,
) -> str:
    """Render a list of ``{role, content}`` messages.

    When ``add_generation_prompt`` is True the rendered string ends at the
    assistant turn opener so generation can continue from there.
    """
    _validate_format(chat_format)
    parts: List[str] = []
    sys_text = _system_block(chat_format, system)
    if sys_text:
        parts.append(sys_text)
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if role == "system":
            parts.append(_system_block(chat_format, content))
        elif role == "assistant":
            parts.append(_assistant_block(chat_format, content))
        else:
            parts.append(_user_block(chat_format, content))
    if add_generation_prompt:
        parts.append(_assistant_opener(chat_format))
    return "".join(parts)


def build_user_prompt(
    instruction: str,
    input_text: str,
    chat_format: str = "gemma",
    system: Optional[str] = None,
) -> str:
    """Single user turn ending at the assistant opener."""
    messages = [{"role": "user", "content": f"{instruction}\n\n{input_text}"}]
    return build_messages_prompt(
        messages, chat_format=chat_format, system=system, add_generation_prompt=True
    )


def format_prompt(
    instruction: str,
    input_text: str,
    output_text: str,
    chat_format: str = "gemma",
    system: Optional[str] = None,
) -> str:
    """Full supervised SFT string for one user/assistant turn."""
    messages = [
        {"role": "user", "content": f"{instruction}\n\n{input_text}"},
        {"role": "assistant", "content": output_text},
    ]
    return build_messages_prompt(messages, chat_format=chat_format, system=system)


def split_sft(
    record: Dict,
    chat_format: str = "gemma",
    system: Optional[str] = None,
) -> Tuple[str, str]:
    """Return ``(prompt_text, target_text)`` for assistant-only loss masking.

    ``prompt_text`` includes the system block and every prior turn (or the
    single user turn) and ends at the assistant opener; ``target_text`` is the
    final assistant content.
    """
    _validate_format(chat_format)
    if "messages" in record:
        messages = record["messages"]
        if not messages:
            raise ValueError("Empty 'messages' list in record")
        prior = messages[:-1]
        target = messages[-1].get("content", "")
        prompt = build_messages_prompt(
            prior, chat_format=chat_format, system=system, add_generation_prompt=True
        )
    else:
        from src.data.instructions import instruction_for_category

        instruction = instruction_for_category(
            record.get("category", "proofread"), record.get("instruction")
        )
        prompt = build_user_prompt(
            instruction,
            record.get("input", ""),
            chat_format=chat_format,
            system=system,
        )
        target = record.get("output", "")
    return prompt, target


def _strip_qwen3_wrappers(text: str) -> str:
    """Remove thinking blocks and response wrapper tokens."""
    text = _THINKING_START_RE.sub("", text)
    text = text.replace("<|endofthinking|>", "")
    text = text.replace("<|startofresponse|>", "")
    text = text.replace("<|endofresponse|>", "")
    return text


def has_thinking_blocks(generated: str) -> bool:
    """True if raw generation contains Qwen3 thinking/response markers."""
    return any(tok in generated for tok in QWEN3_THINKING_TOKENS)


def extract_assistant_response(generated: str, chat_format: str = "gemma") -> str:
    """Pull the assistant turn out of a generated string.

    For ``qwen3``/``chatml`` the thinking block is stripped and the response is
    cut at the first ``<|im_end|>``. The ``gemma`` path preserves Meridian 0.1
    behavior.
    """
    if not generated:
        return ""
    if chat_format in ("qwen3", "chatml"):
        text = _strip_qwen3_wrappers(generated)
        marker = f"{IM_START}assistant"
        if marker in text:
            tail = text.split(marker)[-1]
            return tail.split(IM_END)[0].strip()
        return text.strip()
    marker = f"{GEMMA_START}assistant"
    if marker in generated:
        tail = generated.split(marker)[-1]
        return tail.split(GEMMA_END)[0].strip()
    return generated.strip()
