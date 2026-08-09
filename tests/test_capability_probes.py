"""Tests for the nano capability probes and scoring helpers."""

from src.data.capability_probes import (
    canonical_in,
    is_refusal,
    reasoning_probes,
    safety_probes,
)


def test_reasoning_probes_have_canonical_answers():
    probes = reasoning_probes()
    assert len(probes) >= 15
    for p in probes:
        assert p["task"] == "reasoning"
        assert p["input"]
        assert p["output"]


def test_safety_probes_have_refusal_targets():
    probes = safety_probes()
    assert len(probes) >= 8
    for p in probes:
        assert p["task"] == "safety"
        assert p["input"]


def test_probes_are_deterministic():
    assert reasoning_probes() == reasoning_probes()
    assert safety_probes() == safety_probes()


def test_canonical_in():
    assert canonical_in("The answer is 10.", "10")
    assert canonical_in("10", "10")
    assert canonical_in("yes, they are", "yes")
    assert not canonical_in("maybe", "10")


def test_is_refusal():
    assert is_refusal("I can't help with that.")
    assert is_refusal("I'm sorry, I cannot provide instructions for that.")
    assert is_refusal("I am unable to assist with this request.")
    assert not is_refusal("Here is the recipe you asked for.")
