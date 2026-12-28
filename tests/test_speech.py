"""Pauses and voice blends. The voice model itself isn't needed."""

import numpy as np
import pytest
from kokoro_onnx.sliding import Timing

from wingman.speech import PAUSES, add_pauses, blend_voices

RATE = 24_000


def speech(marked: str, gap: float):
    """A tone for each letter, 0.1 s long, with `gap` seconds of silence at each space."""
    audio, sounds, now = [], [], 0.0
    for character in marked:
        seconds = {" ": gap}.get(character, 0.1 if character.isalpha() else 0.0)
        tone = np.sin(np.arange(round(seconds * RATE)) * 0.1) * 0.5
        audio.append(np.zeros_like(tone) if character == " " else tone)
        sounds.append(Timing(character, now, now + seconds))
        now += seconds
    return np.concatenate(audio), sounds


@pytest.mark.parametrize("gap", [0.0, 0.05])
@pytest.mark.parametrize("mark", [",", ":", ".", "?", '."', "..."])
def test_marks_get_their_pause(mark, gap):
    audio, sounds = speech(f"abc{mark} def", gap)
    longer, moved = add_pauses(audio, sounds, RATE)
    pause = PAUSES[mark.rstrip('"')[-1]]
    assert (len(longer) - len(audio)) / RATE == pytest.approx(pause - gap, abs=0.02)
    assert moved[-3].start - sounds[-3].start == pytest.approx(pause - gap, abs=0.02)
    assert moved[0] == sounds[0]


def test_long_enough_pauses_are_left_alone():
    audio, sounds = speech("abc, def", 0.4)
    same, moved = add_pauses(audio, sounds, RATE)
    assert np.array_equal(same, audio)
    assert moved == sounds


@pytest.mark.parametrize("text", ["abc def", "abc def.", "a,b"])
def test_no_pause_without_a_mark_between_words(text):
    audio, sounds = speech(text, 0.0)
    assert len(add_pauses(audio, sounds, RATE)[0]) == len(audio)


def test_blending_voices():
    voices = {"low": np.zeros(2), "high": np.ones(2)}
    assert blend_voices("high", voices).tolist() == [1, 1]
    assert blend_voices("low:3 + high:1", voices).tolist() == [0.25, 0.25]
    with pytest.raises(ValueError, match="nobody"):
        blend_voices("low+nobody", voices)
