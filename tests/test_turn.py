import numpy as np
import pytest

from wingman.turn import FRAME, Event, TurnTracker, frames

SILENCE = np.zeros(FRAME, dtype=np.float32)


def feed(tracker, probability, ms, wingman_talking=False):
    """Feed frames of one probability and collect the events."""
    events = [tracker.push(SILENCE, probability, wingman_talking) for _ in range(frames(ms))]
    return [event for event in events if event]


def test_a_whole_turn():
    tracker = TurnTracker()
    assert feed(tracker, 0.0, 1000) == []
    assert feed(tracker, 0.9, 500) == [Event.STARTED]
    assert feed(tracker, 0.0, 200) == [Event.QUIET, Event.PAUSED]


def test_a_click_is_not_speech():
    tracker = TurnTracker()
    assert feed(tracker, 0.9, 64) + feed(tracker, 0.0, 200) == []


def test_interrupting_takes_longer_than_starting():
    assert feed(TurnTracker(), 0.9, 160, wingman_talking=True) == []
    assert feed(TurnTracker(), 0.9, 300, wingman_talking=True) == [Event.STARTED]


def test_the_start_of_the_first_word_is_kept():
    tracker = TurnTracker()
    feed(tracker, 0.0, 2000)
    feed(tracker, 0.9, 96)
    assert len(tracker.audio()) >= 16 * (TurnTracker.LEAD_IN_MS + 96)


def test_talking_again_resets_the_pause():
    tracker = TurnTracker()
    feed(tracker, 0.9, 300)
    assert feed(tracker, 0.0, 128) == [Event.QUIET]
    feed(tracker, 0.9, 100)
    assert feed(tracker, 0.0, 200) == [Event.QUIET, Event.PAUSED]


@pytest.mark.parametrize(("finished", "waits_ms"), [(0.05, 1900), (0.45, 1100)])
def test_unfinished_sentences_get_more_time(finished, waits_ms):
    tracker = TurnTracker()
    feed(tracker, 0.9, 300)
    feed(tracker, 0.0, 192)
    assert not tracker.judge(finished)
    assert Event.ENDED not in feed(tracker, 0.0, waits_ms - 192 - 100)
    assert Event.ENDED in feed(tracker, 0.0, 200)


def test_a_finished_sentence_is_answered_at_once():
    assert TurnTracker().judge(0.9)
