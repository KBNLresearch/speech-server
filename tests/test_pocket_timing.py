"""PocketTTS word timing — alignment rules and the regenerate-on-missing-words loop.

No model is loaded: align_words is pure, and _generate_timed takes any object with the fork's
generate_audio_with_timestamps shape.
"""

from types import SimpleNamespace
from typing import Any

import pytest

from app.core.circuit_breaker import CircuitBreakerRegistry
from app.core.synthesizer import Synthesizer
from app.providers import pocket_tts
from app.providers.pocket_timing import align_words, text_words
from app.providers.pocket_tts import PocketTTSProvider, _generate_timed
from app.schemas.audio import AudioResult, SynthesisParams, TimingMark
from app.schemas.utterance import SynthesizeRequest


def _spans(text: str, marks: list[TimingMark]) -> list[str]:
    return [text[m.charIndex : m.charIndex + m.charLength] for m in marks]


# ── align_words ──────────────────────────────────────────────────────────────


def test_places_words_in_order_with_offsets() -> None:
    text = "Er waren 22 mensen, zei hij."
    words = [("Er", 0.0), ("waren", 0.4), ("22", 0.6), ("mensen", 3.0), ("zei", 3.5), ("hij", 4.0)]
    marks = align_words(text, words)
    assert _spans(text, marks) == ["Er", "waren", "22", "mensen", "zei", "hij"]
    assert [m.elapsedTime for m in marks] == [0.0, 0.4, 0.6, 3.0, 3.5, 4.0]
    assert all(m.name == "word" for m in marks)


def test_punctuation_is_not_part_of_the_mark() -> None:
    text = "Hallo, wereld!"
    marks = align_words(text, [("Hallo", 0.0), ("wereld", 0.5)])
    assert _spans(text, marks) == ["Hallo", "wereld"]


def test_inner_hyphen_and_apostrophe_stay_in_one_word() -> None:
    text = "de e-mail van Jan's team"
    marks = align_words(text, [("de", 0), ("e-mail", 1), ("van", 2), ("Jan's", 3), ("team", 4)])
    assert _spans(text, marks) == ["de", "e-mail", "van", "Jan's", "team"]


def test_repeated_words_map_to_successive_occurrences() -> None:
    text = "dat is dat"
    marks = align_words(text, [("dat", 0.0), ("is", 0.2), ("dat", 0.4)])
    assert [m.charIndex for m in marks] == [0, 4, 7]


def test_skipped_word_does_not_shift_later_marks() -> None:
    # The model dropped "hij" — later words must still land on their own text.
    text = "Er waren 22 mensen, zei hij. Het weer is mooi."
    words = [("Er", 0.0), ("waren", 0.4), ("22", 0.6), ("mensen", 3.0), ("zei", 3.5)]
    marks = align_words(text, words)
    assert _spans(text, marks) == ["Er", "waren", "22", "mensen", "zei"]


def test_model_word_not_in_text_is_ignored() -> None:
    text = "Goed zo"
    marks = align_words(text, [("Goed", 0.0), ("bogus", 0.2), ("zo", 0.4)])
    assert _spans(text, marks) == ["Goed", "zo"]


def test_out_of_order_model_word_is_not_matched_backwards() -> None:
    text = "een twee drie"
    marks = align_words(text, [("drie", 0.0), ("een", 0.2)])
    assert _spans(text, marks) == ["drie"]


def test_match_is_case_and_unicode_insensitive() -> None:
    text = "Ruimte, één ZEE"
    marks = align_words(text, [("ruimte", 0.0), ("Één", 0.3), ("zee", 0.6)])
    assert _spans(text, marks) == ["Ruimte", "één", "ZEE"]


def test_offsets_index_the_original_text_with_leading_text() -> None:
    text = "  Hallo"  # the synthesizer adds its own shift; align_words indexes what it is given
    marks = align_words(text, [("Hallo", 0.0)])
    assert marks[0].charIndex == 2


def test_text_words_matches_fork_tokenization_count() -> None:
    # The fork returned 10 words for this text; the regex must count the same 10.
    text = "Dat is 's avonds, de e-mail van Jan's team, nu!"
    assert len(text_words(text)) == 10


# ── _generate_timed ──────────────────────────────────────────────────────────


class _FakeModel:
    """Yields one scripted timestamped result per call; records how often it was called."""

    def __init__(self, results: list[list[tuple[str, float]]]) -> None:
        self._results = list(results)
        self.calls = 0

    def generate_audio_with_timestamps(self, state: Any, text: str) -> Any:
        self.calls += 1
        words = self._results.pop(0)
        audio = SimpleNamespace(name=f"audio-{self.calls}")
        return SimpleNamespace(
            audio=audio,
            words=[SimpleNamespace(word=w, start_time=t) for w, t in words],
        )


def test_complete_first_attempt_is_not_regenerated() -> None:
    model = _FakeModel([[("Hallo", 0.0), ("wereld", 0.5)]])
    audio, marks = _generate_timed(model, None, "Hallo wereld")
    assert model.calls == 1
    assert audio.name == "audio-1"
    assert _spans("Hallo wereld", marks) == ["Hallo", "wereld"]


def test_partial_alignment_regenerates_and_keeps_the_complete_attempt() -> None:
    model = _FakeModel([[("Hallo", 0.0)], [("Hallo", 0.0), ("wereld", 0.5)]])
    audio, marks = _generate_timed(model, None, "Hallo wereld")
    assert model.calls == 2
    assert audio.name == "audio-2"  # audio and marks come from the same attempt
    assert len(marks) == 2


def test_gives_up_after_limit_and_returns_the_best_partial_attempt() -> None:
    attempts = [[("Hallo", 0.0)], [("Hallo", 0.0), ("wereld", 0.5)], [("Hallo", 0.0)]]
    model = _FakeModel(attempts)
    audio, marks = _generate_timed(model, None, "Hallo wereld prachtig")
    assert model.calls == pocket_tts._TIMING_ATTEMPTS
    assert audio.name == "audio-2"  # the attempt with the most placed words
    assert len(marks) == 2


def test_empty_text_needs_no_regeneration() -> None:
    model = _FakeModel([[]])
    _, marks = _generate_timed(model, None, "!!!")
    assert model.calls == 1
    assert marks == []


# ── provider and synthesizer contract ────────────────────────────────────────


def test_pocket_advertises_boundaries() -> None:
    assert PocketTTSProvider.default_controls.boundary is True


class _TimedProvider:
    """Stub provider returning fixed marks for the text it was given (already stripped)."""

    id = "stub"
    default_controls = SimpleNamespace(boundary=True)

    async def synthesize(self, params: SynthesisParams) -> AudioResult:
        return AudioResult(
            pcm=b"\x00\x00",
            sample_rate=24000,
            boundaries=align_words(params.text, [("Hallo", 0.0)]),
        )


class _Catalog:
    def resolve(self, identifier: str) -> tuple[Any, Any]:
        return _TimedProvider(), SimpleNamespace(identifier="urn:readium:tts:stub:v")


@pytest.mark.parametrize(
    ("raw", "expected_index"),
    [("Hallo", 0), ("   Hallo", 3), ("\n  Hallo wereld", 3)],
)
async def test_synthesizer_offsets_index_the_request_text(raw: str, expected_index: int) -> None:
    synth = Synthesizer(_Catalog(), CircuitBreakerRegistry(["stub"], 5, 30.0))  # type: ignore[arg-type]
    request = SynthesizeRequest(text=raw, voice="x", boundary=True)
    _, _, marks, supported = await synth.synthesize(request)
    assert supported is True
    assert len(marks) == 1
    assert marks[0].charIndex == expected_index
    assert raw[marks[0].charIndex : marks[0].charIndex + marks[0].charLength] == "Hallo"
