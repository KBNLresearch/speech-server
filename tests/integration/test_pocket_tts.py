"""Integration tests for PocketTTSProvider — requires real model download.

Run with: pytest -m integration
Skipped by default (CI uses fast suite only).
"""

import pytest

from app.core.concurrency import init_semaphore
from app.providers.pocket_timing import text_words
from app.providers.pocket_tts import PocketTTSProvider
from app.schemas.audio import SynthesisParams
from tests.helpers.audio import assert_valid_pcm, pcm_duration_seconds

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
def _semaphore() -> None:
    init_semaphore(1)  # synthesize() runs inference through the semaphore


@pytest.fixture
async def pocket() -> PocketTTSProvider:
    p = PocketTTSProvider()
    await p.load()
    return p


async def test_health_ready(pocket: PocketTTSProvider) -> None:
    assert await pocket.health() is True


async def test_list_voices_nonempty_and_shaped(pocket: PocketTTSProvider) -> None:
    voices = await pocket.list_voices()
    assert len(voices) >= 1
    for v in voices:
        assert v.identifier.startswith("urn:readium:tts:pocket:")
        assert v.name and v.language
        assert v.provider == "pocket"
        assert v.quality is not None


async def test_voiceuri_unique(pocket: PocketTTSProvider) -> None:
    ids = [v.identifier for v in await pocket.list_voices()]
    assert len(ids) == len(set(ids))


async def test_synthesize_returns_valid_pcm(pocket: PocketTTSProvider) -> None:
    v = (await pocket.list_voices())[0]
    params = SynthesisParams(
        text="Hello world, this is a test.",
        ssml=False,
        language="en-US",
        voice_uri=v.identifier,
        speed=1.0,
        pitch=None,
    )
    result = await pocket.synthesize(params)
    assert_valid_pcm(result)
    assert result.sample_rate == 24000


async def test_longer_text_yields_more_audio(pocket: PocketTTSProvider) -> None:
    v = (await pocket.list_voices())[0]

    def params(text: str) -> SynthesisParams:
        return SynthesisParams(
            text=text,
            ssml=False,
            language=None,
            voice_uri=v.identifier,
            speed=1.0,
            pitch=None,
        )

    short = await pocket.synthesize(params("Hi."))
    long_ = await pocket.synthesize(params("Hi. " * 20))
    assert pcm_duration_seconds(long_) > pcm_duration_seconds(short)


@pytest.mark.skip(
    reason=(
        "PocketTTS has no native speed parameter — generate_audio() does not accept rate. "
        "Speed via ffmpeg atempo post-processing is not yet implemented."
    )
)
async def test_speed_affects_duration(pocket: PocketTTSProvider) -> None: ...


async def test_default_models_speak_en_fr_nl(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.config.settings import settings

    monkeypatch.setattr(settings, "languages", "en,fr,nl")
    p = PocketTTSProvider()
    await p.load()
    voices = await p.list_voices()
    for lang, text in [
        ("en", "Hello world."),
        ("fr", "Bonjour le monde."),
        ("nl", "Hallo wereld."),
    ]:
        v = next(v for v in voices if v.language.startswith(lang))
        result = await p.synthesize(
            SynthesisParams(
                text=text,
                ssml=False,
                language=None,
                voice_uri=v.identifier,
                speed=1.0,
                pitch=None,
            )
        )
        assert_valid_pcm(result)
        assert result.sample_rate == 24000


def text_words_of(text: str) -> list[str]:
    return [text[s:e] for s, e, _ in text_words(text)]


async def test_boundaries_cover_every_word_dutch(pocket: PocketTTSProvider) -> None:
    text = "Er waren 22 mensen, zei hij. Het weer is mooi vandaag, en we gaan naar het strand."
    voice = next(
        (v for v in await pocket.list_voices() if "nl" in {v.language.split("-")[0].lower()}),
        None,
    )
    if voice is None:
        pytest.skip("no Dutch voice installed (set LANGUAGES to include nl)")
    params = SynthesisParams(
        text=text,
        ssml=False,
        language="nl-NL",
        voice_uri=voice.identifier,
        speed=1.0,
        pitch=None,
    )
    result = await pocket.synthesize(params)
    assert_valid_pcm(result)
    marks = result.boundaries
    duration = pcm_duration_seconds(result)

    # Every word is placed, in order, on its own text.
    spoken = [text[m.charIndex : m.charIndex + m.charLength] for m in marks]
    assert spoken == text_words_of(text)
    starts = [m.elapsedTime for m in marks]
    assert starts == sorted(starts)
    assert 0.0 <= starts[0] and starts[-1] < duration
