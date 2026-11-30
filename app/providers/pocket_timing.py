"""Map PocketTTS word timestamps onto the request text as Web Speech boundary marks.

pocket_tts_timestamped returns one entry per spoken word, with the word spelled as it appears in
the input text (punctuation removed, case kept) and the time it starts in the audio. Readium needs
(charIndex, charLength, elapsedTime) into the original text, so each word is located in the text,
in order. Pure functions only: no model, no torch — this is unit-tested directly.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence

from app.schemas.audio import TimingMark

# A word as the fork tokenizes it: letters/digits, optionally joined by an inner hyphen or
# apostrophe ("e-mail", "Jan's"). Edge punctuation is never part of a word, matching the fork.
_WORD = re.compile(r"[^\W_]+(?:['’\-][^\W_]+)*")


def _fold(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold()


def text_words(text: str) -> list[tuple[int, int, str]]:
    """(start, end, folded) for every word in `text`, in order. Same rule as the fork's output,
    so `len(text_words(text))` is how many words a complete alignment should return."""
    return [(m.start(), m.end(), _fold(m.group())) for m in _WORD.finditer(text)]


def align_words(text: str, words: Sequence[tuple[str, float]]) -> list[TimingMark]:
    """Place each (word, start_time) from the model into `text`, in order.

    The model may skip a word (the fork's alignment occasionally drops one); that word gets no
    mark, and matching resumes at the next word, so the remaining marks stay correct. A model word
    that cannot be found after the current position is ignored rather than matched out of order.
    charIndex/charLength index into `text` exactly as given."""
    spans = text_words(text)
    marks: list[TimingMark] = []
    cursor = 0
    for word, start_time in words:
        key = _fold(word)
        for idx in range(cursor, len(spans)):
            start, end, folded = spans[idx]
            if folded == key:
                marks.append(
                    TimingMark(
                        name="word",
                        charIndex=start,
                        charLength=end - start,
                        elapsedTime=start_time,
                    )
                )
                cursor = idx + 1
                break
    return marks
