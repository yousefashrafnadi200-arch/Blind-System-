"""Turn "remember this person, his name is Karim" into a safe folder name.

The voice pipeline only hears one utterance, so the person's name has to be
part of the same sentence. This module extracts it in Arabic and English,
refuses anything that is probably not a name (``this is a new person``), and
sanitizes the result before it is used as a folder under ``Faces/``.

Keeping this logic free of OpenCV/InsightFace means it is unit-tested without a
camera, and the same parser is reused by both the *teach* and *correct* commands.
"""

from __future__ import annotations

import re

from .intents import normalize

# Words that may follow the marker but are not a name. A remainder made only of
# these is rejected, so "this is a new person" or "لا ده مش كذا" never becomes a
# folder called "new person" / "مش كذا".
_NOT_A_NAME = frozenset(
    {
        "a",
        "an",
        "the",
        "person",
        "people",
        "someone",
        "somebody",
        "stranger",
        "new",
        "unknown",
        "face",
        "guy",
        "man",
        "woman",
        "please",
        "him",
        "her",
        "شخص",
        "شخصين",
        "حد",
        "واحد",
        "واحده",
        "واحدة",
        "جديد",
        "جديده",
        "جديدة",
        "جديدين",
        "مش",
        "كذا",
        "كده",
        "كدا",
        "هو",
        "هي",
        "ده",
        "دي",
        "مين",
        "ايه",
        "إيه",
        "اسم",
        "بس",
        "معرفش",
    }
)

# Relationship words that may sit between the marker and the name:
# "this is my friend Karim" / "ده صاحبي كريم" -> "Karim".
_NAME_PREFIXES = frozenset(
    {
        "my",
        "our",
        "friend",
        "friends",
        "brother",
        "sister",
        "colleague",
        "teacher",
        "صاحبي",
        "صديقي",
        "زميلي",
        "اخويا",
        "اختي",
        "ابن",
        "ابني",
        "بنت",
        "بنتي",
        "الست",
        "الراجل",
        "الطفل",
        "الطفله",
        "الطفلة",
        "المدير",
        "المدرسه",
        "المدرسة",
    }
)

# Trailing politeness is dropped from a captured name.
_TRAILING_FILLER = frozenset(
    {
        "please",
        "thanks",
        "thank",
        "you",
        "من",
        "فضلك",
        "لو",
        "سمحت",
        "بليز",
    }
)

# Multi-token markers, written in the matcher's normalized form. The last
# marker in the sentence wins, so "remember this guy, his name is Karim" keeps
# Karim and not "guy his name is Karim".
_MARKERS: tuple[tuple[str, ...], ...] = (
    ("اسمه",),
    ("اسمها",),
    ("اسمهم",),
    ("باسم",),
    ("بإسم",),
    ("اسمو",),
    ("اسما",),
    ("his", "name", "is"),
    ("her", "name", "is"),
    ("their", "name", "is"),
    ("name", "is"),
    ("named",),
    ("called",),
    ("this", "is"),
    ("he", "is"),
    ("she", "is"),
    ("call", "him"),
    ("call", "her"),
    # Bare demonstratives are markers only when something follows them, which
    # the remainder check below already enforces: "remember this person" ends
    # with "ده" and therefore captures nothing.
    ("ده",),
    ("دي",),
)

_PUNCTUATION = ".,!?؟،؛:؛\"'«»()[]{}"
# Windows forbids these in a folder name; spaces and Arabic/Latin letters are
# kept so the database returns the name exactly as the user said it.
_FORBIDDEN = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_RESERVED = {
    "con",
    "prn",
    "aux",
    "nul",
    *(f"com{i}" for i in range(1, 10)),
    *(f"lpt{i}" for i in range(1, 10)),
}


def _clean_token(token: str) -> str:
    return token.strip(_PUNCTUATION + " ")


def extract_name(text: str) -> str | None:
    """Return the spoken name, or ``None`` when the sentence has none.

    Only text *after* the last name marker is considered, at most three words
    are kept, and a remainder made of filler words is rejected. The returned
    name is display-ready ("محمد علي", "Karim"), not normalized.
    """
    raw_tokens = [token for token in (text or "").split() if token]
    if not raw_tokens:
        return None
    # A raw token can normalize to several words ("لأ،ده" -> "لا ده",
    # "what's" -> "what is"). Keep the mapping so a marker that ends inside a
    # raw token still hands the *next* raw token to the name parser.
    normalized: list[str] = []
    owner: list[int] = []
    for index, token in enumerate(raw_tokens):
        pieces = normalize(token).split()
        normalized.extend(pieces)
        owner.extend([index] * len(pieces))

    start: int | None = None
    for index in range(len(normalized)):
        for marker in _MARKERS:
            end = index + len(marker)
            if tuple(normalized[index:end]) == marker:
                start = end
    if start is None or start == 0:
        return None
    start_raw = owner[start - 1] + 1
    if start_raw >= len(raw_tokens):
        return None

    words = [_clean_token(token) for token in raw_tokens[start_raw:]]
    words = [word for word in words if word]

    # Drop leading relationship words, then trailing "please".
    while words and normalize(words[0]) in _NAME_PREFIXES:
        words.pop(0)
    while words and normalize(words[-1]) in _TRAILING_FILLER:
        words.pop()
    words = words[:3]
    if not words:
        return None

    if any(normalize(word) in _NOT_A_NAME for word in words):
        return None
    if any(normalize(word).isdigit() for word in words):
        return None

    name = " ".join(words).strip()
    if not 2 <= len(name) <= 40:
        return None
    if not any(character.isalpha() for character in name):
        return None
    return name


def folder_name(name: str) -> str:
    """Sanitize a display name for use as a folder under ``Faces/``.

    Spaces stay in the folder name, so the face database returns exactly the
    name that was spoken instead of ``محمد_علي``.
    """
    sanitized = _FORBIDDEN.sub("_", str(name or "")).strip(" .")
    sanitized = re.sub(r"\s+", " ", sanitized)
    if not sanitized or sanitized in {".", ".."}:
        raise ValueError("empty name after sanitizing")
    if sanitized.split(".")[0].casefold() in _RESERVED:
        sanitized = f"_{sanitized}"
    return sanitized[:40]
