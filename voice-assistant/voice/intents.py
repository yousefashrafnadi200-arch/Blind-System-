"""Fixed-command intent matching: Arabic normalization + fuzzy exemplars.

No LLM and no extra model: the vocabulary lives in ``voice/commands.json`` and
each command is described by a list of spoken variations. Matching uses
RapidFuzz character ratios (typo tolerance) plus token ratios (word order),
and a mild length penalty stops a short phrase from scoring a perfect 1.0
against a longer phrase that merely contains it.

The module never guesses. A literal exemplar is answered immediately with
confidence 1.0; everything else must clear ``threshold`` *and* beat the
runner-up by ``min_margin``, otherwise it returns ``status="uncertain"`` so the
assistant asks the user to repeat. Configured ``reject_phrases`` (the
assistant's own greeting, thanks, small talk) win ties against commands, so
"what do you need" is not accepted as "what do you see".
"""

from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from rapidfuzz import fuzz

from common.contract import FeatureResult, error, ok, uncertain

from .config import CONFIG, IntentConfig

# Characters that survive NFKD but should not matter when matching.
_CHAR_MAP = str.maketrans(
    {
        "ة": "ه",  # ta marbuta -> ha
        "ى": "ي",  # alef maqsura -> ya
        "ی": "ي",  # Persian yeh
        "ک": "ك",  # Persian kaf
        "ء": "",  # standalone hamza
        "\u0640": "",  # tatweel (kashida)
        "\u200c": "",  # ZWNJ
        "\u200d": "",  # ZWJ
    }
)

# Arabic-Indic and Persian digits -> ASCII (the assistant speaks ASCII digits).
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")

# English contractions are expanded so "what's" and "what is" are the same.
_CONTRACTIONS = {
    "whats": "what is",
    "whos": "who is",
    "wheres": "where is",
    "thats": "that is",
    "theres": "there is",
    "im": "i am",
    "ive": "i have",
}

CANCEL_REPLY = {"ar": "تمام، لغيت.", "en": "Okay, cancelled."}
UNCERTAIN_REPLY = {"ar": "مش متأكد، ممكن تعيد؟", "en": "I'm not sure, could you repeat?"}


class IntentConfigError(RuntimeError):
    """commands.json is missing, malformed, or ambiguous."""


def normalize(text: str) -> str:
    """Normalize Arabic/English text for matching.

    * NFKD + combining-mark removal: diacritics (tashkeel), hamza carriers
      (أ إ آ ؤ ئ), Persian presentation forms.
    * ta marbuta -> ha, alef maqsura -> ya, standalone hamza removed.
    * Arabic-Indic digits -> ASCII, punctuation/symbols -> space.
    * lowercase, expand common English contractions.
    """
    if not text:
        return ""
    decomposed = unicodedata.normalize("NFKD", text)
    without_marks = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    without_apostrophes = without_marks.replace("'", "").replace("\u2019", "")
    mapped = without_apostrophes.translate(_CHAR_MAP).translate(_DIGITS)
    spaced = "".join(ch if ch.isalnum() else " " for ch in mapped)
    tokens = [token for token in spaced.lower().split() if token]
    return " ".join(_CONTRACTIONS.get(token, token) for token in tokens)


@dataclass(frozen=True)
class CommandSpec:
    """One command from commands.json.

    ``argument`` commands take a free-text name ("no, this is Karim"). A spoken
    argument cannot be listed in the vocabulary, so the matcher accepts any
    sentence that *starts with* one of their phrases and hands the rest to the
    feature adapter.
    """

    id: str
    feature: str
    reply: dict[str, str]
    phrases: tuple[str, ...]
    normalized: tuple[str, ...]
    argument: bool = False


def load_commands(path: str | Path | None = None) -> list[CommandSpec]:
    """Read and validate the command vocabulary.

    Raises :class:`IntentConfigError` with a message that names the offending
    command, so a typo in the JSON does not fail silently at runtime.
    """
    commands_path = Path(path or CONFIG.intents.commands_file)
    if not commands_path.exists():
        raise IntentConfigError(f"commands file not found: {commands_path}")

    try:
        data = json.loads(commands_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise IntentConfigError(f"{commands_path.name} is not valid JSON: {exc}") from exc
    except OSError as exc:
        raise IntentConfigError(f"cannot read {commands_path}: {exc}") from exc

    raw_commands = data.get("commands") if isinstance(data, dict) else None
    if not isinstance(raw_commands, list) or not raw_commands:
        raise IntentConfigError(f"{commands_path.name}: expected a non-empty 'commands' list")

    specs: list[CommandSpec] = []
    phrase_owner: dict[str, str] = {}
    seen_ids: set[str] = set()

    for index, raw in enumerate(raw_commands, start=1):
        where = f"{commands_path.name}: command #{index}"
        if not isinstance(raw, dict):
            raise IntentConfigError(f"{where} must be an object")

        command_id = raw.get("id")
        if not isinstance(command_id, str) or not command_id.strip():
            raise IntentConfigError(f"{where} needs a non-empty string 'id'")
        command_id = command_id.strip()
        if command_id in seen_ids:
            raise IntentConfigError(f"{where}: duplicate id {command_id!r}")
        seen_ids.add(command_id)

        failure = raw.get("feature")
        if not isinstance(failure, str) or not failure.strip():
            raise IntentConfigError(f"{where} ({command_id}) needs a non-empty 'feature'")
        feature = failure.strip()

        reply = raw.get("reply")
        if not isinstance(reply, dict) or not all(
            isinstance(reply.get(lang), str) and reply[lang].strip() for lang in ("ar", "en")
        ):
            raise IntentConfigError(
                f"{where} ({command_id}) needs 'reply' with non-empty 'ar' and 'en'"
            )

        argument = raw.get("argument", False)
        if not isinstance(argument, bool):
            raise IntentConfigError(f"{where} ({command_id}) 'argument' must be true or false")

        phrases = raw.get("phrases")
        if not isinstance(phrases, list) or not phrases:
            raise IntentConfigError(f"{where} ({command_id}) needs a non-empty 'phrases' list")
        normalized: list[str] = []
        for phrase in phrases:
            if not isinstance(phrase, str):
                raise IntentConfigError(f"{where} ({command_id}) has a non-string phrase")
            value = normalize(phrase)
            if value and value not in normalized:
                normalized.append(value)
        if not normalized:
            raise IntentConfigError(f"{where} ({command_id}) has no matchable phrases")

        for value in normalized:
            owner = phrase_owner.get(value)
            if owner is not None and owner != command_id:
                raise IntentConfigError(
                    f"{where}: phrase {value!r} is already used by {owner!r} "
                    "(commands would be ambiguous)"
                )
            phrase_owner[value] = command_id

        specs.append(
            CommandSpec(
                id=command_id,
                feature=feature,
                reply={"ar": reply["ar"].strip(), "en": reply["en"].strip()},
                phrases=tuple(phrases),
                normalized=tuple(normalized),
                argument=argument,
            )
        )

    return specs


def _similarity(query: str, exemplar: str) -> float:
    """Score in [0, 1] for one normalized query/exemplar pair.

    Three complementary signals:

    * ``fuzz.ratio`` - character-level, tolerant of typos and ASR misspellings.
    * ``fuzz.token_sort_ratio`` - same words in any order.
    * ``fuzz.token_set_ratio`` - extra/missing words; weighted by how similar
      the two word counts are, because token-set alone returns 1.0 whenever one
      phrase is a subset of the other (e.g. "what is this" inside "what is
      this place"), which would make different commands tie at 1.0.

    Only a literal equality scores 1.0; the caller handles that case before
    fuzzy matching.
    """
    if not query or not exemplar:
        return 0.0
    if query == exemplar:
        return 1.0

    query_tokens = query.split()
    exemplar_tokens = exemplar.split()
    length_ratio = min(len(query_tokens), len(exemplar_tokens)) / max(
        len(query_tokens), len(exemplar_tokens)
    )
    char_score = fuzz.ratio(query, exemplar) / 100.0
    order_score = fuzz.token_sort_ratio(query, exemplar) / 100.0
    coverage_score = fuzz.token_set_ratio(query, exemplar) / 100.0 * (0.90 + 0.10 * length_ratio)
    return max(char_score, order_score, coverage_score)


def _decision_confidence(best: float, second: float, cfg: IntentConfig) -> float:
    """Confidence in the *decision*, not just in the top score.

    A 0.96-vs-0.95 near-tie is not a confident answer, so when the margin rule
    fails the score is scaled down towards 0.5 at a perfect tie. Callers that
    only look at ``confidence`` therefore cannot mistake an ambiguous match for
    a certain one.
    """
    gap = best - second
    if best < cfg.threshold or gap >= cfg.min_margin:
        return best
    if cfg.min_margin <= 0:
        return best
    return best * (0.5 + 0.5 * max(0.0, gap) / cfg.min_margin)


class IntentMatcher:
    """Match one utterance to one of the fixed commands."""

    def __init__(
        self,
        cfg: IntentConfig | None = None,
        commands: list[CommandSpec] | None = None,
    ) -> None:
        self.cfg = cfg or CONFIG.intents
        self.commands = commands if commands is not None else load_commands(self.cfg.commands_file)
        self._cancel = {normalize(phrase) for phrase in self.cfg.cancel_phrases}
        self._cancel.discard("")
        # Same fuzzy scorer as the commands, but these can never be an intent.
        self._rejects: tuple[tuple[str, str], ...] = tuple(
            (phrase, normalize(phrase))
            for phrase in self.cfg.reject_phrases
            if normalize(phrase)
        )
        # Literal exemplars answer immediately: no fuzzy score can reach 1.0,
        # so a phrase written in commands.json must never lose to a longer
        # phrase from another command that happens to contain its words.
        self._exact: dict[str, CommandSpec] = {
            phrase: command for command in self.commands for phrase in command.normalized
        }
        # Commands that take a spoken argument (a person's name) accept any
        # sentence that starts with one of their phrases. The rest of the
        # sentence is the argument, which cannot be listed in the vocabulary.
        self._argument_prefixes: tuple[tuple[str, CommandSpec], ...] = tuple(
            sorted(
                (
                    (phrase, command)
                    for command in self.commands
                    if command.argument
                    for phrase in command.normalized
                ),
                key=lambda pair: len(pair[0]),
                reverse=True,
            )
        )

    def _argument_match(self, normalized: str) -> tuple[str, CommandSpec] | None:
        """Longest argument-command phrase that prefixes ``normalized``.

        An exact word prefix wins; a cue that is one ASR typo away is accepted
        as long as the rest of the sentence (the name) is still there, so
        "احفض الشخص ده اسمه كريم" is not mistaken for a correction.
        """
        for phrase, command in self._argument_prefixes:
            if normalized == phrase or normalized.startswith(phrase + " "):
                return phrase, command
        tokens = normalized.split()
        for phrase, command in self._argument_prefixes:
            cue = phrase.split()
            if len(tokens) <= len(cue):
                continue
            score = fuzz.ratio(" ".join(tokens[: len(cue)]), phrase) / 100.0
            if score >= self.cfg.argument_prefix_min_score:
                return phrase, command
        return None

    def explain(self, text: str) -> list[tuple[str, float]]:
        """All command scores, highest first (used by the CLI and tests)."""
        normalized = normalize(text)
        if not normalized:
            return []
        scored = []
        for command in self.commands:
            best = max(
                (_similarity(normalized, exemplar) for exemplar in command.normalized),
                default=0.0,
            )
            scored.append((command.id, best))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return [(command_id, round(score, 4)) for command_id, score in scored]

    def _best_reject(self, normalized: str) -> tuple[str, float]:
        """Closest configured non-command (greeting, thanks, small talk)."""
        best_phrase, best_score = "", 0.0
        for phrase, value in self._rejects:
            score = _similarity(normalized, value)
            if score > best_score:
                best_phrase, best_score = phrase, score
        return best_phrase, best_score

    def match(self, text: str) -> FeatureResult:
        """Return the contract dict for an utterance."""
        raw = text or ""
        normalized = normalize(raw)
        if not normalized:
            return error("empty text: nothing to match")

        if normalized in self._cancel:
            return ok(
                {
                    "intent": "cancel",
                    "text": raw,
                    "normalized": normalized,
                    "feature": "control",
                    "reply": CANCEL_REPLY,
                    "match": "exact",
                },
                1.0,
            )

        exact = self._exact.get(normalized)
        if exact is not None:
            return ok(
                {
                    "intent": exact.id,
                    "text": raw,
                    "normalized": normalized,
                    "feature": exact.feature,
                    "reply": exact.reply,
                    "score": 1.0,
                    "match": "exact",
                },
                1.0,
            )

        argument = self._argument_match(normalized)
        if argument is not None:
            phrase, command = argument
            return ok(
                {
                    "intent": command.id,
                    "text": raw,
                    "normalized": normalized,
                    "feature": command.feature,
                    "reply": command.reply,
                    "score": 1.0,
                    "match": "prefix",
                    "argument": normalized[len(phrase) :].strip(),
                },
                1.0,
            )

        ranked = self.explain(raw)
        if not ranked:
            return uncertain(
                {
                    "intent": None,
                    "text": raw,
                    "normalized": normalized,
                    "candidates": [],
                    "reply": UNCERTAIN_REPLY,
                    "match": "none",
                },
                0.0,
            )

        best_id, best_score = ranked[0]
        second_score = ranked[1][1] if len(ranked) > 1 else 0.0
        candidates = [{"intent": cid, "score": score} for cid, score in ranked[:3]]
        payload = {
            "intent": None,
            "text": raw,
            "normalized": normalized,
            "candidates": candidates,
            "reply": UNCERTAIN_REPLY,
            "match": "none",
        }

        reject_phrase, reject_score = self._best_reject(normalized)
        if reject_score >= self.cfg.threshold and reject_score >= best_score:
            payload["match"] = "reject"
            payload["reject"] = reject_phrase
            return uncertain(payload, reject_score)

        if best_score < self.cfg.threshold:
            return uncertain(payload, best_score)
        if best_score - second_score < self.cfg.min_margin:
            return uncertain(payload, _decision_confidence(best_score, second_score, self.cfg))

        command = next(spec for spec in self.commands if spec.id == best_id)
        return ok(
            {
                "intent": command.id,
                "text": raw,
                "normalized": normalized,
                "feature": command.feature,
                "reply": command.reply,
                "score": round(best_score, 4),
                "match": "fuzzy",
            },
            best_score,
        )


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Match an utterance to a fixed command.")
    parser.add_argument("--text", action="append", default=[], help="utterance (repeatable)")
    parser.add_argument("--debug", action="store_true", help="show every command score")
    args = parser.parse_args(argv)

    if not args.text:
        parser.print_help()
        return 2

    try:
        matcher = IntentMatcher()
    except IntentConfigError as exc:
        print(f"config error: {exc}")
        return 2

    for text in args.text:
        print(f"\n--- {text}")
        print(f"normalized: {normalize(text)}")
        ranked = matcher.explain(text)
        limit = len(ranked) if args.debug else min(3, len(ranked))
        print("scores:", " | ".join(f"{cid}={score:.3f}" for cid, score in ranked[:limit]))
        result = matcher.match(text)
        print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
