"""Intent matching: normalization, vocabulary validation, and the no-guess rule.

Two properties matter more than raw recall:

* a phrase written in ``commands.json`` always finds its own command;
* a fuzzy match is never reported as ``ok`` for the *wrong* command. When the
  score is low (or two commands are close) the result is ``uncertain`` and
  carries the "not sure, repeat?" reply.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from voice.config import IntentConfig
from voice.intents import (
    CANCEL_REPLY,
    UNCERTAIN_REPLY,
    CommandSpec,
    IntentConfigError,
    IntentMatcher,
    load_commands,
    normalize,
)

# --------------------------------------------------------------------------- #
# Held-out data: none of these strings appears in commands.json. They imitate
# what a user (or Whisper) would actually say.
# --------------------------------------------------------------------------- #
HELD_OUT: dict[str, tuple[str, ...]] = {
    "read_text": (
        "ممكن تقرالي اللي مكتوب",
        "اقرا اللي في الشاشة",
        "وريني اللي في الورقة",
        "read this line",
        "tell me what is written",
        "can you read that paper",
        "read the words on the page",
        "what does the paper say",
        "please read it to me",
    ),
    "identify_person": (
        "دا مين",
        "قولي مين اللي معايا",
        "مين اللي بيتكلم",
        "مين اللي جانبك",
        "مين اللي في الاوضة",
        "who is standing there",
        "can you tell who this is",
        "who am i speaking to",
        "do you recognize this person",
        "tell me who is standing here",
    ),
    "detect_objects": (
        "ايه اللي حوالين",
        "ايه الحاجات اللي قدامي",
        "شوف ايه ده",
        "ايه الحاجات اللي حواليك",
        "قولي ايه اللي شايفه حواليا",
        "what can you see near me",
        "what are the things around me",
        "what is around here",
        "what objects do you see",
        "list the objects around me",
    ),
    "describe_scene": (
        "وصفلي المكان اللي انا فيه",
        "ايه المكان اللي احنا فيه",
        "فين احنا دلوقتي",
        "ايه نوع المكان اللي احنا فيه",
        "وصفلي المنطقة",
        "describe the place i am in",
        "can you tell me where i am",
        "what does this place look like",
        "tell me about this place",
        "describe where we are",
    ),
    "emergency": (
        "محتاج مساعده حالا",
        "الحقني بسرعة",
        "محتاج مساعدة ضروري",
        "انا في حالة خطر",
        "محتاج اسعاف",
        "i need urgent help",
        "please help me now",
        "call the ambulance",
        "there is an emergency",
        "i am not safe",
    ),
    "device_status": (
        "كام في البطارية",
        "الشحن فيه كام",
        "البطارية خلصت",
        "الشحن ناقص",
        "البطارية فيها شحن",
        "how much battery is left",
        "what percentage is the battery",
        "is the battery full",
        "what is the charge level",
        "how much power is left",
    ),
    "teach_person": (
        "سجللي الشخص ده",
        "احفظه في النظام",
        "خد له صورة وسجله",
        "سجل بياناته عندك",
        "ضيفه على القايمة",
        "احفظ ملامحه",
        "save him in the system",
        "add this guy to the database",
        "learn who this is",
        "keep this person in memory",
        "remember him for later",
    ),
    "correct_person": (
        "لأ انت غلط",
        "الاسم مش صح",
        "ده حد تاني خالص",
        "غلطت في الاسم",
        "ده مش الاسم الصح",
        "that is the wrong guy",
        "no not him",
        "you made a mistake",
        "that name is wrong",
        "i said someone else",
    ),
}

# High-value variants that must always work (they are not in commands.json).
MUST_MATCH: tuple[tuple[str, str], ...] = (
    ("read_text", "اقرا اللي في الورقة"),
    ("read_text", "read that paper for me"),
    ("identify_person", "دا مين"),
    ("identify_person", "can you tell who this is"),
    ("detect_objects", "ايه اللي حوالين"),
    ("detect_objects", "what are the things around me"),
    ("describe_scene", "فين احنا دلوقتي"),
    ("describe_scene", "can you tell me where i am"),
    ("emergency", "الحقني بسرعة"),
    ("emergency", "please help me now"),
    ("device_status", "كام في البطارية"),
    ("device_status", "how much battery is left"),
    ("teach_person", "احفظلي الشخص ده"),
    ("teach_person", "save this person for me"),
    ("teach_person", "احفض الشخص ده اسمه كريم"),  # one ASR typo in the cue
    ("correct_person", "لأ غلط ده كريم"),
    ("correct_person", "no that is not him"),
)

NEGATIVES: tuple[str, ...] = (
    "النهاردة الجو حر",
    "عايز اروح البيت",
    "عامل ايه",
    "ازيك",
    "مافيش حاجة",
    "hello there",
    "play some music",
    "what time is it",
    "what day is it",
    "good morning",
    "open the door",
    "how are you",
    "turn on the light",
    "thanks a lot",
)

EXPECTED_COMMANDS = {
    "read_text": "ocr",
    "identify_person": "face",
    "detect_objects": "objects",
    "describe_scene": "scene",
    "emergency": "emergency",
    "device_status": "device",
    "describe_emotion": "emotion",
    "teach_person": "face_teach",
    "correct_person": "face_correct",
}


@pytest.fixture(scope="module")
def specs() -> list[CommandSpec]:
    return load_commands()


@pytest.fixture(scope="module")
def matcher(specs: list[CommandSpec]) -> IntentMatcher:
    return IntentMatcher(commands=specs)


def _intent(result: dict) -> str | None:
    return result["result"].get("intent") if result["status"] == "ok" else None


# --------------------------------------------------------------------------- #
# Vocabulary and configuration validation
# --------------------------------------------------------------------------- #
def test_vocabulary_covers_all_configured_features(specs):
    assert {spec.id: spec.feature for spec in specs} == EXPECTED_COMMANDS
    for spec in specs:
        assert len(spec.phrases) >= 12, f"{spec.id} needs at least 12 spoken variations"
        assert spec.reply["ar"].strip() and spec.reply["en"].strip()
        assert all(phrase.strip() for phrase in spec.phrases)


def test_no_phrase_is_shared_between_two_commands(specs):
    owner: dict[str, str] = {}
    for spec in specs:
        for phrase in spec.normalized:
            assert phrase not in owner, f"{phrase!r} in {owner.get(phrase)} and {spec.id}"
            owner[phrase] = spec.id


def test_duplicate_phrases_inside_one_command_are_collapsed(specs):
    for spec in specs:
        assert len(spec.normalized) == len(set(spec.normalized))
        assert len(spec.normalized) <= len(spec.phrases)


# --------------------------------------------------------------------------- #
# Normalization
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("اقرأ", "اقرا"),  # hamza on alef is dropped
        ("الورقة", "الورقه"),  # ta marbuta -> ha
        ("مصطفى", "مصطفي"),  # alef maqsura -> ya
        ("اقـــرا", "اقرا"),  # tatweel removed
        ("اُقْرَأْ", "اقرا"),  # tashkeel removed
        ("إيه اللي حواليا؟", "ايه اللي حواليا"),  # punctuation -> space
        ("البطارية ٨٧", "البطاريه 87"),  # Arabic-Indic digits -> ASCII
        ("البطارية ۸۷", "البطاريه 87"),  # Persian digits -> ASCII
        ("  read,   THIS!  ", "read this"),  # case + whitespace + punctuation
        ("what's around me", "what is around me"),  # contraction expanded
        ("I'm here", "i am here"),
        ("کتاب", "كتاب"),  # Persian kaf -> Arabic kaf
        ("شيء", "شي"),  # standalone hamza removed
        ("", ""),
        ("   \t\n ", ""),
    ],
)
def test_normalize(raw, expected):
    assert normalize(raw) == expected


def test_normalize_keeps_who_and_what_distinct():
    assert normalize("مين قدامي") != normalize("إيه قدامي")
    assert normalize("who is in front of me") != normalize("what is in front of me")


def test_who_and_what_map_to_different_features(matcher):
    assert _intent(matcher.match("مين قدامي")) == "identify_person"
    assert _intent(matcher.match("إيه قدامي")) == "detect_objects"
    assert _intent(matcher.match("who is in front of me")) == "identify_person"
    assert _intent(matcher.match("what is in front of me")) == "detect_objects"


# --------------------------------------------------------------------------- #
# Every configured phrase must find its own command
# --------------------------------------------------------------------------- #
ALL_PHRASES = tuple(
    (spec.id, phrase) for spec in load_commands() for phrase in spec.phrases
)


@pytest.mark.parametrize(("command_id", "phrase"), ALL_PHRASES)
def test_every_configured_phrase_matches_its_command(matcher, command_id, phrase):
    result = matcher.match(phrase)
    assert result["status"] == "ok", f"{phrase!r} -> {result['result'].get('candidates')}"
    assert result["result"]["intent"] == command_id
    assert result["confidence"] == pytest.approx(1.0)
    assert result["result"]["match"] == "exact"


# --------------------------------------------------------------------------- #
# Held-out variants: recall floor, and never a confident wrong answer
# --------------------------------------------------------------------------- #
def test_held_out_recall_floor_without_wrong_intents(matcher):
    wrong: list[tuple[str, str, str | None]] = []
    hits = total = 0
    for command_id, phrases in HELD_OUT.items():
        for phrase in phrases:
            total += 1
            result = matcher.match(phrase)
            got = _intent(result)
            if got == command_id:
                hits += 1
            elif result["status"] == "ok":
                wrong.append((command_id, phrase, got))
    assert wrong == [], f"confident but wrong: {wrong}"
    recall = hits / total
    assert recall >= 0.80, f"held-out recall fell to {recall:.1%} ({hits}/{total})"


@pytest.mark.parametrize(("command_id", "phrase"), MUST_MATCH)
def test_high_value_variants_match(matcher, command_id, phrase):
    result = matcher.match(phrase)
    assert result["status"] == "ok"
    assert result["result"]["intent"] == command_id
    assert result["result"]["match"] in {"exact", "fuzzy", "prefix"}
    assert 0.0 < result["confidence"] <= 1.0


@pytest.mark.parametrize("phrase", NEGATIVES)
def test_unrelated_speech_is_never_ok(matcher, phrase):
    result = matcher.match(phrase)
    assert result["status"] != "ok", f"{phrase!r} wrongly matched {result['result']['intent']}"


def test_uncertain_result_carries_the_not_sure_reply(matcher):
    result = matcher.match("play some music")
    assert result["status"] == "uncertain"
    assert result["result"]["intent"] is None
    assert result["result"]["reply"] == UNCERTAIN_REPLY
    assert "مش متأكد" in UNCERTAIN_REPLY["ar"]
    assert "not sure" in UNCERTAIN_REPLY["en"].lower()
    assert result["confidence"] < matcher.cfg.threshold
    assert 1 <= len(result["result"]["candidates"]) <= 3


def test_close_scores_are_uncertain_even_above_threshold():
    """Best score is high, but the runner-up is too close to be trusted."""
    commands = [
        CommandSpec(
            id="a",
            feature="fa",
            reply={"ar": "أ", "en": "a"},
            phrases=("read page",),
            normalized=("read page",),
        ),
        CommandSpec(
            id="b",
            feature="fb",
            reply={"ar": "ب", "en": "b"},
            phrases=("read pages",),
            normalized=("read pages",),
        ),
    ]
    matcher = IntentMatcher(cfg=IntentConfig(threshold=0.6, min_margin=0.20), commands=commands)
    result = matcher.match("read pag")
    assert result["status"] == "uncertain"
    assert result["confidence"] < 0.6, "a near-tie must not report high confidence"


def test_raising_the_threshold_turns_matches_into_uncertain(specs):
    strict = IntentMatcher(cfg=IntentConfig(threshold=0.995), commands=specs)
    assert strict.match("read that paper for me")["status"] == "uncertain"
    assert strict.match("read")["status"] == "ok"  # literal exemplar still wins


def test_explain_is_sorted_and_covers_every_command(matcher, specs):
    ranked = matcher.explain("اقرا اللي مكتوب")
    assert len(ranked) == len(specs)
    assert [score for _, score in ranked] == sorted((s for _, s in ranked), reverse=True)
    assert ranked[0][0] == "read_text"


# --------------------------------------------------------------------------- #
# Empty input and cancel
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("text", ["", "   ", "\t\n"])
def test_empty_input_is_an_error(matcher, text):
    result = matcher.match(text)
    assert result["status"] == "error"
    assert "empty text" in result["result"]["error"]


@pytest.mark.parametrize("phrase", ["الغاء", "إلغاء", "cancel", "Cancel!", "stop", "توقف"])
def test_cancel_phrases_are_a_pseudo_intent(matcher, phrase):
    result = matcher.match(phrase)
    assert result["status"] == "ok"
    assert result["result"]["intent"] == "cancel"
    assert result["result"]["feature"] == "control"
    assert result["result"]["reply"] == CANCEL_REPLY


# --------------------------------------------------------------------------- #
# Config loading errors (fail loudly at startup, not mid-conversation)
# --------------------------------------------------------------------------- #
def _write(directory: Path, payload: object, name: str = "commands.json") -> Path:
    path = directory / name
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def _commands(*commands: dict) -> dict:
    return {"version": 1, "commands": list(commands)}


def _command(**overrides) -> dict:
    data = {
        "id": "read_text",
        "feature": "ocr",
        "reply": {"ar": "تمام", "en": "okay"},
        "phrases": ["اقرا", "read"],
    }
    data.update(overrides)
    return data


@pytest.fixture(scope="module")
def configs(tmp_path_factory) -> Path:
    """One shared temp directory: creating a dir per test is slow on Windows."""
    return tmp_path_factory.mktemp("commands")


def test_missing_commands_file_is_reported(configs):
    with pytest.raises(IntentConfigError, match="not found"):
        load_commands(configs / "nope.json")


def test_invalid_json_is_reported(configs):
    path = configs / "invalid.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(IntentConfigError, match="not valid JSON"):
        load_commands(path)


@pytest.mark.parametrize("payload", [{}, {"commands": []}, {"commands": "x"}])
def test_missing_or_empty_command_list_is_reported(configs, payload):
    with pytest.raises(IntentConfigError, match="non-empty 'commands'"):
        load_commands(_write(configs, payload, "empty_list.json"))


def test_duplicate_id_is_rejected(configs):
    with pytest.raises(IntentConfigError, match="duplicate id"):
        load_commands(_write(configs, _commands(_command(), _command()), "duplicate_id.json"))


def test_phrase_shared_by_two_commands_is_rejected(configs):
    second = _command(id="other", feature="objects", phrases=["READ"])
    with pytest.raises(IntentConfigError, match="already used"):
        load_commands(_write(configs, _commands(_command(), second), "shared_phrase.json"))


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"id": ""}, "non-empty string 'id'"),
        ({"feature": ""}, "non-empty 'feature'"),
        ({"reply": {"ar": "x"}}, "'reply' with non-empty 'ar' and 'en'"),
        ({"reply": {"ar": "  ", "en": "x"}}, "'reply' with non-empty"),
        ({"phrases": []}, "non-empty 'phrases'"),
        ({"phrases": ["!!!"]}, "no matchable phrases"),
        ({"phrases": ["ok", 3]}, "non-string phrase"),
    ],
)
def test_malformed_command_is_rejected(configs, overrides, message):
    with pytest.raises(IntentConfigError, match=message):
        load_commands(_write(configs, _commands(_command(**overrides)), "malformed.json"))


def test_command_must_be_an_object(configs):
    with pytest.raises(IntentConfigError, match="must be an object"):
        load_commands(_write(configs, {"commands": ["read"]}, "not_object.json"))


# --------------------------------------------------------------------------- #
# Non-commands: the assistant's own words and small talk must never match.
# (Without this, "what do you need" scores 0.80 against "what do you see".)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "text",
    [
        "I am your assistant. What do you need?",
        "what do you need",
        "thank you",
        "how are you",
        "أنا المساعد بتاعك. إيه اللي محتاجه؟",
        "شكرا",
    ],
)
def test_non_commands_are_never_accepted(text):
    result = IntentMatcher().match(text)
    assert result["status"] == "uncertain"
    assert result["result"]["intent"] is None


def test_reject_does_not_shadow_real_commands():
    matcher = IntentMatcher()
    assert matcher.match("what do you see")["result"]["intent"] == "detect_objects"
    assert matcher.match("help me")["result"]["intent"] == "emergency"
    assert matcher.match("read the page")["result"]["intent"] == "read_text"


def test_reject_payload_says_why_and_keeps_the_uncertain_reply():
    result = IntentMatcher().match("I am your assistant. What do you need?")
    assert result["result"]["match"] == "reject"
    assert result["result"]["reject"]
    assert result["result"]["reply"] == UNCERTAIN_REPLY


# --------------------------------------------------------------------------- #
# CLI smoke test
# --------------------------------------------------------------------------- #
def test_cli_prints_a_contract_result(capsys):
    from voice.intents import main

    assert main(["--text", "اقرا", "--debug"]) == 0
    out = capsys.readouterr().out
    assert "normalized: اقرا" in out
    assert '"intent": "read_text"' in out
    assert '"status": "ok"' in out
