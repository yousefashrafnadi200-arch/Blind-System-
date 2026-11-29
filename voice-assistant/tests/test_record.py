"""The recording script and manifest (no microphone is touched here)."""

from __future__ import annotations

import numpy as np
import pytest

from voice.record import RECORD_SCRIPT, _collect, _load_manifest, _pick, _write_manifest


def test_script_has_four_unique_prompts_in_both_languages():
    assert len(RECORD_SCRIPT) == 4
    names = [prompt.name for prompt in RECORD_SCRIPT]
    assert len(set(names)) == len(names)
    assert {prompt.language for prompt in RECORD_SCRIPT} == {"ar", "en"}
    for prompt in RECORD_SCRIPT:
        assert prompt.text.strip()
        assert prompt.name in {
            "ar_read_01",
            "ar_around_01",
            "en_read_01",
            "en_around_01",
        }


def test_pick_selects_and_rejects_unknown_names():
    only = _pick(RECORD_SCRIPT, ["ar_read_01"])
    assert [prompt.name for prompt in only] == ["ar_read_01"]
    assert _pick(RECORD_SCRIPT, None) == RECORD_SCRIPT
    with pytest.raises(SystemExit, match="unknown prompt"):
        _pick(RECORD_SCRIPT, ["nope"])


def test_manifest_round_trip_keeps_other_entries(tmp_path):
    path = tmp_path / "manifest.json"
    assert _load_manifest(path) == {}

    entry = {"file": "en_read_01.wav", "text": "hello", "duration_s": 2.5}
    _write_manifest({"en_read_01": entry}, path)
    loaded = _load_manifest(path)
    assert loaded["en_read_01"] == entry

    # Recording one clip must not erase the others.
    _write_manifest({**loaded, "ar_read_01": {"file": "ar_read_01.wav"}}, path)
    assert set(_load_manifest(path)) == {"en_read_01", "ar_read_01"}


def test_broken_manifest_is_treated_as_empty(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text("{not json", encoding="utf-8")
    assert _load_manifest(path) == {}


def test_collect_keeps_the_countdown_audio():
    """Early speech must survive the countdown (the old drain threw it away)."""
    frames = [np.full(4, index, dtype=np.float32) for index in range(6)]
    held = _collect(iter(frames), seconds=0.09, frame_ms=30)
    assert [int(frame[0]) for frame in held] == [0, 1, 2]


def test_collect_stops_when_the_stream_ends():
    held = _collect(iter([np.zeros(4, dtype=np.float32)]), seconds=3.0, frame_ms=30)
    assert len(held) == 1
