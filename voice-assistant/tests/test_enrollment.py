"""Name extraction for the teach/correct commands (no camera or model needed)."""

from __future__ import annotations

import pytest

from voice.enrollment import extract_name, folder_name

# --------------------------------------------------------------------------- #
# Extraction
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("احفظ الشخص ده اسمه كريم", "كريم"),
        ("سجل الشخص ده اسمه محمد علي", "محمد علي"),
        ("اسمه كريم", "كريم"),
        ("باسم كريم", "كريم"),
        ("لأ ده كريم", "كريم"),
        ("لأ،ده معاذ", "معاذ"),  # comma attached to the marker
        ("لا ده كريم", "كريم"),
        ("ده صاحبي كريم", "كريم"),
        ("remember this person his name is Karim", "Karim"),
        ("remember this person, his name is Karim", "Karim"),
        ("my name is Sara", "Sara"),
        ("this is my friend Karim", "Karim"),
        ("call him Karim", "Karim"),
        ("اسمه كريم من فضلك", "كريم"),
        ("his name is Karim please", "Karim"),
    ],
)
def test_extract_name_keeps_the_spoken_name(text, expected):
    assert extract_name(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "",
        "احفظ الشخص ده",
        "مين ده",
        "this is a new person",
        "this is someone",
        "this is the person",
        "remember this person",
        "لا ده مش كذا",
        "اسمه",
        "اسمه 7",
        "مافيش",
    ],
)
def test_extract_name_refuses_filler_words(text):
    assert extract_name(text) is None


def test_extract_name_keeps_at_most_three_words():
    assert extract_name("اسمه محمد احمد علي حسن") == "محمد احمد علي"


def test_extract_name_uses_the_last_marker():
    assert extract_name("اسمه محمد، لأ اسمه كريم") == "كريم"


# --------------------------------------------------------------------------- #
# Folder sanitizing (the folder name is what the database reports back)
# --------------------------------------------------------------------------- #
def test_folder_name_keeps_spaces_and_arabic():
    assert folder_name("محمد علي") == "محمد علي"


def test_folder_name_removes_path_characters():
    assert folder_name('Mo/az: "x"') == "Mo_az_ _x_"


def test_folder_name_rejects_empty_values():
    with pytest.raises(ValueError):
        folder_name("   ")
    with pytest.raises(ValueError):
        folder_name("...")


def test_folder_name_prefixes_windows_reserved_names():
    assert folder_name("CON") == "_CON"
    assert folder_name("nul") == "_nul"


def test_folder_name_is_limited_to_40_characters():
    assert len(folder_name("ا" * 80)) == 40
