import pytest

from src.preprocessing import normalize, script_of


@pytest.mark.parametrize("raw, expected", [
    ("https://youtu.be/xyz راني فرحان", "راني فرحان"),
    ("@yacine merci bzzzzzzaf", "merci bzzaf"),
    ("هههههههه", "هه"),
    ("أنا إن شاء الله آمين", "انا ان شاء الله امين"),
    ("مكتبة كبيرة", "مكتبه كبيره"),
    ("مَرْحَبًا", "مرحبا"),
    ("جمـــيل", "جميل"),
    ("  Saha   #ftour  ", "saha ftour"),
])
def test_normalize(raw, expected):
    assert normalize(raw) == expected


@pytest.mark.parametrize("text, expected", [
    ("راني فرحان بزاف", "arabe"),
    ("3lach ma jitch lyoum", "arabizi"),
    ("c'est vraiment magnifique", "latin"),
    ("الفيديو هذا c'est top merci", "mixte"),
    ("😂😂 !!", "autre"),
])
def test_script_of(text, expected):
    assert script_of(text) == expected
