"""Normalisation des textes en darija algérienne (écriture arabe et arabizi).

La darija s'écrit en lettres arabes, en lettres latines avec des chiffres (« arabizi » : 3 = ع, 7 = ح,
9 = ق...) et se mélange souvent au français. La normalisation réduit les variantes d'écriture d'un même mot
sans le traduire : le modèle apprend ensuite à partir de textes plus homogènes.
"""

import re
import unicodedata

URL = re.compile(r"https?://\S+|www\.\S+")
MENTION = re.compile(r"@\w+")
HASHTAG = re.compile(r"#(\w+)")
ARABIC_DIACRITICS = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭ]")
TATWEEL = "ـ"
# Trois occurrences ou plus du même caractère : « bzzzzaf » -> « bzzaf », « هههههه » -> « هه »
REPEATED_CHARS = re.compile(r"(.)\1{2,}")
SPACES = re.compile(r"\s+")

ARABIC_LETTER_VARIANTS = str.maketrans({
    "أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا",
    "ى": "ي",
    "ة": "ه",
    "ؤ": "و",
    "ئ": "ي",
})

ARABIC_CHAR = re.compile(r"[؀-ۿ]")
LATIN_CHAR = re.compile(r"[A-Za-z]")
# Chiffre collé à une lettre latine : marque typique de l'arabizi (« 3lach », « s7i7 », « m9ass »)
ARABIZI_DIGIT = re.compile(r"[A-Za-z][2-9]|[2-9][A-Za-z]")


def normalize(text: str) -> str:
    """Nettoie un commentaire : URL, mentions, diacritiques, variantes de lettres, répétitions."""
    text = unicodedata.normalize("NFKC", str(text))
    text = URL.sub(" ", text)
    text = MENTION.sub(" ", text)
    text = HASHTAG.sub(r"\1", text)
    text = ARABIC_DIACRITICS.sub("", text).replace(TATWEEL, "")
    text = text.translate(ARABIC_LETTER_VARIANTS)
    text = text.lower()
    text = REPEATED_CHARS.sub(r"\1\1", text)
    return SPACES.sub(" ", text).strip()


def script_of(text: str) -> str:
    """Catégorise l'écriture d'un texte : 'arabe', 'arabizi', 'latin', 'mixte' ou 'autre'."""
    text = str(text)
    n_arabic = len(ARABIC_CHAR.findall(text))
    n_latin = len(LATIN_CHAR.findall(text))
    if n_arabic == 0 and n_latin == 0:
        return "autre"
    if n_arabic and n_latin:
        share = n_arabic / (n_arabic + n_latin)
        if 0.2 < share < 0.8:
            return "mixte"
        if share >= 0.8:
            return "arabe"
    if n_arabic and not n_latin:
        return "arabe"
    return "arabizi" if ARABIZI_DIGIT.search(text) else "latin"
