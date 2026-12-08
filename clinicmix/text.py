"""Text normalisation shared by references and hypotheses (so punctuation never counts as an error)."""
import re
import unicodedata

_DROP_CATS = ("P", "S", "C")  # punctuation, symbols, control/format (incl. ZWJ/ZWNJ)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    text = text.replace("-", " ").replace("–", " ").replace("—", " ")
    out = []
    for ch in text:
        cat = unicodedata.category(ch)
        if cat[0] in _DROP_CATS and ch not in " ":
            continue
        out.append(ch)   # letters, combining marks (Indic vowel signs!), digits, spaces
    return re.sub(r"\s+", " ", "".join(out)).strip()


def words(text: str):
    t = normalize(text)
    return t.split() if t else []


def chars(text: str):
    return list(normalize(text).replace(" ", ""))
