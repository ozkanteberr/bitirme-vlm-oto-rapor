"""Türkçe metin yardımcıları."""


def tr_lower(s: str) -> str:
    """Python'un lower()'ı Türkçede yanlış: "I" -> "i", "İ" -> "i" + ayrı nokta karakteri."""
    return s.replace("I", "ı").replace("İ", "i").lower()


def tr_capitalize(s: str) -> str:
    return ("İ" if s[:1] == "i" else s[:1].upper()) + s[1:] if s else s
