import re
from pathlib import Path

def clean_text(text: str) -> str:
    text = URL_OR_MENTION.sub(" ", text.lower())
    text = CLEAN_CHARS.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()