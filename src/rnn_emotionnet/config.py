from pathlib import Path
import re


RAW_DATA_PATH = Path(r"C:\Users\Youcode\Documents\DEV_AI\sprint_1\RNN EmotionNet\data\raw")
URL_OR_MENTION = re.compile(
    r"\[[^\]]*\]\(https?://[^\s)]+\)|(?:https?://|www\.)[^\s\]\)]+|@[A-Za-z0-9_]+"
)
CLEAN_CHARS = re.compile(r"[^a-zàâäéèêëîïôöùûüçñ\s]+")