import re
import pandas as pd
from pathlib import Path
from .config import URL_OR_MENTION, CLEAN_CHARS


def clean_text(text: str) -> str:
    text = URL_OR_MENTION.sub(" ", text.lower())
    text = CLEAN_CHARS.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()

def remove_duplication(df:pd.DataFrame, col:tuple)->pd.DataFrame:
    return df.drop_duplicates(keep="first",subset=list(col))

