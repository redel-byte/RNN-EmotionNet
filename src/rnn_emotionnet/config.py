from pathlib import Path
import re
from joblib import load
import numpy as np


# -- load datasets

dfs = load(r"C:\Users\Youcode\Documents\DEV_AI\sprint_1\RNN EmotionNet\artifacts\dfs.joblib")


RAW_DATA_PATH = Path(r"C:\Users\Youcode\Documents\DEV_AI\sprint_1\RNN EmotionNet\data\raw")
ARTIFACT_FIG_PATH = Path(r"C:\Users\Youcode\Documents\DEV_AI\sprint_1\RNN EmotionNet\artifacts\fig")
DATA_PATH = Path(r"C:\Users\Youcode\Documents\DEV_AI\sprint_1\RNN EmotionNet\data")
MODEL_PATH = Path(r"C:\Users\Youcode\Documents\DEV_AI\sprint_1\RNN EmotionNet\model")
TRAIN_LENGHT = dfs["train"]["encoded"].map(len)
MAX_LEN = int(np.ceil(TRAIN_LENGHT.quantile(0.95)))



URL_OR_MENTION = re.compile(
    r"\[[^\]]*\]\(https?://[^\s)]+\)|(?:https?://|www\.)[^\s\]\)]+|@[A-Za-z0-9_]+"
)
CLEAN_CHARS = re.compile(r"[^a-zàâäéèêëîïôöùûüçñ\s]+")


EMOTION = {
    0: 'sadness', 1: 'joy', 2: 'love', 3: 'anger', 4: 'fear', 5: 'surprise'
}