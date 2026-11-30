from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.utils import to_categorical
from collections import Counter
import pandas as pd
import numpy as np
import re 


def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())

def word_counts(df):
    counter = Counter()
    for text in df["text"]:
        tokens = tokenize(str(text))
        counter.update(tokens)
    return counter

def vocabulary(df:pd.DataFrame, max_vocab_soze=10_000, special_tokens=["<PAD>", "<UNK>"],):
    most_common_words = word_counts(df).most_common(max_vocab_soze - len(special_tokens))
    return {
        word: idx
        for idx, word in enumerate(special_tokens + [word for word, count in most_common_words])
    }

def encode_text(text, vocab):
    tokens = tokenize(str(text))

    encoded = [
        vocab.get(token, vocab["<UNK>"])
        for token in tokens
    ]

    return encoded

def OneHot_class_weights(df:pd.DataFrame,class_weight="balanced")->tuple:
    y_df = to_categorical(df["label"])
    class_weights = compute_class_weight(
        class_weight=class_weight,
        classes=np.unique(df["label"]),
        y=df["label"]
    )
    # sample_weights = class_weights[train["label"].to_numpy()]
    class_weight_dict = dict(
    enumerate(class_weights)
    )
    return y_df, class_weight_dict

def tokenize_encode_feature(dfs: dict, vocab) -> dict:
    results = {}
    for name in dfs:
        dfs[name]["tokens"] = dfs[name]["text"].apply(tokenize)
        dfs[name]["encoded"] = dfs[name]["text"].apply(lambda text: encode_text(text, vocab))
        results[name] = dfs[name]
    return results

