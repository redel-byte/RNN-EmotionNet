import matplotlib.pyplot as plt
from pathlib import Path


def save_plot(path:Path):
    plt.savefig(path,dpi="figure")
    plt.show()

    
    
#--------------------
import numpy as np
from joblib import load
from keras import layers, utils, Sequential, callbacks
from sklearn.utils.class_weight import compute_class_weight
from .config import ARTIFACT_FIG_PATH

dfs = load(ARTIFACT_FIG_PATH.parent / "dfs.joblib")
vocab = load(ARTIFACT_FIG_PATH.parent / "vocab.joblib")

# Choose a length based on the training set; longer sequences will be truncated.
lengths = [len(seq) for seq in dfs["train"]["encoded"]]
max_len = max(1, int(np.percentile(lengths, 95)))

def make_X(split):
    sequences = dfs[split]["encoded"].tolist()
    return utils.pad_sequences(
        sequences,
        maxlen=max_len,
        padding="post",
        truncating="post",
        value=vocab["<PAD>"],
    )

X_train, X_val = make_X("train"), make_X("validation")
y_train = dfs["train"]["label"].to_numpy(dtype=np.int32)
y_val = dfs["validation"]["label"].to_numpy(dtype=np.int32)

classes = np.unique(y_train)
weights = compute_class_weight("balanced", classes=classes, y=y_train)
class_weight = dict(zip(classes, weights))

model = Sequential([
    layers.Input(shape=(max_len,), dtype="int32"),
    layers.Embedding(
        input_dim=len(vocab),
        output_dim=64,
        mask_zero=True,  # Your vocabulary assigns <PAD> the ID 0.
    ),
    layers.SimpleRNN(64),
    layers.Dropout(0.3),
    layers.Dense(6, activation="softmax"),
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    class_weight=class_weight,
    epochs=15,
    batch_size=64,
    callbacks=[
        callbacks.EarlyStopping(
            patience=3,
            restore_best_weights=True,
        )
    ],
)